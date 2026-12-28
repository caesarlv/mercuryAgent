"""连接器用户凭据。服务端固定 OAuth 配置，数据库仅存加密后的令牌与 PKCE 校验串。"""

import asyncio
import base64
import hashlib
import json
import math
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Self
from urllib.parse import quote_plus, urlencode, urlsplit
from weakref import WeakValueDictionary

import httpx
from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from mercury_agent.infra.sql_store import MySQLDatabase, connect, is_mysql

_STATE_TTL = 600
_BEARER = re.compile(r"[A-Za-z0-9._~+/-]+=*")


class CredentialError(Exception):
    """面向调用方的安全错误，禁止输出授权码、第三方响应或密钥。"""

    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def _reauthorize() -> CredentialError:
    return CredentialError(403, "authorization_required", "请先为当前账号授权连接器。")


def _bad_state() -> CredentialError:
    return CredentialError(400, "invalid_oauth_state", "授权请求无效、已使用或已过期，请重新授权。")


def _bad_response() -> CredentialError:
    return CredentialError(502, "invalid_oauth_response", "授权服务返回了无效凭据。")


class OAuthConfig(BaseModel):
    """由可信配置创建，绝不从用户提交的回调参数推断端点。"""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    authorization_url: str
    token_url: str
    client_id: str = Field(min_length=1)
    client_secret: SecretStr | None = None
    redirect_uri: str
    scopes: tuple[str, ...] = ()
    token_auth_method: Literal["none", "client_secret_basic", "client_secret_post"] | None = None
    resource: str | None = None
    issuer: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> Self:
        for field in ("authorization_url", "token_url", "redirect_uri", "resource", "issuer"):
            value = getattr(self, field)
            if value is None:
                continue
            url = urlsplit(value)
            loopback = field == "redirect_uri" and url.hostname in {"127.0.0.1", "::1", "localhost"}
            if (
                not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or "\\" in value
                or re.search(r"[\s\x00-\x1f]", value)
                or (url.scheme != "https" and not (loopback and url.scheme == "http"))
            ):
                raise ValueError(f"{field} 必须是固定 HTTPS 地址，仅允许本机 HTTP 回调")
        if any(not re.fullmatch(r"[\x21\x23-\x5b\x5d-\x7e]+", s) for s in self.scopes):
            raise ValueError("scopes 必须由独立且非空的权限标识组成")
        if (self.auth_method != "none") != bool(self.client_secret):
            raise ValueError("令牌端点认证方式与 client_secret 不匹配")
        return self

    @property
    def auth_method(self) -> str:
        return self.token_auth_method or ("client_secret_basic" if self.client_secret else "none")

    @property
    def binding(self) -> str:
        # 服务切换 OAuth 应用或资源端点后，旧 state 和旧凭据不再有效。
        data = self.model_dump_json(exclude={"client_secret"})
        return hashlib.sha256(data.encode()).hexdigest()


class CredentialVault:
    def __init__(
        self,
        db_path: Path | MySQLDatabase,
        encryption_key: str | None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._path = db_path if isinstance(db_path, MySQLDatabase) else Path(db_path)
        if isinstance(self._path, Path):
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._transport = transport
        self._locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()
        try:
            self._cipher = Fernet(encryption_key) if encryption_key else None
        except (ValueError, TypeError):
            raise CredentialError(503, "invalid_vault_key", "凭据加密密钥格式错误。") from None
        with self._db() as db:
            if is_mysql(db):
                from .mysql_schema import CREDENTIALS

                db.executescript(CREDENTIALS)
                return
            db.executescript("""
                CREATE TABLE IF NOT EXISTS connector_credentials (
                    server TEXT NOT NULL, user_id TEXT NOT NULL,
                    revision TEXT NOT NULL, payload BLOB NOT NULL,
                    PRIMARY KEY (server, user_id)
                );
                CREATE TABLE IF NOT EXISTS connector_oauth_states (
                    server TEXT NOT NULL, user_id TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE, payload BLOB NOT NULL,
                    expires_at INTEGER NOT NULL, used INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (server, user_id)
                );
            """)

    @property
    def enabled(self) -> bool:
        return self._cipher is not None

    @property
    def _key(self) -> Fernet:
        if self._cipher is None:
            raise CredentialError(503, "vault_disabled", "尚未配置连接器凭据加密密钥。")
        return self._cipher

    @contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = connect(self._path, timeout=5)
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _seal(self, server: str, user_id: str, ident: str, data: dict) -> bytes:
        # 让密文与用户、连接器和该次授权版本绑定，防止不同记录之间替换密文。
        return self._key.encrypt(json.dumps([server, user_id, ident, data]).encode())

    def _open(self, row: sqlite3.Row, ident: str) -> dict:
        try:
            server, user_id, revision, payload = json.loads(self._key.decrypt(row["payload"]))
            if (server, user_id, revision) != (row["server"], row["user_id"], ident):
                raise InvalidToken
            return payload
        except (InvalidToken, ValueError, TypeError):
            raise CredentialError(
                503, "vault_decrypt_failed", "无法解密凭据，请核对密钥。"
            ) from None

    def owns_state(self, digest: str) -> bool:
        with self._db() as db:
            return (
                db.execute(
                    "SELECT 1 FROM connector_oauth_states WHERE digest=? "
                    "AND used=0 AND expires_at>?",
                    (digest, int(time.time())),
                ).fetchone()
                is not None
            )

    def save_app_key(
        self, db, server: str, workspace: str, url: str, delivery: str, key: str
    ) -> None:
        """独立于个人授权，其生命周期跟随工作区服务。"""
        revision = secrets.token_hex(16)
        sealed = self._seal(
            server,
            "workspace:" + workspace,
            revision,
            {"url": url, "delivery": delivery, "key": key},
        )
        db.execute(
            "INSERT OR REPLACE INTO connector_app_keys (server,delivery,revision,payload) "
            "VALUES (?,?,?,?)",
            (server, delivery, revision, sealed),
        )

    def app_key(self, server: str, workspace: str, url: str, delivery: str) -> tuple[str, str]:
        with self._db() as db:
            row = db.execute(
                "SELECT server, revision, payload FROM connector_app_keys WHERE server=?", (server,)
            ).fetchone()
        if row:
            data = self._open({**dict(row), "user_id": "workspace:" + workspace}, row["revision"])
            if data.get("url") == url and data.get("delivery") == delivery and data.get("key"):
                return data["key"], row["revision"]
        raise CredentialError(409, "missing_app_key", "请联系工作区管理员检查应用 Key。")

    def bindings(self) -> set[tuple[str, str]]:
        """启动时仅恢复已绑定的 (连接器, 账号) 索引，不读取令牌。"""
        if not self.enabled:
            return set()
        with self._db() as db:
            return {
                (row[0], row[1])
                for row in db.execute("SELECT server,user_id FROM connector_credentials")
            }

    def has(self, server: str, user_id: str) -> bool:
        if not self.enabled:
            return False
        with self._db() as db:
            return (
                db.execute(
                    "SELECT 1 FROM connector_credentials WHERE server=? AND user_id=?",
                    (server, user_id),
                ).fetchone()
                is not None
            )

    def _save(self, db: sqlite3.Connection, server: str, user_id: str, data: dict) -> str:
        revision = secrets.token_hex(16)
        db.execute(
            "INSERT OR REPLACE INTO connector_credentials VALUES (?, ?, ?, ?)",
            (server, user_id, revision, self._seal(server, user_id, revision, data)),
        )
        return revision

    @staticmethod
    def validate_token(token: str) -> None:
        if len(token) > 16384 or not _BEARER.fullmatch(token):
            raise CredentialError(422, "invalid_token", "请提供有效的 Bearer 令牌。")

    def bind(self, db, server: str, user_id: str, token: str, audience: str) -> None:
        self.validate_token(token)
        self._save(db, server, user_id, {"access_token": token, "audience": audience})
        db.execute(
            "DELETE FROM connector_oauth_states WHERE server=? AND user_id=?", (server, user_id)
        )

    def put(self, server: str, user_id: str, token: str, *, audience: str = "") -> None:
        """手工录入 Bearer 令牌。不能用于保存浏览器 Cookie 或第三方登录密码。"""
        with self._db(write=True) as db:
            self.bind(db, server, user_id, token, audience)

    def revoke(self, server: str, user_id: str) -> None:
        """清除本地授权及未完成的授权流程，第三方账号的撤权由服务商处理。"""
        with self._db(write=True) as db:
            db.execute(
                "DELETE FROM connector_credentials WHERE server=? AND user_id=?", (server, user_id)
            )
            db.execute(
                "DELETE FROM connector_oauth_states WHERE server=? AND user_id=?", (server, user_id)
            )

    def revoke_user(self, user_id: str) -> None:
        with self._db(write=True) as db:
            db.execute("DELETE FROM connector_credentials WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM connector_oauth_states WHERE user_id=?", (user_id,))

    def start(self, server: str, user_id: str, config: OAuthConfig, *, audience: str = "") -> str:
        """发起 OAuth。每个用户和服务只保留最近一笔授权请求。"""
        state = secrets.token_urlsafe(32)
        digest = hashlib.sha256(state.encode()).hexdigest()
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        payload = self._seal(
            server,
            user_id,
            digest,
            {"pkce": verifier, "binding": config.binding, "audience": audience},
        )
        now = int(time.time())
        with self._db(write=True) as db:
            db.execute("DELETE FROM connector_oauth_states WHERE expires_at <= ?", (now,))
            db.execute(
                """INSERT OR REPLACE INTO connector_oauth_states
                   (server, user_id, digest, payload, expires_at) VALUES (?,?,?,?,?)""",
                (server, user_id, digest, payload, now + _STATE_TTL),
            )
        params = {
            "response_type": "code",
            "client_id": config.client_id,
            "redirect_uri": config.redirect_uri,
            "state": state,
            "code_challenge": challenge.decode().rstrip("="),
            "code_challenge_method": "S256",
        }
        if config.scopes:
            params["scope"] = " ".join(config.scopes)
        if config.resource:
            params["resource"] = config.resource
        return config.authorization_url + "?" + urlencode(params)

    async def callback(
        self,
        code: str,
        state: str,
        configs: Mapping[str, OAuthConfig],
        *,
        issuer: str | None = None,
        check_account: Callable[[str, str], None] | None = None,
        audiences: Mapping[str, str] | None = None,
    ) -> tuple[str, str]:
        """先原子消费 state 再换码，网络等待期间不持有数据库写锁。"""
        if not code or len(code) > 8192 or not re.fullmatch(r"[A-Za-z0-9_-]{43}", state):
            raise _bad_state()
        digest = hashlib.sha256(state.encode()).hexdigest()
        with self._db(write=True) as db:
            row = db.execute(
                "SELECT * FROM connector_oauth_states WHERE digest=? AND used=0 AND expires_at>?",
                (digest, time.time()),
            ).fetchone()
            if not row:
                raise _bad_state()
            server, user_id = row["server"], row["user_id"]
            data = self._open(row, digest)
            config = configs.get(server)
            if not config or config.binding != data["binding"]:
                raise _bad_state()
            if audiences is not None and audiences.get(server) != data["audience"]:
                raise _bad_state()
            if config.issuer and config.issuer != issuer:
                raise _bad_state()
            if not db.execute(
                "UPDATE connector_oauth_states SET used=1 WHERE digest=? AND used=0", (digest,)
            ).rowcount:
                raise _bad_state()
        if check_account is not None:
            await asyncio.to_thread(check_account, server, user_id)
        tokens = await self._exchange(
            config,
            {
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": data["pkce"],
                "redirect_uri": config.redirect_uri,
            },
        )
        # 如果用户在换码期间撤销或重新发起授权，不得让旧回调恢复凭据。
        if check_account is not None:
            await asyncio.to_thread(check_account, server, user_id)
        with self._db(write=True) as db:
            if not db.execute(
                "DELETE FROM connector_oauth_states WHERE digest=? AND used=1 AND expires_at>?",
                (digest, time.time()),
            ).rowcount:
                raise _bad_state()
            self._save(db, server, user_id, {**tokens, "audience": data["audience"]})
        return server, user_id

    async def get(
        self,
        server: str,
        user_id: str,
        config: OAuthConfig | None = None,
        *,
        audience: str = "",
    ) -> tuple[str, str]:
        """同一用户、同一服务串行刷新。授权版本同时是连接池缓存键的一部分。"""
        async with self._locks.setdefault((server, user_id), asyncio.Lock()):
            with self._db() as db:
                row = db.execute(
                    "SELECT * FROM connector_credentials WHERE server=? AND user_id=?",
                    (server, user_id),
                ).fetchone()
            if row is None:
                raise _reauthorize()
            revision = row["revision"]
            data = self._open(row, revision)
            if data["audience"] != audience:
                raise _reauthorize()
            if config is None:
                if "binding" in data:
                    raise _reauthorize()
                return data["access_token"], revision
            if data.get("binding") != config.binding:
                raise _reauthorize()
            if data["expires_at"] is None or data["expires_at"] > time.time() + 30:
                return data["access_token"], revision
            if not data["refresh_token"]:
                if time.time() < data["expires_at"]:
                    return data["access_token"], revision
                raise _reauthorize()
            updated = await self._exchange(
                config,
                {
                    "grant_type": "refresh_token",
                    "refresh_token": data["refresh_token"],
                },
            )
            with self._db(write=True) as db:
                # 防止刷新期间的撤权、替换或再次授权被过期的响应覆盖。
                if not db.execute(
                    """SELECT 1 FROM connector_credentials
                       WHERE server=? AND user_id=? AND revision=?""",
                    (server, user_id, revision),
                ).fetchone():
                    raise _reauthorize()
                revision = self._save(db, server, user_id, {**updated, "audience": audience})
            return updated["access_token"], revision

    async def _exchange(self, config: OAuthConfig, form: dict[str, str]) -> dict:
        secret = config.client_secret.get_secret_value() if config.client_secret else ""
        auth = None
        if config.auth_method == "client_secret_basic":
            auth = httpx.BasicAuth(quote_plus(config.client_id), quote_plus(secret))
        else:
            form["client_id"] = config.client_id
            if config.auth_method == "client_secret_post":
                form["client_secret"] = secret
        if config.resource:
            form["resource"] = config.resource
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=15, follow_redirects=False, trust_env=False
            ) as client:
                response = await client.post(config.token_url, data=form, auth=auth)
            if response.status_code in {400, 401, 403}:
                raise _reauthorize()
            if response.status_code != 200:
                raise _bad_response()
            tokens = response.json()
        except (httpx.HTTPError, ValueError, RecursionError):
            raise _bad_response() from None
        if not isinstance(tokens, dict) or str(tokens.get("token_type", "")).lower() != "bearer":
            raise _bad_response()
        access = tokens.get("access_token")
        refresh = tokens.get("refresh_token", form.get("refresh_token"))
        if not isinstance(access, str) or len(access) > 16384 or not _BEARER.fullmatch(access):
            raise _bad_response()
        if refresh is not None and (
            not isinstance(refresh, str) or not refresh or len(refresh) > 16384
        ):
            raise _bad_response()
        ttl = tokens.get("expires_in")
        if ttl is not None:
            if isinstance(ttl, bool):
                raise _bad_response()
            try:
                ttl = float(ttl)
            except (TypeError, ValueError, OverflowError):
                raise _bad_response() from None
            if not math.isfinite(ttl) or ttl <= 0:
                raise _bad_response()
        return {
            "binding": config.binding,
            "access_token": access,
            "refresh_token": refresh,
            "expires_at": time.time() + ttl if ttl is not None else None,
        }
