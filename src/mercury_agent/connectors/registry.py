"""SQLite 保存发现结果、授权、调用摘要。启动和请求筛选只读内存目录。"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from jsonschema import Draft202012Validator, SchemaError
from langchain_core.tools import BaseTool

from .config import BUILTINS
from .feishu_gateway import CLI_TOOLS
from .pool import ConnectorError


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    server: str
    upstream: str
    description: str
    parameters: dict

    @property
    def name(self) -> str:
        return f"{self.server}_{self.upstream}"


@dataclass(frozen=True, slots=True)
class Catalog:
    tools: tuple[ToolSpec, ...]
    source: str
    last_sync: str | None = None
    last_error: str | None = None


def snapshot(tools: list[BaseTool]) -> dict:
    data = {}
    for tool in tools:
        if tool.name in data:
            raise ConnectorError("duplicate_tool")
        schema = tool.tool_call_schema
        data[tool.name] = {
            "description": tool.description or tool.name,
            "parameters": schema if isinstance(schema, dict) else schema.model_json_schema(),
        }
    if not data:
        raise ConnectorError("empty_catalog")
    return data


def parse(server: str, data: dict) -> tuple[ToolSpec, ...]:
    specs = []
    for upstream, item in data.items():
        spec = ToolSpec(server, upstream, item["description"], item["parameters"])
        if (
            not upstream
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", spec.name)
            or not isinstance(spec.description, str)
            or not isinstance(spec.parameters, dict)
            or spec.parameters.get("type", "object") != "object"
            or not isinstance(spec.parameters.get("properties", {}), dict)
        ):
            raise ConnectorError("invalid_schema")
        try:
            Draft202012Validator.check_schema(spec.parameters)
        except SchemaError:
            raise ConnectorError("invalid_schema") from None
        specs.append(spec)
    return tuple(specs)


class ConnectorRegistry:
    """命令和密钥不落目录表。服务换址时自动隔离旧目录与授权。"""

    def __init__(self, path: Path, sources: dict[str, str]):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ids = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()}
        self.catalogs: dict[str, Catalog] = {}
        self.grants: dict[tuple[str, str], bool] = {}
        self.read_only: set[tuple[str, str]] = set()
        self.accounts: dict[tuple[str, str], str] = {}
        self.cli_actions: dict[tuple[str, str], frozenset[str]] = {}
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS connector_catalog (
                    server TEXT PRIMARY KEY, source_id TEXT, payload TEXT,
                    last_sync TEXT, last_error TEXT);
                CREATE TABLE IF NOT EXISTS connector_grants (
                    server TEXT, user_id TEXT, source_id TEXT, enabled INTEGER,
                    PRIMARY KEY(server,user_id));
                CREATE TABLE IF NOT EXISTS connector_calls (
                    id INTEGER PRIMARY KEY, created_at TEXT, request_id TEXT,
                    user_id TEXT, server TEXT, tool TEXT, status TEXT, elapsed_ms INTEGER);
                CREATE INDEX IF NOT EXISTS connector_by_user ON connector_calls(user_id,id);
            """)
            # 兼容已有本地库，历史授权保持原有语义。
            columns = {r["name"] for r in db.execute("PRAGMA table_info(connector_grants)")}
            if "read_only" not in columns:
                db.execute(
                    "ALTER TABLE connector_grants ADD COLUMN read_only INTEGER NOT NULL DEFAULT 0"
                )
            if "cli_account" not in columns:
                db.execute("ALTER TABLE connector_grants ADD COLUMN cli_account TEXT")
            if "cli_actions" not in columns:
                db.execute("ALTER TABLE connector_grants ADD COLUMN cli_actions TEXT")
            for server, source_id in self.ids.items():
                row = db.execute(
                    "SELECT * FROM connector_catalog WHERE server=? AND source_id=?",
                    (server, source_id),
                ).fetchone()
                file = Path(__file__).with_name("builtins") / f"{server}.json"
                if server == "feishu":
                    # 只注册帮助和受控执行。操作范围由独立的用户授权决定。
                    data, source = CLI_TOOLS, "builtin"
                elif row and row["payload"]:
                    data, source = json.loads(row["payload"]), "sqlite"
                elif server in BUILTINS:
                    data, source = json.loads(file.read_text(encoding="utf-8")), "builtin"
                else:
                    data, source = {}, "pending"
                self.catalogs[server] = Catalog(
                    parse(server, data), source, row and row["last_sync"], row and row["last_error"]
                )
            for row in db.execute("SELECT * FROM connector_grants"):
                if self.ids.get(row["server"]) == row["source_id"]:
                    self.grants[row["server"], row["user_id"]] = bool(row["enabled"])
                    if row["enabled"] and row["cli_account"]:
                        self.accounts[row["server"], row["user_id"]] = row["cli_account"]
                        if row["cli_actions"] is not None:
                            try:
                                actions = json.loads(row["cli_actions"])
                            except ValueError:
                                actions = []
                            if not isinstance(actions, list) or not all(
                                isinstance(a, str) for a in actions
                            ):
                                actions = []
                            self.cli_actions[row["server"], row["user_id"]] = frozenset(actions)
                    if row["read_only"]:
                        self.read_only.add((row["server"], row["user_id"]))
        self.tools = self.index(self.catalogs)

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=2)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def index(catalogs: dict[str, Catalog]) -> dict[str, ToolSpec]:
        result = {}
        for catalog in catalogs.values():
            for spec in catalog.tools:
                if spec.name in result:
                    raise ConnectorError("duplicate_tool")
                result[spec.name] = spec
        return result

    def save(self, server: str, catalog: Catalog) -> None:
        data = {
            spec.upstream: {"description": spec.description, "parameters": spec.parameters}
            for spec in catalog.tools
        }
        payload = json.dumps(data, ensure_ascii=False) if catalog.source == "sqlite" else None
        catalogs = {**self.catalogs, server: catalog}
        tools = self.index(catalogs)
        with self.db() as db:
            db.execute(
                "INSERT OR REPLACE INTO connector_catalog VALUES (?,?,?,?,?)",
                (server, self.ids[server], payload, catalog.last_sync, catalog.last_error),
            )
        self.catalogs, self.tools = catalogs, tools

    def grant(
        self,
        server: str,
        user: str,
        enabled: bool,
        *,
        read_only: bool = False,
        account: str | None = None,
        actions: frozenset[str] | None = None,
    ) -> None:
        with self.db() as db:
            db.execute(
                """INSERT OR REPLACE INTO connector_grants
                   (server,user_id,source_id,enabled,read_only,cli_account,cli_actions)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    server,
                    user,
                    self.ids[server],
                    int(enabled),
                    int(read_only),
                    account,
                    json.dumps(sorted(actions)) if enabled and actions is not None else None,
                ),
            )
        self.grants[server, user] = enabled
        if enabled and actions is not None:
            self.cli_actions[server, user] = actions
        else:
            self.cli_actions.pop((server, user), None)
        if enabled and account:
            self.accounts[server, user] = account
        else:
            self.accounts.pop((server, user), None)
        if read_only:
            self.read_only.add((server, user))
        else:
            self.read_only.discard((server, user))

    def remove_user(self, user: str) -> None:
        with self.db() as db:
            db.execute("DELETE FROM connector_grants WHERE user_id=?", (user,))
        self.grants = {k: v for k, v in self.grants.items() if k[1] != user}
        self.cli_actions = {k: v for k, v in self.cli_actions.items() if k[1] != user}
        self.read_only = {k for k in self.read_only if k[1] != user}
        self.accounts = {k: v for k, v in self.accounts.items() if k[1] != user}

    def record(self, request_id: str, user: str, server: str, tool: str, status: str, ms: int):
        with self.db() as db:
            db.execute(
                """INSERT INTO connector_calls
                   (created_at,request_id,user_id,server,tool,status,elapsed_ms)
                   VALUES (?,?,?,?,?,?,?)""",
                (now(), request_id, user, server, tool, status, ms),
            )
            db.execute("DELETE FROM connector_calls WHERE id <= last_insert_rowid() - 10000")

    def recent(self, user: str) -> list[dict]:
        with self.db() as db:
            rows = db.execute(
                "SELECT * FROM connector_calls WHERE user_id=? ORDER BY id DESC LIMIT 50",
                (user,),
            )
            return [dict(row) for row in rows]
