"""业务库保存发现结果、调用摘要。启动和请求筛选只读内存目录。"""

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

from mercury_agent.infra.sql_store import MySQLDatabase, connect, is_mysql

from .config import BUILTINS, WorkspaceEndpoint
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

    def __init__(self, path: Path | MySQLDatabase, sources: dict[str, str]):
        self.path = path
        self.data_dir = path.data_dir if isinstance(path, MySQLDatabase) else path.parent
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.source = "mysql" if isinstance(path, MySQLDatabase) else "sqlite"
        self.ids = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()}
        self.catalogs: dict[str, Catalog] = {}
        self.endpoints: dict[str, WorkspaceEndpoint] = {}
        with self.db() as db:
            if is_mysql(db):
                from .mysql_schema import CATALOG

                db.executescript(CATALOG)
            else:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS connector_app_keys (
                        server TEXT PRIMARY KEY, delivery TEXT NOT NULL,
                        revision TEXT NOT NULL, payload BLOB NOT NULL);
                    CREATE TABLE IF NOT EXISTS connector_endpoints (
                        server TEXT PRIMARY KEY, url TEXT NOT NULL, bearer INTEGER NOT NULL);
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
            for row in db.execute(
                "SELECT e.server,e.url,e.bearer,k.delivery FROM connector_endpoints e "
                "LEFT JOIN connector_app_keys k ON e.server=k.server"
            ):
                name = row["server"]
                if name in self.ids or name in BUILTINS:
                    raise ConnectorError("endpoint_name_conflict")
                endpoint = WorkspaceEndpoint(
                    url=row["url"],
                    bearer=bool(row["bearer"]),
                    application=row["delivery"],
                )
                self.endpoints[name] = endpoint
                self.ids[name] = self.endpoint_id(endpoint)
            for server, source_id in self.ids.items():
                row = db.execute(
                    "SELECT * FROM connector_catalog WHERE server=? AND source_id=?",
                    (server, source_id),
                ).fetchone()
                file = Path(__file__).with_name("builtins") / f"{server}.json"
                if row and row["payload"]:
                    data, source = json.loads(row["payload"]), self.source
                elif server in BUILTINS:
                    data, source = json.loads(file.read_text(encoding="utf-8")), "builtin"
                else:
                    data, source = {}, "pending"
                self.catalogs[server] = Catalog(
                    parse(server, data), source, row and row["last_sync"], row and row["last_error"]
                )
        self.tools = self.index(self.catalogs)

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        conn = connect(self.path, timeout=2)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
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

    @staticmethod
    def endpoint_id(endpoint: WorkspaceEndpoint) -> str:
        mode = endpoint.application or endpoint.bearer
        return hashlib.sha256(json.dumps(["workspace", endpoint.url, mode]).encode()).hexdigest()

    def write_catalog(self, db, server: str, source_id: str, catalog: Catalog) -> None:
        data = {
            spec.upstream: {"description": spec.description, "parameters": spec.parameters}
            for spec in catalog.tools
        }
        payload = json.dumps(data, ensure_ascii=False) if catalog.source == self.source else None
        db.execute(
            "INSERT OR REPLACE INTO connector_catalog VALUES (?,?,?,?,?)",
            (server, source_id, payload, catalog.last_sync, catalog.last_error),
        )

    def save(self, server: str, catalog: Catalog) -> None:
        catalogs = {**self.catalogs, server: catalog}
        tools = self.index(catalogs)
        with self.db() as db:
            self.write_catalog(db, server, self.ids[server], catalog)
        self.catalogs, self.tools = catalogs, tools

    def remove_user(self, user: str) -> None:
        with self.db() as db:
            db.execute("DELETE FROM connector_grants WHERE user_id=?", (user,))

    def record(self, request_id: str, user: str, server: str, tool: str, status: str, ms: int):
        with self.db() as db:
            inserted = db.execute(
                """INSERT INTO connector_calls
                   (created_at,request_id,user_id,server,tool,status,elapsed_ms)
                   VALUES (?,?,?,?,?,?,?)""",
                (now(), request_id, user, server, tool, status, ms),
            )
            if inserted.lastrowid > 10_000:
                db.execute(
                    "DELETE FROM connector_calls WHERE id <= ?", (inserted.lastrowid - 10_000,)
                )

    def recent(self, user: str) -> list[dict]:
        with self.db() as db:
            rows = db.execute(
                "SELECT * FROM connector_calls WHERE user_id=? ORDER BY id DESC LIMIT 50",
                (user,),
            )
            return [dict(row) for row in rows]
