"""Mercury's synchronous record stores. MySQL is selected once, never by retrying a failed query."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pymysql
from pymysql.constants import CLIENT


@dataclass(frozen=True)
class MySQLDatabase:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    name: str
    data_dir: Path
    is_mysql = True

    def connect(self, timeout=15):
        return MySQLConnection(self, timeout)


def database_for(settings):
    if settings.database_backend == "sqlite":
        return Path(settings.sqlite_db_path).expanduser().resolve()
    if not settings.mysql_password:
        raise ValueError("MySQL requires MYSQL_PASSWORD. Run deploy/mysql.py first.")
    name = settings.mysql_database
    if settings.workspace_id:
        name += "_t_" + settings.workspace_id.replace("-", "_")
    return MySQLDatabase(
        settings.mysql_host,
        settings.mysql_port,
        settings.mysql_user,
        settings.mysql_password.get_secret_value(),
        name,
        settings.runtime_root,
    )


def is_mysql(value):
    return isinstance(value, (MySQLDatabase, MySQLConnection))


def connect(target: Path | MySQLDatabase, timeout=15):
    if isinstance(target, MySQLDatabase):
        return target.connect(timeout)
    connection = sqlite3.connect(target, timeout=timeout)
    connection.row_factory = sqlite3.Row
    return connection


class Row(tuple):
    """Preserve both sequence unpacking and row['column'] access, including dict(row)."""

    def __new__(cls, values, fields):
        row = super().__new__(cls, values)
        row.fields = fields
        return row

    def keys(self):
        return self.fields

    def __getitem__(self, key):
        if isinstance(key, str):
            key = self.fields.index(key)
        return super().__getitem__(key)


class Result:
    def __init__(self, cursor=None):
        if cursor is None:
            self.rowcount, self.lastrowid, self.description = 0, None, None
            self._rows = iter(())
            return
        self.rowcount = cursor.rowcount
        self.lastrowid = cursor.lastrowid
        self.description = cursor.description
        fields = tuple(col[0] for col in cursor.description or ())
        self._rows = (Row(values, fields) for values in cursor.fetchall())

    def __iter__(self):
        return self._rows

    def fetchone(self):
        return next(self._rows, None)

    def fetchall(self):
        return list(self._rows)


# Only rewrite parameter markers outside string literals, comments, and quoted identifiers.
_TOKENS = re.compile(
    r"""'(?:''|\\.|[^'\\])*'|"(?:""|\\.|[^"\\])*"|\x60[^\x60]*\x60|--[^\n]*|/\*.*?\*/|\?|:[A-Za-z_]\w*""",
    re.S,
)


def _bind(match):
    item = match[0]
    if item == "?":
        return "%s"
    if item.startswith(":"):
        return "%(" + item[1:] + ")s"
    return item


@lru_cache(maxsize=512)
def _mysql_sql(sql: str) -> str:
    """Translate the small shared subset used by the stores. DDL is native MySQL."""
    sql = sql.strip()
    if sql.upper() == "BEGIN IMMEDIATE":
        return "START TRANSACTION"
    sql = re.sub(r"\bINSERT OR REPLACE\b", "REPLACE", sql, flags=re.I)
    sql = re.sub(r"\bUPDATE OR IGNORE\b", "UPDATE IGNORE", sql, flags=re.I)
    sql = re.sub(r"\bINSERT OR IGNORE\b", "INSERT IGNORE", sql, flags=re.I)
    if re.search(r"\bON CONFLICT\s*\([^)]+\)\s+DO NOTHING", sql, re.I):
        sql = re.sub(r"^INSERT INTO", "INSERT IGNORE INTO", sql, flags=re.I)
        sql = re.sub(r"\bON CONFLICT\s*\([^)]+\)\s+DO NOTHING", "", sql, flags=re.I)
    if re.search(r"\bON CONFLICT\b", sql, re.I):
        sql = re.sub(
            r"\bON CONFLICT\s*\([^)]+\)\s+DO UPDATE SET", "ON DUPLICATE KEY UPDATE", sql, flags=re.I
        )
        sql = re.sub(r"\bexcluded\.(\w+)", r"VALUES(\1)", sql, flags=re.I)
    sql = re.sub(r"\bLIMIT -1\b", "LIMIT 18446744073709551615", sql, flags=re.I)
    sql = re.sub(r"\bLENGTH\(", "CHAR_LENGTH(", sql, flags=re.I)
    sql = re.sub(r"\blast_insert_rowid\(\)", "CAST(LAST_INSERT_ID() AS SIGNED)", sql, flags=re.I)
    sql = re.sub(r"\bCOLLATE NOCASE\b", "COLLATE utf8mb4_0900_as_ci", sql, flags=re.I)
    sql = re.sub(
        r"SELECT value FROM json_each\(\?\)",
        "SELECT item FROM JSON_TABLE(?, '$[*]' COLUMNS (item VARCHAR(512) PATH '$')) AS items",
        sql,
        flags=re.I,
    )
    sql = sql.replace(
        "julianday(expires)>julianday('now')", "CAST(expires AS DATETIME(6))>UTC_TIMESTAMP(6)"
    )
    return _TOKENS.sub(_bind, sql.replace("%", "%%"))


class MySQLConnection:
    is_mysql = True

    def __init__(self, target, timeout):
        self._timeout = timeout
        self._locked = False
        self._conn = pymysql.connect(
            host=target.host,
            port=target.port,
            user=target.user,
            password=target.password,
            database=target.name,
            charset="utf8mb4",
            collation="utf8mb4_0900_bin",
            binary_prefix=True,
            client_flag=CLIENT.FOUND_ROWS,
            autocommit=False,
            connect_timeout=timeout,
            read_timeout=max(timeout, 60),
            write_timeout=max(timeout, 60),
            init_command="SET SESSION sql_mode=CONCAT(@@sql_mode, ',PIPES_AS_CONCAT')",
        )

    def execute(self, sql, params=()):
        return self._run(sql, params, many=False)

    def executemany(self, sql, params):
        return self._run(sql, params, many=True)

    def executescript(self, sql):
        # Only used for our static schema files. Triggers are submitted individually.
        for statement in re.sub(r"(?m)^\s*--[^\n]*", "", sql).split(";"):
            if statement.strip():
                self.execute(statement)

    def _run(self, sql, params, many):
        try:
            with self._conn.cursor() as cur:
                if sql.strip().upper() == "BEGIN IMMEDIATE" and not self._locked:
                    # Serialize read-modify-write jobs before their first consistent snapshot.
                    cur.execute("SELECT GET_LOCK(DATABASE(), %s)", (self._timeout,))
                    if cur.fetchone()[0] != 1:
                        raise sqlite3.OperationalError("MySQL workspace lock timed out")
                    self._locked = True
                statement = _mysql_sql(sql)
                if many:
                    batch = [args if isinstance(args, Mapping) else tuple(args) for args in params]
                    if not batch:
                        return Result()
                    cur.executemany(statement, batch)
                else:
                    cur.execute(statement, params if isinstance(params, Mapping) else tuple(params))
                return Result(cur)
        except pymysql.IntegrityError as exc:
            raise sqlite3.IntegrityError(*exc.args) from exc
        except pymysql.MySQLError as exc:
            raise sqlite3.OperationalError(*exc.args) from exc

    def _release(self):
        if self._locked:
            with self._conn.cursor() as cur:
                cur.execute("SELECT RELEASE_LOCK(DATABASE())")
            self._locked = False

    def commit(self):
        self._conn.commit()
        self._release()

    def rollback(self):
        self._conn.rollback()
        self._release()

    def close(self):
        if self._conn.open:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            self.rollback() if exc_type else self.commit()
        finally:
            self.close()
