"""Authenticated smoke test. No model calls, no credentials in logs, no persistent test data."""

import sqlite3
import sys
from contextlib import closing
from uuid import uuid4

import httpx

from mercury_agent.core.config import Settings
from mercury_agent.infra.sql_store import MySQLDatabase, database_for
from mercury_agent.tenancy import Tenant, tenant_settings


def check_database(settings):
    database = database_for(settings)
    if not isinstance(database, MySQLDatabase):
        checks = {
            database: {
                "users",
                "user_accounts",
                "user_roles",
                "registration_reviews",
                "conversations",
                "memory_jobs",
            },
            database.with_suffix(".connectors.sqlite3"): {"connector_grants"},
            settings.runtime_root / "knowledge.sqlite3": {"bases", "chunks"},
        }
        for path, required in checks.items():
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
                tables = {
                    r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                assert not required - tables, required - tables
        print("SQLite schema and integrity OK")
        return
    required = {
        "users",
        "web_sessions",
        "user_accounts",
        "registration_reviews",
        "user_roles",
        "conversations",
        "checkpoints",
        "checkpoint_writes",
        "checkpoint_blobs",
        "connector_grants",
        "bases",
        "chunks",
        "memory_jobs",
    }
    if settings.memory_enabled:
        required.update({"mem0_history", "mem0_messages"})
    with database.connect() as db:
        tables = {row[0] for row in db.execute("SHOW TABLES")}
        assert not required - tables, required - tables
    print("MySQL schema OK", len(tables), "tables")


def main():
    settings = Settings()
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    assert base.startswith("http://127.0.0.1:")
    with httpx.Client(base_url=base, trust_env=False, timeout=20) as client:
        for path in ["/health/ready", "/docs", "/"]:
            print(path, client.get(path, follow_redirects=True).raise_for_status().status_code)
        if settings.tenants:
            assert client.get("/api/v1/agents").status_code == 401
        for tenant in settings.tenants:
            t = Tenant.model_validate(tenant)
            child = tenant_settings(settings, t)
            check_database(child)
            user = t.admins[0]
            headers = {"Authorization": "Bearer " + t.keys[user].get_secret_value()}
            for url in ["connectors", "agents", "knowledge/bases", "conversations"]:
                response = client.get("/api/v1/" + url, params={"user_id": user}, headers=headers)
                assert response.is_success, (url, response.status_code)
            title = "验收-" + uuid4().hex
            url = "/api/v1/conversations"
            response = client.post(
                url,
                headers=headers,
                json={
                    "title": title,
                    "agent_name": "web-search-agent",
                    "user_id": user,
                },
            )
            assert response.status_code == 201, response.status_code
            path = url + "/" + response.json()["id"]
            try:
                test = client.get(path, params={"user_id": user}, headers=headers)
                assert test.is_success and test.json()["title"] == title
            finally:
                client.delete(path, params={"user_id": user}, headers=headers).raise_for_status()
            print("Tenant authentication, knowledge and conversation roundtrip OK")
        if not settings.tenants:
            check_database(settings)
        if settings.memory_enabled:
            client.get("http://127.0.0.1:9091/healthz").raise_for_status()
            from pymilvus import MilvusClient

            db = MilvusClient(uri=settings.memory_milvus_uri, timeout=8)
            try:
                collections = db.list_collections()
                for t in settings.tenants:
                    suffix = tenant_settings(settings, Tenant.model_validate(t)).collection_suffix
                    assert "mercury_agent_memories" + suffix in collections
                print("Milvus OK", len(collections), "collections")
            finally:
                db.close()
        if settings.graph_enabled:
            from neo4j import GraphDatabase

            with GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
            ) as graph:
                assert graph.execute_query("RETURN 1 AS ok").records[0]["ok"] == 1
            print("Neo4j OK")


if __name__ == "__main__":
    main()
