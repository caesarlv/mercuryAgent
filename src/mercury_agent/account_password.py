"""Set the password of an existing member locally, without printing secrets or changing roles."""

import argparse
import sys
from getpass import getpass

from mercury_agent.application.accounts import valid_password
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.core.config import Settings
from mercury_agent.infra.sql_store import database_for
from mercury_agent.tenancy import Tenant, tenant_settings


def main():
    parser = argparse.ArgumentParser(description="在服务器终端设置现有工作区账号的密码")
    parser.add_argument("tenant", help="工作区标识")
    parser.add_argument("username", help="已有用户名")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("请使用交互终端，密码不能通过命令行参数或管道提供。")
    settings = Settings()
    configured = {t["id"]: Tenant.model_validate(t) for t in settings.tenants}
    if args.tenant in configured:
        selected = tenant_settings(settings, configured[args.tenant])
    elif args.tenant == "default" and not configured:
        selected = settings
    else:
        from mercury_agent.application.workspaces import WorkspaceDirectory

        directory = WorkspaceDirectory(settings, [], None)
        with directory._connection() as db:
            tenant = db.execute(
                "SELECT name FROM tenant_directory WHERE id=? AND managed=1", (args.tenant,)
            ).fetchone()
        if not tenant:
            parser.error("工作区不存在。")
        selected = tenant_settings(
            settings, Tenant(id=args.tenant, name=tenant["name"], keys={}, admins=())
        )
    store = LocalDataService(database_for(selected)).accounts
    account = store.by_username(args.username)
    if not account or (
        account["provisioned"] and account["user_id"] not in selected.connector_access_keys
    ):
        parser.error("未找到该工作区账号。")
    password = getpass("新密码（8–128 个字符）")
    if not valid_password(password) or password != getpass("再次输入新密码"):
        parser.error("密码无效或两次输入不一致。")
    if not store.replace_password(account, password):
        parser.error("账号刚刚发生变化，请重试。")
    print("已设置密码，原网页登录会话已失效。")


if __name__ == "__main__":
    main()
