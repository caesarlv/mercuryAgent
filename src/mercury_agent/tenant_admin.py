"""部署者在主机上维护租户清单。只把密钥写入 .env，不打印或写入日志。"""

import argparse
import json
import os
from pathlib import Path
from secrets import token_urlsafe

from dotenv import dotenv_values, set_key

from mercury_agent.core.config import PROJECT_ROOT
from mercury_agent.tenancy import Tenant


def manage(path: Path, action: str, tenant: str, *, name="", members=(), admin=False):
    if path.is_symlink() or not path.is_file():
        raise ValueError("请先创建项目 .env 常规文件。")
    env = dotenv_values(path, interpolate=False)
    if os.environ.get("TENANTS"):
        raise ValueError("进程环境已定义 TENANTS，请在部署环境中管理。")
    entries = json.loads(env.get("TENANTS") or "[]")
    if not isinstance(entries, list):
        raise ValueError("TENANTS 须为 JSON 数组")
    original = [Tenant.model_validate(entry) for entry in entries]
    ids = [entry.id for entry in original]
    if len(set(ids)) != len(ids):
        raise ValueError("租户 ID 重复")
    if action == "create":
        if tenant in ids:
            raise ValueError("租户已存在")
        if not members or len(members) != len(set(members)):
            raise ValueError("首位成员必须是管理员，成员不可重复")
        entries.append(
            dict(
                id=tenant,
                name=name or tenant,
                admins=[members[0]],
                keys={member: token_urlsafe(32) for member in members},
            )
        )
    else:
        if tenant not in ids or len(members) != 1:
            raise ValueError("租户不存在或未指定成员")
        member = members[0]
        entry = entries[ids.index(tenant)]
        if action == "add":
            if member in entry["keys"]:
                raise ValueError("该成员已存在")
            entry["keys"][member] = token_urlsafe(32)
            if admin:
                entry["admins"].append(member)
        elif member not in entry["keys"]:
            raise ValueError("成员不存在")
        elif action == "rotate":
            entry["keys"][member] = token_urlsafe(32)
        elif action == "revoke":
            del entry["keys"][member]
            entry["admins"] = [u for u in entry["admins"] if u != member]
        else:
            raise ValueError("不支持的操作")
    # 统一校验管理员仍有效。禁止在最后一名管理员撤权时退回本机免登录模式。
    for item in entries:
        Tenant.model_validate(item)
    value = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    if "${" in value:
        raise ValueError("清单不能包含环境变量替换表达式")
    path.chmod(0o600)
    set_key(str(path), "TENANTS", value, quote_mode="always")
    path.chmod(0o600)


def main():
    parser = argparse.ArgumentParser(description="管理 .env 中的租户与登录成员")
    ops = parser.add_subparsers(dest="action", required=True)
    init = ops.add_parser("create", help="创建租户，首位成员为管理员")
    init.add_argument("tenant")
    init.add_argument("members", nargs="+")
    init.add_argument("--name", default="")
    for op in ("add", "rotate", "revoke"):
        child = ops.add_parser(op)
        child.add_argument("tenant")
        child.add_argument("members", nargs=1)
        if op == "add":
            child.add_argument("--admin", action="store_true")
    try:
        manage(PROJECT_ROOT / ".env", **vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print("已更新 .env 的 TENANTS。请通过安全渠道分发对应成员的密钥，重启服务后生效。")


if __name__ == "__main__":
    main()
