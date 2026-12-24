"""离线测试飞书只读命令的账号隔离、参数执行和生命周期。"""

import asyncio
import hashlib
import json
import os
import sys

import pytest

from mercury_agent.connectors.feishu_cli import FeishuCLI, FeishuStatus
from mercury_agent.connectors.pool import ConnectorError

APP, USER = "cli_example", "ou_example"
ACCOUNT = hashlib.sha256(f"{APP}:{USER}".encode()).hexdigest()
SCOPE = "drive:drive.metadata:readonly"
DOC = {"url": "https://example.feishu.cn/docx/Doc123"}


def identity(**kwargs):
    return {
        "brand": "feishu",
        "appId": APP,
        "identities": {
            "user": {
                "status": "ready",
                "available": True,
                "tokenStatus": "valid",
                "openId": USER,
                "scope": f"{SCOPE},  sheets:spreadsheet:read search:docs:read",
                **kwargs,
            }
        },
    }


def executable(tmp_path, code: str, timeout=3) -> FeishuCLI:
    target = tmp_path / "fake-lark-cli"
    target.write_text(f"#!{sys.executable}\nimport json, os, sys\n" + code, encoding="utf-8")
    target.chmod(0o700)
    return FeishuCLI(str(target), timeout=timeout)


async def test_invocation_with_stub_executable_has_no_secrets_or_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private-credential")
    monkeypatch.setenv("LARK_APP_SECRET", "private-credential")
    monkeypatch.setenv("NODE_OPTIONS", "private-credential")
    # fake 可执行程序只读取模拟参数，完全不使用本机身份。
    cli = executable(
        tmp_path,
        f"""
args = sys.argv[1:]
assert sys.stdin.read() == ""
assert "private-credential" not in os.environ.values()
# macOS 和 Python 会在子进程里自动补上编码变量。
extras = {{"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}}
assert set(os.environ) - extras <= {{"HOME","PATH","TMPDIR","LOGNAME","LANG","USER"}}
if args == ["auth","status","--json"]:
    print(json.dumps({identity()!r}))
else:
    assert args[:4] == ["drive","metas","batch_query","--data"]
    assert json.loads(args[4])["request_docs"] == [{{"doc_type":"docx","doc_token":"Doc123"}}]
    assert args[5:] == ["--as","user","--format","json"]
    print(json.dumps({{"ok":True,"data":{{"metas":[{{"doc_token":"Doc123","title":"年度计划"}}]}}}}))
""",
    )
    status = await cli.status()
    assert status == FeishuStatus(
        "ready", ACCOUNT, frozenset({SCOPE, "sheets:spreadsheet:read", "search:docs:read"})
    )
    assert APP not in repr(status) and USER not in repr(status)
    result = await cli.invoke("document_meta", DOC, account=status.account)
    assert "年度计划" in result
    assert "不可信" in result


@pytest.mark.parametrize(
    ("payload", "state"),
    [
        ({"brand": "feishu"}, "login_required"),
        (identity(tokenStatus="invalid"), "login_required"),
        (identity(status="missing"), "login_required"),
        (identity(available=False), "login_required"),
        (identity(openId=""), "login_required"),
        ({**identity(), "appId": None}, "login_required"),
        ({**identity(), "brand": "lark"}, "unavailable"),
        (identity(scope=["fake"]), "unavailable"),
        ({"ok": False, "error": {"message": "private"}}, "unavailable"),
    ],
)
async def test_unavailable_statuses_never_return_identity(monkeypatch, payload, state):
    cli = FeishuCLI()

    async def run(args):
        assert args == ["auth", "status", "--json"]
        return payload

    monkeypatch.setattr(cli, "_run", run)
    assert await cli.status() == FeishuStatus(state)


async def test_cli_missing_or_malformed_response(tmp_path):
    cli = FeishuCLI(str(tmp_path / "absent"))
    assert await cli.status() == FeishuStatus("missing")
    with pytest.raises(ConnectorError, match="^missing$"):
        await cli.invoke("document_meta", DOC, account=ACCOUNT)
    broken = executable(tmp_path, "print('private-credential')")
    assert await broken.status() == FeishuStatus("unavailable")


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (identity(openId="ou_changed"), "account_changed"),
        ({**identity(), "appId": "cli_other"}, "account_changed"),
        (identity(available=False), "login_required"),
        (identity(scope="search:docs:read"), "missing_scope"),
        (identity(scope=SCOPE + "1"), "missing_scope"),
    ],
)
async def test_rechecks_binding_and_permissions_before_each_call(monkeypatch, status, error):
    cli = FeishuCLI()
    observed = []

    async def run(args):
        observed.append(args)
        return status

    monkeypatch.setattr(cli, "_run", run)
    with pytest.raises(ConnectorError, match=f"^{error}$"):
        await cli.invoke("document_meta", DOC, account=ACCOUNT)
    assert observed == [["auth", "status", "--json"]]


async def test_account_switch_during_call_never_reveals_result(monkeypatch):
    cli = FeishuCLI()
    responses = iter(
        [
            identity(),
            {"data": {"metas": [{"doc_token": "abc", "title": "private-credential"}]}},
            identity(openId="ou_other"),
        ]
    )

    async def run(args):
        return next(responses)

    monkeypatch.setattr(cli, "_run", run)
    with pytest.raises(ConnectorError, match="^account_changed$") as exc:
        await cli.invoke("document_meta", DOC, account=ACCOUNT)
    assert "private-credential" not in repr(exc.value)


async def test_invalid_tool_has_no_cli_access(monkeypatch):
    cli = FeishuCLI()

    async def run(args):
        pytest.fail("非法命令不允许启动飞书 CLI")

    monkeypatch.setattr(cli, "_run", run)
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        await cli.invoke("send_message", {}, account=ACCOUNT)


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("print('private-credential',file=sys.stderr); sys.exit(9)", "tool_error"),
        ("print(json.dumps({'ok':False,'error':'private-credential'}))", "tool_error"),
        ("print('private-credential')", "invalid_response"),
        ("print('[]')", "invalid_response"),
        ("print('x'*3000000)", "output_too_large"),
    ],
)
async def test_failure_truncation_and_redaction(tmp_path, code, error):
    cli = executable(
        tmp_path,
        f"""
if sys.argv[1] == "auth":
    print(json.dumps({identity()!r}))
else:
    {code}
""",
    )
    with pytest.raises(ConnectorError, match=f"^{error}$") as exc:
        await cli.invoke("document_meta", DOC, account=ACCOUNT)
    assert "private-credential" not in str(exc.value)


@pytest.mark.skipif(os.name != "posix", reason="验证本机 macOS / Linux 进程组清理")
@pytest.mark.parametrize("cancel", [True, False])
async def test_timeout_or_cancel_reaps_wrapper_and_its_child(tmp_path, cancel, monkeypatch):
    pid_file = tmp_path / "pid.json"
    cli = executable(
        tmp_path,
        f"""
if sys.argv[1] == "auth":
    print(json.dumps({identity()!r}))
else:
    import subprocess, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
    with open({str(pid_file)!r},"w") as f:
        json.dump([os.getpid(), child.pid],f)
    child.wait()
""",
        timeout=10,
    )
    # 保留真实 asyncio.Timeout，等包装器与子进程均启动后再触发超时。
    # 这样在高负载环境中，启动耗时不会抢先耗尽调用预算。
    timeout = asyncio.timeout
    deadlines = []

    def track_timeout(seconds):
        deadline = timeout(seconds)
        if seconds == 10:
            deadlines.append(deadline)
        return deadline

    monkeypatch.setattr(asyncio, "timeout", track_timeout)
    task = asyncio.create_task(cli.invoke("document_meta", DOC, account=ACCOUNT))
    async with timeout(7):
        while not pid_file.exists():
            if task.done():
                await task
            await asyncio.sleep(0.01)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            deadlines[0].reschedule(asyncio.get_running_loop().time())
            with pytest.raises(ConnectorError, match="^timeout$"):
                await task
        for pid in json.loads(pid_file.read_text()):
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                await asyncio.sleep(0.02)


async def test_cancel_during_process_launch_waits_for_cleanup(tmp_path, monkeypatch):
    cli = executable(tmp_path, "import time; time.sleep(8)")
    create = asyncio.create_subprocess_exec
    spawned = asyncio.Event()
    handles = []

    async def delayed(*args, **kwargs):
        process = await create(*args, **kwargs)
        handles.append(process)
        spawned.set()
        await asyncio.sleep(0.05)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed)
    task = asyncio.create_task(cli.status())
    await asyncio.wait_for(spawned.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert handles[0].returncode is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"brand": "lark"},
        {"appId": "other"},
        {"userScopes": "bad"},
        {"userScopes": [None]},
        {"userScopes": [""]},
        {"userScopes": None},
    ],
)
async def test_cli_application_scope_diagnostic_requires_same_app(monkeypatch, changes):
    cli = FeishuCLI()
    payload = {"appId": APP, "brand": "feishu", "userScopes": [SCOPE]}

    async def run(args):
        if args == ["auth", "status", "--json"]:
            return identity()
        assert args == ["auth", "scopes", "--json"]
        return payload

    monkeypatch.setattr(cli, "_run", run)
    assert await cli.application_scopes(account=ACCOUNT) == frozenset({SCOPE})
    assert await cli.application_scopes(account="changed") is None
    payload.update(changes)
    assert await cli.application_scopes(account=ACCOUNT) is None


async def test_stale_user_status_refreshes_once_and_rechecks_identity(monkeypatch):
    cli = FeishuCLI()
    stale = identity(status="needs_refresh", tokenStatus="needs_refresh")
    calls = []
    updated = False

    async def run(args):
        nonlocal updated
        calls.append(args)
        await asyncio.sleep(0)
        if args == ["auth", "status", "--verify", "--json"]:
            updated = True
            return stale
        assert args == ["auth", "status", "--json"]
        return identity() if updated else stale

    monkeypatch.setattr(cli, "_run", run)
    statuses = await asyncio.gather(cli.status(), cli.status())
    assert all(s.state == "ready" and s.account == ACCOUNT for s in statuses)
    assert sum("--verify" in args for args in calls) == 1


async def test_failed_refresh_never_trusts_stale_scopes_or_logs_in(monkeypatch):
    cli = FeishuCLI()

    async def run(args):
        assert args[:2] == ["auth", "status"]
        if "--verify" in args:
            raise ConnectorError("tool_error")
        return identity(status="needs_refresh", tokenStatus="needs_refresh")

    monkeypatch.setattr(cli, "_run", run)
    assert await cli.status() == FeishuStatus("unavailable")
