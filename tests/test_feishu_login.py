"""设备授权的无网络测试。CLI 和子进程均为内存替身，绝不调用真实登录。"""

import asyncio
import base64
import json
import sys
from pathlib import Path

import pytest

from mercury_agent.connectors import feishu_login
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.connectors.feishu_cli import FeishuCLI
from mercury_agent.connectors.feishu_login import FeishuLogin

URL = "https://accounts.feishu.cn/oauth/device/verify?user_code=sample"
SCOPES = frozenset({"sheets:spreadsheet:read", "im:chat:read"})


def _event(**changes):
    payload = {
        "event": "device_authorization",
        "verification_uri_complete": URL,
        "expires_in": 300,
        "user_code": "private",
        "device_code": "private",
        **changes,
    }
    return json.dumps(payload).encode() + b"\n"


class Process:
    def __init__(self):
        self.stdout = asyncio.StreamReader()
        self.returncode = None
        self.exited = asyncio.Event()
        self.started = asyncio.Event()
        self.stop_count = 0
        self.launch = None

    async def start(self, launch):
        self.launch = launch
        self.started.set()
        return self

    def finish(self, code):
        self.returncode = code
        self.stdout.feed_eof()
        self.exited.set()

    async def wait(self):
        await self.exited.wait()
        return self.returncode


@pytest.fixture
async def flow(monkeypatch, tmp_path):
    # sys.executable 仅用于可执行文件定位，_start 不会创建任何真实进程。
    monkeypatch.setenv("HOME", str(tmp_path))
    cli = FeishuCLI(sys.executable)
    process = Process()
    monkeypatch.setattr(cli, "_start", process.start)

    async def stop(child):
        assert child is process
        child.stop_count += 1
        child.finish(-9)

    monkeypatch.setattr(feishu_login, "_stop", stop)
    return FeishuLogin(cli), process


async def _finished(login):
    async with asyncio.timeout(2):
        while (state := await login.check()) == "pending":
            await asyncio.sleep(0.005)
    return state


async def test_device_flow_exposes_verification_qr_and_reaps_process(flow, tmp_path):
    login, process = flow
    assert await login.check() == "expired"
    process.stdout.feed_data(_event())
    result = await login.start(SCOPES)
    assert await login.start(SCOPES) == result
    login.match(result["attempt_id"])
    with pytest.raises(CredentialError, match="请求已更换"):
        login.match("different")
    result.pop("attempt_id")
    prefix, image = result.pop("qr_data_uri").split(",", 1)
    assert prefix == "data:image/png;base64"
    assert base64.b64decode(image, validate=True).startswith(b"\x89PNG\r\n\x1a\n")
    assert result == {"verification_url": URL, "expires_in": 300}
    launch = process.launch
    assert launch.argv[1:] == (
        "auth",
        "login",
        "--scope",
        "im:chat:read sheets:spreadsheet:read",
        "--json",
    )
    assert launch.env["HOME"] == str(tmp_path)
    assert Path(launch.cwd).is_dir() and await login.check() == "pending"
    with pytest.raises(CredentialError) as caught:
        await login.start(frozenset({"im:chat:read"}))
    assert caught.value.code == "login_pending"
    process.stdout.feed_data(b'{"user_id":"private","access_token":"private"}\n')
    process.finish(0)
    assert await _finished(login) == "completed"
    assert login._pending is None
    assert not Path(launch.cwd).exists() and process.stop_count == 0


@pytest.mark.parametrize(
    "scope", [frozenset(), {""}, "all", {"im:chat:read --domain all"}, {"--json"}]
)
async def test_invalid_scope_never_launches_cli(flow, scope):
    login, process = flow
    with pytest.raises(CredentialError) as error:
        await login.start(scope)
    assert error.value.code == "invalid_scope" and not process.started.is_set()


@pytest.mark.parametrize(
    "line",
    [
        b"not-json private\n",
        b"[]\n",
        b"x" * 18000 + b"\n",
        _event(event="authorization_failed"),
        _event(expires_in=True),
        _event(expires_in=-1),
        _event(expires_in="300"),
        _event(expires_in=999999),
        _event(verification_uri_complete=None),
        _event(verification_uri_complete="http://accounts.feishu.cn/device"),
        _event(verification_uri_complete="https://accounts.feishu.cn.bad.invalid/device"),
        _event(verification_uri_complete="https://example.invalid@accounts.feishu.cn/device"),
        _event(verification_uri_complete="https://accounts.feishu.cn:8443/device"),
        _event(verification_uri_complete="https://accounts.feishu.cn\\@evil.invalid/"),
        _event(verification_uri_complete=URL + "&redirect_uri=https%3A%2F%2Fevil.invalid"),
        _event(verification_uri_complete=URL + "&device_code=private"),
        _event(verification_uri_complete=URL + "&access_token=private"),
        _event(verification_uri_complete=URL + "#private"),
        _event(verification_uri_complete="https://accounts.feishu.cn/%2Fevil.invalid"),
        _event(verification_uri_complete=URL + "&code=%252F%252Fevil.invalid"),
    ],
    ids=lambda line: f"invalid-{len(line)}",
)
async def test_unsafe_first_line_is_redacted_and_stops_cli(flow, line):
    login, process = flow
    process.stdout.feed_data(line)
    with pytest.raises(CredentialError) as error:
        await login.start(SCOPES)
    assert error.value.code == "login_failed"
    assert "private" not in str(error.value) and URL not in str(error.value)
    assert process.stop_count == 1 and not Path(process.launch.cwd).exists()


async def test_denied_login_does_not_return_cli_output(flow, caplog):
    login, process = flow
    process.stdout.feed_data(_event())
    await login.start(SCOPES)
    process.stdout.feed_data(b'{"event":"authorization_failed","error":"private"}\n')
    process.finish(1)
    with pytest.raises(CredentialError) as error:
        await _finished(login)
    assert error.value.code == "login_failed"
    assert "private" not in str(error.value) + caplog.text
    assert not Path(process.launch.cwd).exists()


async def test_oversized_after_login_output_stops_process(flow):
    login, process = flow
    process.stdout.feed_data(_event())
    await login.start(SCOPES)
    process.stdout.feed_data(b"x" * (1024 * 1024 + 1))
    with pytest.raises(CredentialError):
        await _finished(login)
    assert process.stop_count == 1


async def test_expiry_uses_own_deadline_and_cleans_up_without_polling(flow):
    login, process = flow
    process.stdout.feed_data(_event(expires_in=1))
    await login.start(SCOPES)
    await asyncio.wait_for(process.exited.wait(), timeout=2)
    assert await _finished(login) == "expired"
    assert process.stop_count == 1 and not Path(process.launch.cwd).exists()


async def test_first_line_timeout_terminates_child(flow):
    login, process = flow
    login.cli._timeout = 0.03
    with pytest.raises(CredentialError):
        await login.start(SCOPES)
    assert process.stop_count == 1 and not Path(process.launch.cwd).exists()


async def test_start_request_cancellation_also_stops_cli(flow):
    login, process = flow
    request = asyncio.create_task(login.start(SCOPES))
    await asyncio.wait_for(process.started.wait(), timeout=1)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert process.stop_count == 1 and not Path(process.launch.cwd).exists()


async def test_explicit_cancel_is_idempotent_and_releases_workspace(flow):
    login, process = flow
    process.stdout.feed_data(_event())
    await login.start(SCOPES)
    await login.cancel()
    await login.cancel()
    assert await login.check() == "expired"
    assert process.stop_count == 1 and not Path(process.launch.cwd).exists()


async def test_cancel_terminates_group_even_if_the_wrapper_has_exited(flow):
    login, process = flow
    process.stdout.feed_data(_event())
    await login.start(SCOPES)
    # 包装器结束，同组工具仍持有 stdout。
    process.returncode = 1
    await login.cancel()
    assert process.stop_count == 1


async def test_failed_launch_redacts_credential_error_and_cleans_workspace(flow, monkeypatch):
    login, _ = flow
    calls = []

    async def fail(launch):
        calls.append(launch.cwd)
        raise OSError("private")

    monkeypatch.setattr(login.cli, "_start", fail)
    with pytest.raises(CredentialError) as error:
        await login.start(SCOPES)
    assert error.value.code == "login_failed"
    assert "private" not in str(error.value)
    assert not Path(calls[0]).exists()
