"""使用已登录的本机飞书 CLI。服务只核对身份和执行白名单只读命令。"""

import asyncio
import hashlib
import json
import math
import os
import re
import signal
from dataclasses import dataclass
from typing import Literal

from .feishu_gateway import DOMAINS, ROUTES
from .feishu_sandbox import CLILaunch, cli_workspace
from .feishu_tools import SCOPES, build_args, render_result
from .pool import ConnectorError

_STATUS_ARGS = ["auth", "status", "--json"]
_MAX_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class FeishuStatus:
    """仅保存应用及用户的组合摘要，不向上层提供用户标识或令牌。"""

    state: Literal["ready", "missing", "login_required", "unavailable"]
    account: str = ""
    scopes: frozenset[str] = frozenset()


def _needs_refresh(payload: dict) -> bool:
    identities = payload.get("identities")
    user = identities.get("user") if isinstance(identities, dict) else None
    return (
        payload.get("brand") == "feishu"
        and isinstance(user, dict)
        and user.get("available") is True
        and user.get("status") == user.get("tokenStatus") == "needs_refresh"
    )


def _status(payload: dict) -> FeishuStatus:
    # lark-cli 默认身份也可能为 bot，只认当前应用下的 user 登录态。
    if payload.get("brand") != "feishu":
        return FeishuStatus("unavailable")
    app_id = payload.get("appId")
    identities = payload.get("identities")
    user = identities.get("user") if isinstance(identities, dict) else None
    if (
        not isinstance(user, dict)
        or user.get("available") is not True
        or user.get("status") != "ready"
        or user.get("tokenStatus") != "valid"
        or not isinstance(app_id, str)
        or not app_id.strip()
        or not isinstance(user.get("openId"), str)
        or not user["openId"].strip()
    ):
        return FeishuStatus("login_required")
    raw = user.get("scope", "")
    if not isinstance(raw, str):
        return FeishuStatus("unavailable")
    scopes = frozenset(filter(None, re.split(r"[\s,]+", raw)))
    # 使用组合键以区分不同应用下的同一用户。摘要仅在本地用来核对绑定。
    account = hashlib.sha256(f"{app_id}:{user['openId']}".encode()).hexdigest()
    return FeishuStatus("ready", account, scopes)


async def _stop(process: asyncio.subprocess.Process) -> None:
    # npm 安装的 lark-cli 是 Node 包装器，会再启动二进制子进程。一起清理整个进程组。
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        elif process.returncode is None:
            process.kill()
    except ProcessLookupError:
        pass
    # 超量输出可能已让 stdout 管道暂停接收，先排空再 wait，避免退出时死锁。
    await process.communicate()


class FeishuCLI:
    """命令路径只由管理员配置，所有工具参数都必须经 build_args 校验。"""

    def __init__(self, command: str = "lark-cli", timeout: float = 25) -> None:
        if not command or "\0" in command or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("飞书 CLI 路径不能为空，超时时间必须为正")
        self._command = command
        self._timeout = timeout
        self._refresh_lock = asyncio.Lock()

    async def _start(self, launch: CLILaunch) -> asyncio.subprocess.Process:
        launching = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *launch.argv,
                cwd=launch.cwd,
                env=launch.env,
                stdin=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                start_new_session=os.name == "posix",
            )
        )
        try:
            return await asyncio.shield(launching)
        except asyncio.CancelledError:
            # 操作系统可能已创建进程，等拿到句柄后才能把包装器及其子进程一起终止。
            try:
                process = await launching
            except OSError:
                pass
            else:
                await asyncio.shield(_stop(process))
            raise

    async def _capture(self, args: list[str]) -> bytes:
        """丢弃 stderr 和非成功输出，禁止凭据、个人信息或文档原文出现在异常中。"""
        try:
            async with asyncio.timeout(self._timeout):
                with cli_workspace(self._command, args) as launch:
                    process = await self._start(launch)
                    try:
                        output = bytearray()
                        while chunk := await process.stdout.read(65536):
                            if len(output) + len(chunk) > _MAX_BYTES:
                                raise ConnectorError("output_too_large")
                            output.extend(chunk)
                        return_code = await process.wait()
                    except BaseException:
                        await asyncio.shield(_stop(process))
                        raise
        except TimeoutError:
            raise ConnectorError("timeout") from None
        except FileNotFoundError:
            raise ConnectorError("missing") from None
        except OSError:
            raise ConnectorError("unavailable") from None
        if return_code:
            raise ConnectorError("tool_error")
        return bytes(output)

    async def command_help(self, path: str) -> str:
        """只查服务端认可的路径。即使模型误传 flags 也不拼进 argv。"""
        if path and path not in DOMAINS and path not in ROUTES:
            raise ConnectorError("invalid_command")
        raw = await self._capture([*path.split(), "--help"])
        return raw.decode("utf-8", errors="replace")

    async def _run(self, args: list[str]) -> dict:
        output = await self._capture(args)
        try:
            payload = json.loads(output.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ConnectorError("invalid_response") from None
        if not isinstance(payload, dict):
            raise ConnectorError("invalid_response")
        if payload.get("ok", True) is not True or payload.get("code", 0) != 0:
            raise ConnectorError("tool_error")
        return payload

    async def status(self) -> FeishuStatus:
        """优先本地核对。仅在 CLI 明确提示可刷新时，验证旧授权并重新读取状态。"""
        try:
            payload = await self._run(_STATUS_ARGS)
            if _needs_refresh(payload):
                # 同一 CLI 登录态共用一把锁，避免并发刷新同一份授权。
                async with self._refresh_lock:
                    payload = await self._run(_STATUS_ARGS)
                    if _needs_refresh(payload):
                        await self._run(["auth", "status", "--verify", "--json"])
                        # v1.0.101 的 verify 可能仍返回刷新前的快照，以再次读取为准。
                        payload = await self._run(_STATUS_ARGS)
            return _status(payload)
        except ConnectorError as exc:
            return FeishuStatus("missing" if exc.code == "missing" else "unavailable")
        except UnicodeError:
            return FeishuStatus("unavailable")

    async def application_scopes(self, *, account: str | None) -> frozenset[str] | None:
        """授权确认或手动刷新时核对同一应用的用户权限。不代替用户授权，不暴露应用 ID。"""
        try:
            payload = await self._run(["auth", "scopes", "--json"])
            current = await self._run(_STATUS_ARGS)
            status = _status(current)
        except (ConnectorError, UnicodeError):
            return None
        scopes = payload.get("userScopes")
        if (
            (
                account is not None
                and (not account or status.state != "ready" or status.account != account)
            )
            or current.get("brand") != "feishu"
            or not payload.get("appId")
            or payload.get("appId") != current.get("appId")
            or payload.get("brand") != "feishu"
            or not isinstance(scopes, list)
            or not all(isinstance(s, str) and s.strip() for s in scopes)
        ):
            return None
        return frozenset(scopes)

    async def _check(self, name: str, account: str) -> None:
        current = await self.status()
        if current.state != "ready":
            raise ConnectorError(current.state)
        if not account or current.account != account:
            raise ConnectorError("account_changed")
        if not current.scopes.issuperset(SCOPES[name]):
            raise ConnectorError("missing_scope")

    async def invoke(self, name: str, arguments: dict, *, account: str) -> str:
        """调用前核对绑定和授权。执行中切换账号时，丢弃本次结果。"""
        args = build_args(name, arguments)
        try:
            async with asyncio.timeout(self._timeout):
                await self._check(name, account)
                payload = await self._run(args)
                await self._check(name, account)
                return render_result(name, payload)
        except TimeoutError:
            raise ConnectorError("timeout") from None
