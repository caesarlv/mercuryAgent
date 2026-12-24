"""飞书 CLI 设备授权。保持一个本地进程等待用户，只将首行中的验证地址交给本人。"""

import asyncio
import json
import math
import re
from time import monotonic
from urllib.parse import parse_qsl, unquote, urlsplit
from uuid import uuid4

import segno

from .credentials import CredentialError
from .feishu_cli import FeishuCLI, _stop
from .feishu_common import _HOST
from .feishu_sandbox import cli_workspace


def _login_error() -> CredentialError:
    return CredentialError(502, "login_failed", "飞书 CLI 授权未完成，请检查本机登录与应用权限。")


def _challenge(line: bytes) -> dict:
    """只允许飞书 HTTPS 验证页。服务不请求该链接，也不接受嵌套跳转或令牌参数。"""
    if len(line) > 16384:
        raise ValueError
    event = json.loads(line)
    if not isinstance(event, dict) or event.get("event") != "device_authorization":
        raise ValueError
    url = event.get("verification_uri_complete")
    expires = event.get("expires_in")
    if type(expires) is not int or not 1 <= expires <= 3600:
        raise ValueError
    if not isinstance(url, str) or not re.fullmatch(r"https://[!-~]{1,4096}", url):
        raise ValueError
    parts = urlsplit(url)
    if not re.fullmatch(_HOST, parts.netloc) or parts.fragment:
        raise ValueError
    path = unquote(parts.path)
    if any(c in url for c in "\\<>\"'") or "//" in path or "\\" in path:
        raise ValueError
    for key, value in parse_qsl(parts.query, keep_blank_values=True, max_num_fields=24):
        if re.search(r"redirect|return|next|callback|token|device.?code|secret|url|uri", key, re.I):
            raise ValueError
        if "//" in unquote(value) or "\\" in unquote(value):
            raise ValueError
    # 直接在内存编码已验证的飞书链接，不写入磁盘，也不交给第三方制码服务。
    result = {"verification_url": url, "expires_in": expires}
    try:
        result["qr_data_uri"] = segno.make_qr(url, error="m").png_data_uri(scale=6, border=4)
    except segno.DataOverflowError:
        # 极长链接超出二维码容量时仍允许用户打开原链接。
        pass
    return result


class FeishuLogin:
    """调用方负责校验申请范围和本地身份，并对同一登录态的管理操作串行加锁。"""

    def __init__(self, cli: FeishuCLI):
        self.cli = cli
        self._task: asyncio.Task[str] | None = None
        self._pending: dict | None = None
        self._scopes: frozenset[str] = frozenset()
        self._deadline = 0.0
        self.attempt_id: str | None = None

    def match(self, attempt_id: str | None) -> None:
        # 旧页不能检查或取消另一个页面刚刚换发的二维码。
        if attempt_id and attempt_id != self.attempt_id:
            raise CredentialError(409, "login_replaced", "扫码请求已更换，请重新打开授权。")

    async def start(self, scopes: frozenset[str]) -> dict:
        if (
            not isinstance(scopes, (set, frozenset))
            or not scopes
            or any(
                not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.:-]{0,127}", s)
                for s in scopes
            )
        ):
            # 不允许空 --scope 触发 CLI 默认的全业务域申请。
            raise CredentialError(400, "invalid_scope", "请选择有效的飞书授权范围。")
        if self._task is not None and not self._task.done():
            remaining = math.ceil(self._deadline - monotonic())
            if self._pending and scopes == self._scopes and remaining > 0:
                return {**self._pending, "expires_in": remaining}
            raise CredentialError(409, "login_pending", "另一次扫码正在等待，申请范围不同。")
        self.attempt_id = uuid4().hex
        self._scopes = frozenset(scopes)
        self._pending = None
        args = ["auth", "login", "--scope", " ".join(sorted(scopes)), "--json"]
        first = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._run(args, first), name="feishu-login")

        # 启动失败、用户取消或任务尚未调度即结束时也需唤醒等待首行的请求。
        def wake_up(task):
            if task is self._task:
                self._pending = None
            if not first.done():
                first.set_result(None)

        self._task.add_done_callback(wake_up)
        try:
            challenge = await first
        except asyncio.CancelledError:
            await self.cancel()
            raise
        if challenge is None:
            raise _login_error()
        return challenge

    async def _run(self, args: list[str], first: asyncio.Future) -> str:
        try:
            with cli_workspace(self.cli._command, args) as launch:
                process = None
                finished = False
                try:
                    async with asyncio.timeout(self.cli._timeout):
                        process = await self.cli._start(launch)
                        challenge = _challenge(await process.stdout.readline())
                        # 只在当前进程等待期间保留副本。相同申请可在刷新后重新显示。
                        challenge["attempt_id"] = self.attempt_id
                        self._pending = challenge.copy()
                        self._deadline = monotonic() + challenge["expires_in"]
                        first.set_result(challenge)
                    # 不启用 --no-wait，设备码和保存登录态的操作均留在原 CLI 内。
                    async with asyncio.timeout(challenge["expires_in"]):
                        # 只排空后续输出，不保留用户信息、身份标识、错误或令牌。
                        size = 0
                        while chunk := await process.stdout.read(8192):
                            size += len(chunk)
                            if size > 1024 * 1024:
                                raise ValueError
                        code = await process.wait()
                        finished = True
                        return "completed" if code == 0 else "failed"
                finally:
                    # npm 包装器可能先退出，仍持有输出管道的同组进程也要回收。
                    if process is not None and not finished:
                        await asyncio.shield(_stop(process))
        except TimeoutError:
            return "expired"
        except Exception:
            # 避免后台任务异常日志和异常链带出 CLI 原始输出。
            return "failed"

    async def check(self) -> str:
        task = self._task
        if task is None or task.cancelled():
            return "expired"
        if not task.done():
            return "pending"
        state = task.result()
        if state == "failed":
            raise _login_error()
        return state

    async def cancel(self) -> None:
        self._pending = None
        self.attempt_id = None
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
