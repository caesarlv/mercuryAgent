"""把本机一个飞书登录态绑定到一个 Mercury 账号，只向模型公开已授权的动作。"""

import asyncio
from time import monotonic

from .credentials import CredentialError
from .feishu_cli import FeishuCLI, FeishuStatus
from .feishu_gateway import describe_help, help_paths
from .feishu_login import FeishuLogin
from .feishu_tools import SCOPES
from .pool import ConnectorError
from .registry import ConnectorRegistry

OWNER = "local-user"
_ERRORS = {
    "missing": "未找到 lark-cli，请检查服务启动时的 PATH 或 FEISHU_CLI_PATH。",
    "login_required": "请先在飞书卡片完成个人授权，再确认本站授权。",
    "unavailable": "无法检查飞书 CLI，请确认使用飞书版和当前登录状态。",
    "account_changed": "飞书登录账号或应用已变化，请切回原账号，或先撤销原绑定再重新授权。",
}


def parse_actions(actions: list[str] | None) -> frozenset[str]:
    """只接收页面展示的稳定操作名。用户和模型都不能提供原始 OAuth scope。"""
    if (
        not actions
        or len(set(actions)) != len(actions)
        or not set(actions) <= {f"feishu_{n}" for n in SCOPES}
    ):
        raise CredentialError(422, "invalid_scope", "请至少选择一项有效的飞书只读操作，不可重复。")
    return frozenset(n.removeprefix("feishu_") for n in actions)


class FeishuBinding:
    """授权只保存账号摘要。短缓存只参与选工具，执行前后由 CLI 再次核实。"""

    def __init__(self, registry: ConnectorRegistry, cli: FeishuCLI):
        self.registry = registry
        self.cli = cli
        self.login = FeishuLogin(cli)
        self._requested: frozenset[str] = frozenset()
        self.status: FeishuStatus | None = None
        self.app_scopes: frozenset[str] | None = None
        self._expires = 0.0
        self._lock = asyncio.Lock()
        self._calls: set[asyncio.Task[str]] = set()

    @property
    def account(self) -> str | None:
        return self.registry.accounts.get(("feishu", OWNER))

    @property
    def state(self) -> str:
        if not self.status:
            return "unchecked"
        if self.account and self.status.state == "ready" and self.account != self.status.account:
            return "account_changed"
        return self.status.state

    @property
    def selected(self) -> frozenset[str]:
        return self.registry.cli_actions.get(("feishu", OWNER), frozenset())

    def _scope_allowed(self, action: str) -> bool:
        return bool(
            self.state == "ready"
            and self.status
            and action in SCOPES
            and self.status.scopes.issuperset(SCOPES[action])
            and (self.app_scopes is None or self.app_scopes.issuperset(SCOPES[action]))
        )

    def available(self, user: str) -> set[str]:
        if user != OWNER or not self.account:
            return set()
        return {action for action in self.selected if self._scope_allowed(action)}

    def allowed(self, user: str, upstream: str) -> bool:
        available = self.available(user)
        if upstream in {"cli_help", "cli_execute"}:
            return bool(available)
        return upstream in available

    async def start_login(
        self, actions: list[str], *, incremental: bool = False, replace_pending: bool = False
    ) -> dict:
        selected = parse_actions(actions)
        scopes = frozenset(s for name in selected for s in SCOPES[name])
        async with self._lock:
            current = await self.cli.status()
            if current.state not in {"ready", "login_required"}:
                self._require_ready(current.state)
            if self.account and current.account and current.account != self.account:
                self._require_ready("account_changed")
            if incremental:
                # 对话补权只携带已选且已获准的只读范围，不顺带请求其他待开通项。
                retained = {
                    s for name in self.selected for s in SCOPES[name] if s in current.scopes
                }
                scopes |= retained
            # 应用权限快照只用于诊断。先向飞书申请扫码，再按实际授权判断可用范围。
            if replace_pending:
                await self.login.cancel()
            result = await self.login.start(scopes)
            self._requested = scopes
            self._expires = 0
            return result

    async def check_login(self, attempt_id: str | None = None) -> str:
        async with self._lock:
            self.login.match(attempt_id)
            self._expires = 0
            try:
                state = await self.login.check()
            except CredentialError:
                # CLI 可能在部分授权后以非零状态退出，旧缓存不能继续代表实际权限。
                self.status = await self.cli.status()
                if self.state == "account_changed":
                    self._require_ready(self.state)
                if self.state == "ready":
                    self.app_scopes = await self.cli.application_scopes(account=self.status.account)
                    missing = self._requested - self.status.scopes
                    if missing:
                        raise CredentialError(
                            409,
                            "missing_scope",
                            "这次扫码未获得全部权限。已有权限仍可使用，尚缺 "
                            + "、".join(sorted(missing)),
                        ) from None
                raise
            if state == "completed":
                self.status = await self.cli.status()
                self._require_ready(self.state)
                self.app_scopes = await self.cli.application_scopes(account=self.status.account)
                if not self.status.scopes.issuperset(self._requested):
                    raise CredentialError(
                        409,
                        "missing_scope",
                        "飞书未授予全部所选权限。请查看仍缺的权限，已授权的操作可继续使用。",
                    )
                if self.app_scopes is not None and not self.app_scopes.issuperset(self._requested):
                    raise CredentialError(
                        409,
                        "app_scope_missing",
                        "扫码已完成，应用仍缺少权限。请展开分组，把待开通的权限名交给应用管理员。",
                    )
            return state

    async def cancel_login(self, attempt_id: str | None = None):
        async with self._lock:
            self.login.match(attempt_id)
            await self.login.cancel()
            self._requested = frozenset()
            self._expires = 0

    @staticmethod
    def _require_ready(state: str) -> None:
        if state != "ready":
            raise CredentialError(409, state, _ERRORS.get(state, "请先绑定飞书。"))

    async def confirm_action(self, user: str, public_name: str, *, was_selected: bool) -> None:
        """审批只追加 checkpoint 中的一项。先核对本人、CLI 授权与应用权限。"""
        if user != OWNER:
            raise CredentialError(403, "connector_forbidden", "仅绑定本人可追加飞书授权。")
        name = next(iter(parse_actions([public_name])))
        async with self._lock:
            if was_selected and name not in self.selected:
                raise CredentialError(
                    409, "grant_changed", "原授权已撤销，请拒绝旧申请并重新提问。"
                )
            self.status = await self.cli.status()
            self._require_ready(self.state)
            if not self.status.account:
                self._require_ready("login_required")
            if not self.status.scopes.issuperset(SCOPES[name]):
                raise CredentialError(409, "missing_scope", "请先扫码获得此操作的飞书权限。")
            self.app_scopes = await self.cli.application_scopes(account=self.status.account)
            if not self._scope_allowed(name):
                raise CredentialError(
                    409, "app_scope_missing", "飞书应用仍缺少此权限，请联系管理员开通。"
                )
            if name not in self.selected:
                self.registry.grant(
                    "feishu",
                    user,
                    True,
                    account=self.status.account,
                    actions=self.selected | {name},
                )
            self._expires = monotonic() + 15

    async def set_grant(self, user: str, enabled: bool, actions: list[str] | None = None):
        if user != OWNER:
            raise CredentialError(403, "connector_forbidden", "本机飞书只允许绑定 local-user。")
        async with self._lock:
            if not enabled:
                self.registry.grant("feishu", user, False)
                await self.clear()
                return
            selected = parse_actions(actions)
            self.status = await self.cli.status()
            self._require_ready(self.status.state)
            if not self.status.account:
                self._require_ready("login_required")
            if self.account and self.account != self.status.account:
                self._require_ready("account_changed")
            # 更改授权时先阻止旧请求返回，尤其不能让取消勾选的内容落回模型。
            changed = self.selected != selected
            self.registry.grant("feishu", user, True, account=self.status.account, actions=selected)
            if changed:
                await self._cancel_calls()
            self._expires = monotonic() + 15

    async def refresh(self, user: str | None, *, force: bool = False) -> None:
        if user != OWNER or not self.account:
            return
        async with self._lock:
            account = self.account
            if not account:
                return
            if force or monotonic() >= self._expires:
                current = await self.cli.status()
                if current != self.status:
                    self.app_scopes = None
                self.status = current
                self._expires = monotonic() + 15
            if force:
                self._require_ready(self.state)
                # 后台常规刷新只看本机状态，主动核对或授权确认时才请求应用清单。
                self.app_scopes = await self.cli.application_scopes(account=account)
            # 旧版没有单项授权。首次核对成功只固化现有登录态可用的操作，新权限需手选。
            if self.state == "ready" and ("feishu", OWNER) not in self.registry.cli_actions:
                existing = frozenset(action for action in SCOPES if self._scope_allowed(action))
                self.registry.grant("feishu", OWNER, True, account=account, actions=existing)

    async def invoke(self, user: str, name: str, arguments: dict) -> str:
        account = self.account
        if not account or not self.allowed(user, name):
            raise ConnectorError("unauthorized")

        async def run():
            if name == "cli_help":
                path = arguments["path"]
                available = self.available(user)
                paths = help_paths(available, path)
                raw = await self.cli.command_help(path)
                return describe_help(path, paths, available, raw)
            return await self.cli.invoke(name, arguments, account=account)

        task = asyncio.create_task(run())
        self._calls.add(task)
        try:
            result = await task
            if account != self.account or not self.allowed(user, name):
                raise ConnectorError("unauthorized")
            return result
        except ConnectorError:
            self._expires = 0.0
            raise
        finally:
            self._calls.discard(task)

    async def clear(self) -> None:
        self._expires = 0.0
        self.status = None
        self.app_scopes = None
        await self.login.cancel()
        self._requested = frozenset()
        await self._cancel_calls()

    async def _cancel_calls(self) -> None:
        tasks = tuple(self._calls)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
