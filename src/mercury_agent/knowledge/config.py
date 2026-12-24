"""本机用户边界沿用工作台，不能作为公网身份认证。"""

from dataclasses import dataclass

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT


@dataclass(frozen=True)
class Identity:
    user_id: str
    role: str = "editor"
    agent_name: str = KNOWLEDGE_AGENT

    @property
    def tenant_id(self) -> str:
        return "local" if self.user_id == "local-user" else f"personal:{self.user_id}"


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message
        super().__init__(message)
