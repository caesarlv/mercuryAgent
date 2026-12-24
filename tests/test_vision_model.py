"""视觉模型配置与构造行为。"""

import pytest

from mercury_agent.core.config import Settings
from mercury_agent.core.errors import ApplicationError
from mercury_agent.infra import runtime


def test_settings_reads_vision_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_VISION_MODEL", "vision-chat")

    settings = Settings(_env_file=None)

    assert settings.openai_vision_model == "vision-chat"


def test_create_vision_chat_model_requires_configuration():
    settings = Settings(_env_file=None, openai_api_key="test-key")

    with pytest.raises(ApplicationError) as exc_info:
        runtime.create_vision_chat_model(settings)

    assert exc_info.value.code == "vision_model_not_configured"
    assert exc_info.value.status_code == 422


def test_create_vision_chat_model_reuses_openai_client_options():
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        openai_base_url="https://example.test/v1",
        openai_model="text-chat",
        openai_vision_model="vision-chat",
    )

    model = runtime.create_vision_chat_model(settings)

    assert model.model_name == "vision-chat"
    assert model.openai_api_base == "https://example.test/v1"
    assert model.openai_api_key.get_secret_value() == "test-key"
    assert model.temperature == 0
    assert model.stream_usage is True
