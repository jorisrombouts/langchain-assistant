"""Settings: defaults load without any API key, and env vars override them."""

import pytest

from langchain_assistant.settings import Settings


def test_defaults_load_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    assert settings.answer_model == "claude-haiku-5-5"
    assert settings.anthropic_api_key is None


def test_env_var_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_RETRIES", "5")
    settings = Settings(_env_file=None)

    assert settings.max_retries == 5
