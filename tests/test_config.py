"""Tests for CodeGuard configuration and CLI readiness checks."""

from __future__ import annotations

from codeguard import __version__
from codeguard.cli import main
from codeguard.config import Settings


def test_default_settings_graceful_degradation(monkeypatch: object) -> None:
    import os

    for key in list(os.environ):
        if key.startswith("CODEGUARD_"):
            monkeypatch.delenv(key, raising=False)  # type: ignore[attr-defined]

    settings = Settings(_env_file=None)
    assert settings.fail_open is True
    assert settings.max_comments_per_pr == 5
    assert settings.confidence_threshold == 0.75
    assert settings.max_agent_iterations == 8
    assert settings.enable_nit_comments is False

    warnings = settings.check_readiness()
    assert len(warnings) == 3
    assert any("gemini" in w for w in warnings)
    assert any("groq" in w for w in warnings)
    assert any("GitHub token" in w for w in warnings)


def test_settings_ready_when_credentials_provided() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key",
        github_token="ghp_testtoken",
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
    )
    assert settings.check_readiness() == []


def test_cli_version_and_doctor(capsys: object) -> None:
    assert main(["version"]) == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert __version__ in captured.out

    assert main(["doctor"]) == 0
    doctor_out = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "CodeGuard AI" in doctor_out
