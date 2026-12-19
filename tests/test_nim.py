from __future__ import annotations

import pytest

from sieve.agent.nim import NimClient, strip_thoughts


def test_google_models_fold_instructions_into_the_user_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-key")
    c = NimClient("gemini/gemma-3-27b-it", temperature=0.0)
    b = c.body("SYSTEM", "USER")
    assert b["model"] == "gemma-3-27b-it"
    assert b["messages"] == [{"role": "user", "content": "SYSTEM\n\nUSER"}]
    assert "chat_template_kwargs" not in b


def test_nim_models_keep_the_system_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-not-a-key")
    b = NimClient("nvidia/nemotron-3.5-lightning-30b-a3b").body("S", "U")
    assert b["messages"][0] == {"role": "system", "content": "S"}  # type: ignore[index]
    assert b["chat_template_kwargs"] == {"enable_thinking": False}


def test_missing_google_key_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        NimClient("gemini/gemma-4-31b-it")


def test_thought_blocks_are_dropped() -> None:
    assert strip_thoughts('<thought>try [1, 2]</thought>\n[{"formula": "close"}]') == (
        '[{"formula": "close"}]'
    )
    assert strip_thoughts("[1]") == "[1]"
    assert strip_thoughts("<thought>never closed [3]") == ""


def test_google_requests_turn_thinking_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    assert NimClient("gemini/gemma-4-26b-a4b-it").body("s", "u")["reasoning_effort"] == "none"
