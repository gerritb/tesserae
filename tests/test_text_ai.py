"""A self-hosted language model widgets can share (llama.cpp's llama-server,
Ollama, LocalAI and the like): its address, model and optional key under
Settings › Generative AI, and the answer alone, without any thinking.
No network: every call is faked."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from flask import Flask

from app import genai, text_ai
from app.main import REPO_ROOT, create_app

SERVER = "http://192.168.1.20:8080/v1"


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TESSERAE_LLM_URL", "TESSERAE_LLM_MODEL", "TESSERAE_LLM_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(text_ai, "_BOUND_STORE", None)


class _Answer:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def _reply(content: Any) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": content}}]}
    ).encode()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: float) -> _Answer:
        calls.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(req.data) if req.data else None,
                "timeout": timeout,
            }
        )
        if req.full_url.endswith("/models"):
            return _Answer(b'{"data": [{"id": "qwen-dense"}]}')
        return _Answer(_reply("A quiet, readable screen."))

    monkeypatch.setattr(text_ai.urllib.request, "urlopen", fake_urlopen)
    return calls


@pytest.fixture
def app(tmp_path: Path) -> Flask:
    a = create_app(
        testing=False,
        data_root=tmp_path,
        plugins_dir=REPO_ROOT / "plugins",
        renderers_dir=REPO_ROOT / "renderers",
    )
    a.config["TESTING"] = True
    return a


def test_without_an_address_there_is_no_model() -> None:
    assert not text_ai.available()
    with pytest.raises(text_ai.TextAIError, match="no language model"):
        text_ai.complete("hello")


def test_a_question_goes_to_the_server_without_thinking(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", "192.168.1.20:8080/v1/")
    monkeypatch.setenv("TESSERAE_LLM_MODEL", "qwen-dense")
    assert text_ai.available()
    got = text_ai.complete("What is e-ink?", system="Be brief.", max_tokens=80)
    assert got == "A quiet, readable screen."
    (call,) = sent
    assert call["url"] == SERVER + "/chat/completions"
    assert "authorization" not in call["headers"]
    body = call["body"]
    assert body["model"] == "qwen-dense" and body["max_tokens"] == 80
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is e-ink?"},
    ]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    ("content", "answer"),
    [
        ("<think>hmm, let me see</think>\n\nPaper-like.", "Paper-like."),
        ("reasoning the template opened</think>Paper-like.", "Paper-like."),
        ([{"type": "text", "text": "Paper"}, {"type": "text", "text": "-like."}], "Paper-like."),
        ("  Paper-like.  ", "Paper-like."),
    ],
)
def test_the_answer_comes_without_its_thinking(content: Any, answer: str) -> None:
    assert text_ai.answer_of(json.loads(_reply(content))) == answer


def test_its_own_key_is_sent(sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", SERVER)
    monkeypatch.setenv("TESSERAE_LLM_KEY", "local-k")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    text_ai.complete("hi")
    assert sent[0]["headers"]["authorization"] == "Bearer local-k"


def test_errors_name_the_language_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", SERVER)

    def refuse(*a: Any, **k: Any) -> Any:
        raise TimeoutError

    monkeypatch.setattr(text_ai.urllib.request, "urlopen", refuse)
    with pytest.raises(text_ai.TextAIError, match="The language model took too long"):
        text_ai.complete("hi")


def test_an_empty_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", SERVER)
    monkeypatch.setattr(
        text_ai.urllib.request, "urlopen", lambda req, timeout: _Answer(_reply("<think>x</think>"))
    )
    with pytest.raises(text_ai.TextAIError, match="sent no answer"):
        text_ai.complete("hi")


def test_the_check_lists_the_models_and_names_a_missing_one(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", SERVER)
    ok, note = text_ai.check()
    assert ok and "qwen-dense" in note and "does not list" not in note
    monkeypatch.setenv("TESSERAE_LLM_MODEL", "llama-9000")
    ok, note = text_ai.check()
    assert ok and "does not list llama-9000" in note


def test_the_page_saves_the_model_and_check_uses_it(app: Flask, sent: list[dict[str, Any]]) -> None:
    client = app.test_client()
    client.post("/setup", data={"password": "abcdefgh", "password_confirm": "abcdefgh"})
    page = client.get("/settings/genai").get_data(as_text=True)
    assert 'name="llm_url"' in page and "Self-hosted language model" in page
    resp = client.post(
        "/settings/genai/check-llm",
        data={"llm_url": "nas:8080/v1", "llm_model": "qwen-dense", "llm_api_key": ""},
    )
    assert resp.status_code == 302 and "ok_llm=1" in resp.location
    assert [c["url"] for c in sent] == ["http://nas:8080/v1/models"]
    vals = app.config["SETTINGS_STORE"].get_for_runtime("app", "text_ai", text_ai.FIELDS)
    assert vals["url"] == "http://nas:8080/v1" and vals["model"] == "qwen-dense"
    with app.app_context():
        assert text_ai.available() and text_ai.model() == "qwen-dense"
        assert genai.for_admin(app.config["SETTINGS_STORE"])["llm_url"] == "http://nas:8080/v1"
    page = client.get("/settings/genai").get_data(as_text=True)
    assert "Widgets that write text can use http://nas:8080/v1 (qwen-dense)" in page


def test_thinking_and_the_time_limit_can_be_set(
    sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TESSERAE_LLM_URL", SERVER)
    text_ai.complete("hi")
    assert sent[0]["timeout"] == text_ai.TIMEOUT_S
    monkeypatch.setenv("TESSERAE_LLM_THINKING", "on")
    monkeypatch.setenv("TESSERAE_LLM_TIMEOUT", "300")
    text_ai.complete("hi")
    assert sent[1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent[1]["timeout"] == 300
    text_ai.complete("hi", timeout=12)
    assert sent[2]["timeout"] == 12


def test_the_page_saves_thinking_and_unticking_clears_it(app: Flask) -> None:
    client = app.test_client()
    client.post("/setup", data={"password": "abcdefgh", "password_confirm": "abcdefgh"})
    form = {"llm_url": SERVER, "llm_model": "qwen-dense", "llm_api_key": "", "llm_timeout": "300"}
    client.post("/settings/genai", data={**form, "llm_thinking": "on"})
    with app.app_context():
        assert text_ai.thinking() and text_ai.time_limit() == 300
    page = client.get("/settings/genai").get_data(as_text=True)
    assert "up to 300 seconds an answer, thinking first" in page
    client.post("/settings/genai", data=form)
    with app.app_context():
        assert not text_ai.thinking()
