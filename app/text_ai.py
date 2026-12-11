"""A self-hosted language model that widgets can share: one on your network
that speaks OpenAI's Chat Completions API, such as llama.cpp's llama-server,
Ollama, LocalAI or vLLM.

Set under Settings › Generative AI as its address, the model to ask for and
an optional key of its own, stored as ``app.text_ai.url``, ``.model`` and
``.api_key``; ``TESSERAE_LLM_URL``, ``TESSERAE_LLM_MODEL`` and
``TESSERAE_LLM_KEY`` stand in for any left unset. ``.thinking``
(``TESSERAE_LLM_THINKING``) lets a model that thinks do so, and ``.timeout``
(``TESSERAE_LLM_TIMEOUT``) is how many seconds an answer may take. A widget asks it for words
without a key or provider of its own::

    try:
        from app import text_ai
    except ImportError:  # an older Tesserae
        text_ai = None
    if text_ai is not None and text_ai.available():
        summary = text_ai.complete("Summarise ...", system="You write for e-ink.")

It is only ever sent its own key. A model that thinks before it answers is
asked not to unless thinking is switched on
(``chat_template_kwargs.enable_thinking``, which servers that do not know it
ignore), and any ``<think>`` block that comes back is dropped, so a widget
gets the answer alone. Nothing is charged: it is your
own machine.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

FIELDS: list[dict[str, Any]] = [
    {"name": "url", "type": "string", "default": ""},
    {"name": "model", "type": "string", "default": ""},
    {"name": "api_key", "secret": True},
    {"name": "thinking", "type": "string", "default": ""},
    {"name": "timeout", "type": "number", "default": 0},
]
USER_AGENT = "tesserae/text-ai"
# A home machine may be busy with another request first.
TIMEOUT_S = 120.0
MAX_TOKENS = 1024
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

_BOUND_STORE: Any = None


class TextAIError(Exception):
    """A call that did not produce an answer, with a sentence for the widget."""


def bind_store(store: Any) -> None:
    """Remember the settings store, for widget threads with no app context."""
    global _BOUND_STORE
    _BOUND_STORE = store


def _stored(store: Any, name: str) -> str:
    if store is None:
        return ""
    try:
        vals = store.get_for_runtime("app", "text_ai", FIELDS)
    except Exception:
        return ""
    return str(vals.get(name) or "").strip()


def _setting(name: str) -> str:
    store = None
    with contextlib.suppress(Exception):
        from flask import current_app

        store = current_app.config.get("SETTINGS_STORE")
    return _stored(store, name) or _stored(_BOUND_STORE, name)


def clean_url(value: str) -> str:
    """An address as typed, made usable: no spaces or trailing slash, and
    ``http://`` when no scheme was given. Empty stays empty."""
    url = (value or "").strip().rstrip("/")
    if url and "://" not in url:
        url = f"http://{url}"
    return url


def url() -> str:
    """The server's address, or empty when none is set."""
    return clean_url(_setting("url") or os.environ.get("TESSERAE_LLM_URL", ""))


def model() -> str:
    """The model to ask for; servers with one model loaded take any name."""
    return _setting("model") or os.environ.get("TESSERAE_LLM_MODEL", "").strip() or "default"


def thinking() -> bool:
    """Whether a model that thinks before answering may."""
    raw = _setting("thinking") or os.environ.get("TESSERAE_LLM_THINKING", "")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def time_limit() -> float:
    """How long an answer may take, in seconds."""
    raw = _setting("timeout") or os.environ.get("TESSERAE_LLM_TIMEOUT", "")
    try:
        got = float(raw)
    except (TypeError, ValueError):
        return TIMEOUT_S
    return float(max(10, min(got, 1800))) if got > 0 else TIMEOUT_S


def own_key() -> str:
    return _setting("api_key") or os.environ.get("TESSERAE_LLM_KEY", "").strip()


def available() -> bool:
    """Whether a language model is set up for widgets to use."""
    return bool(url())


def _headers() -> dict[str, str]:
    head = {"Accept": "application/json", "User-Agent": USER_AGENT}
    key = own_key()
    if key:
        head["Authorization"] = f"Bearer {key}"
    return head


def explain(err: Exception) -> str:
    if isinstance(err, urllib.error.HTTPError):
        detail = ""
        with contextlib.suppress(Exception):
            payload = json.loads(err.read(2000).decode("utf-8", "replace"))
            got = payload.get("error")
            detail = str(got.get("message") if isinstance(got, dict) else got or "")
        if err.code in (401, 403):
            return f"The language model refused the key (HTTP {err.code})"
        return f"The language model answered HTTP {err.code}{': ' + detail[:200] if detail else ''}"
    if isinstance(err, urllib.error.URLError):
        return f"The language model could not be reached ({err.reason})"
    if isinstance(err, TimeoutError):
        return "The language model took too long to answer"
    return f"{type(err).__name__}: {str(err)[:200]}"


def answer_of(payload: Any) -> str:
    """The words of a Chat Completions answer, without any thinking."""
    choices = payload.get("choices") if isinstance(payload, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else {}
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):  # a server that answers in parts
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    text = _THINK.sub("", str(content or ""))
    if "</think>" in text:  # a template that opened the block itself
        text = text.split("</think>", 1)[1]
    return text.strip()


def complete(
    prompt: str,
    *,
    system: str = "",
    max_tokens: int = MAX_TOKENS,
    temperature: float = 0.7,
    timeout: float | None = None,
) -> str:
    """The model's answer to ``prompt``, after ``system`` when given. Raises
    :class:`TextAIError` with a sentence when there is none."""
    base = url()
    if not base:
        raise TextAIError("no language model is set up")
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    body = {
        "model": model(),
        "messages": messages,
        "max_tokens": max(1, int(max_tokens)),
        "temperature": float(temperature),
        "chat_template_kwargs": {"enable_thinking": thinking()},
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={**_headers(), "Content-Type": "application/json"},
        method="POST",
    )
    wait = time_limit() if timeout is None else timeout
    try:
        with urllib.request.urlopen(req, timeout=wait) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as err:
        raise TextAIError(explain(err)) from err
    text = answer_of(payload)
    if not text:
        raise TextAIError("The language model sent no answer")
    return text


def check(timeout: float = 8.0) -> tuple[bool, str]:
    """(ok, a sentence). Lists the server's models, which costs no tokens."""
    base = url()
    if not base:
        return False, "No language model address to check."
    req = urllib.request.Request(f"{base}/models", headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            return False, f"The language model at {base} refused the key."
        return False, f"The language model at {base} answered HTTP {err.code}."
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
        return False, f"The language model at {base} could not be reached ({type(err).__name__})."
    ids = sorted(str(m.get("id")) for m in (payload.get("data") or []) if isinstance(m, dict))
    note = f"The language model at {base} answered" + (
        f", offering {', '.join(ids[:3])}." if ids else "."
    )
    wanted = _setting("model") or os.environ.get("TESSERAE_LLM_MODEL", "").strip()
    if wanted and ids and wanted not in ids:
        note += f" It does not list {wanted}."
    return True, note
