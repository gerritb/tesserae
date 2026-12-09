"""OpenAI's Images API as a second way to paint, next to fal.ai.

GPT Image was reachable only through fal.ai, which relays it at its own
price. With an OpenAI key under Settings › Generative AI (``app.openai.api_key``,
else ``OPENAI_API_KEY`` in the environment), :class:`app.fal.FalClient` sends
GPT Image calls straight to OpenAI instead, and an install with only an
OpenAI key paints every picture with GPT Image. Nothing else changes for a
widget: it still asks ``job.fal.generate(model, prompt, refs=...)``.

Two calls: ``/v1/images/generations`` (JSON, words alone) and
``/v1/images/edits`` (multipart, up to 16 reference pictures as files). The
answer carries the picture inline as base64. Reference pictures that are URLs
are fetched through :mod:`app.net_guard`, so a widget cannot point this at
the LAN.

The same client can talk to a self-hosted server that speaks this API
(stable-diffusion.cpp's ``sd-server``, LocalAI and the like): set a server
address under Settings (``app.openai.base_url``, else ``OPENAI_BASE_URL``)
and every call goes there instead of OpenAI. Such a server needs no key, so
with an address set the key is optional; it paints at the size set for it
(``app.openai.size``, the longer edge in pixels) rather than GPT Image's
fixed sizes, is given longer to answer (it paints one picture at a time,
so a widget's batch queues there), and costs nothing, so the budget is
not charged for it.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from typing import Any

API_BASE = "https://api.openai.com/v1"
MODEL = "gpt-image-2"
USER_AGENT = "tesserae/artwork"
TIMEOUT_S = 180.0
# How long a self-hosted server may take for one picture. It paints one at a
# time, so a widget that starts several waits for the ones ahead in its queue.
SERVER_TIMEOUT_S = 600.0
MAX_REFS = 16
MAX_REF_BYTES = 20 * 1024 * 1024
FIELDS: list[dict[str, Any]] = [
    {"name": "api_key", "secret": True},
    {"name": "base_url", "type": "string", "default": ""},
    {"name": "size", "type": "number", "default": 0},
]
# What is sent as the key to a self-hosted server that was given none: such
# servers ignore it, and every "is there a key" gate needs something.
NO_KEY = "none"
# The longer edge a self-hosted server paints at when none is set: small
# enough for a home GPU, large enough for any e-ink panel.
DEFAULT_SERVER_EDGE = 1024

_BOUND_STORE: Any = None


class OpenAIError(Exception):
    """A call that did not produce a picture, with a sentence for the widget."""

    def __init__(self, message: str, *, auth: bool = False) -> None:
        super().__init__(message)
        self.auth = auth


def bind_store(store: Any) -> None:
    """Remember the settings store, so a painting thread with no Flask app
    context can still find the key."""
    global _BOUND_STORE
    _BOUND_STORE = store


def _stored(store: Any, name: str) -> str:
    if store is None:
        return ""
    try:
        vals = store.get_for_runtime("app", "openai", FIELDS)
    except Exception:
        return ""
    return str(vals.get(name) or "").strip()


def _setting(name: str) -> str:
    """A stored value: the app's store, else the one bound for painting threads."""
    store = None
    with contextlib.suppress(Exception):
        from flask import current_app

        store = current_app.config.get("SETTINGS_STORE")
    return _stored(store, name) or _stored(_BOUND_STORE, name)


def clean_base_url(value: str) -> str:
    """An address as typed, made usable: no spaces or trailing slash, and
    ``http://`` when no scheme was given. Empty stays empty."""
    url = (value or "").strip().rstrip("/")
    if url and "://" not in url:
        url = f"http://{url}"
    return url


def server() -> str:
    """The self-hosted server's address, or empty for OpenAI itself."""
    return clean_base_url(_setting("base_url") or os.environ.get("OPENAI_BASE_URL", ""))


def api_base() -> str:
    return server() or API_BASE


def server_edge() -> int:
    """The longer edge, in pixels, a self-hosted server paints at."""
    raw = _setting("size") or os.environ.get("OPENAI_IMAGE_SIZE", "")
    try:
        edge = int(float(raw))
    except (TypeError, ValueError):
        return DEFAULT_SERVER_EDGE
    return max(256, min(edge, 2048)) if edge > 0 else DEFAULT_SERVER_EDGE


def resolve_key() -> str:
    """The OpenAI key: the one under Settings, else ``OPENAI_API_KEY``; with
    a self-hosted server and no key, :data:`NO_KEY`."""
    key = _setting("api_key") or os.environ.get("OPENAI_API_KEY", "").strip()
    return key or (NO_KEY if server() else "")


def size_for(aspect: str) -> str:
    """The Images API size nearest the aspect a widget asked for."""
    if aspect in ("1:1",):
        return "1024x1024"
    if aspect in ("3:4", "9:16", "2:3", "4:5"):
        return "1024x1536"
    return "1536x1024"


def server_size_for(aspect: str, edge: int) -> str:
    """The size nearest ``aspect`` with ``edge`` as its longer side, both
    sides multiples of 16 as diffusion models want them."""
    try:
        a, b = (float(v) for v in aspect.split(":", 1))
    except (AttributeError, ValueError):
        a, b = 4.0, 3.0
    if a <= 0 or b <= 0:
        a, b = 4.0, 3.0
    w, h = (edge, edge * b / a) if a >= b else (edge * a / b, edge)
    w, h = (max(16, round(v / 16) * 16) for v in (w, h))
    return f"{w}x{h}"


def _ref_bytes(ref: str) -> tuple[bytes, str]:
    """A reference picture as bytes and a MIME type: a data URI decoded, a
    public http(s) URL fetched through the outbound guard."""
    if ref.startswith("data:"):
        head, _, body = ref.partition(",")
        mime = head[5:].split(";", 1)[0] or "image/jpeg"
        try:
            raw = base64.b64decode(body, validate=False)
        except (ValueError, TypeError) as err:
            raise OpenAIError("a reference picture could not be read") from err
        return raw, mime
    from app import net_guard

    try:
        raw, mime = net_guard.fetch_bytes(ref, timeout=30, max_bytes=MAX_REF_BYTES)
    except Exception as err:
        raise OpenAIError(f"a reference picture could not be fetched ({err})") from err
    return raw, (mime or "image/jpeg")


def _multipart(fields: dict[str, str], files: list[tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"tesserae-{uuid.uuid4().hex}"
    out: list[bytes] = []
    for name, value in fields.items():
        out.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    for i, (name, raw, mime) in enumerate(files):
        ext = "png" if mime.endswith("png") else "webp" if mime.endswith("webp") else "jpg"
        out.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                f'filename="ref{i}.{ext}"\r\nContent-Type: {mime}\r\n\r\n'
            ).encode()
            + raw
            + b"\r\n"
        )
    out.append(f"--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


def _post(url: str, body: bytes, content_type: str, key: str, timeout: float) -> Any:
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": content_type,
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def who() -> str:
    """Who a message names: OpenAI, or the self-hosted server."""
    return "The image server" if server() else "OpenAI"


def explain(err: Exception) -> str:
    if isinstance(err, urllib.error.HTTPError):
        detail = ""
        with contextlib.suppress(Exception):
            payload = json.loads(err.read(2000).decode("utf-8", "replace"))
            detail = str((payload.get("error") or {}).get("message") or "")
        if err.code == 401:
            return f"{who()} refused the key (HTTP 401)"
        if err.code == 403:
            return f"{who()} refused the request (HTTP 403{': ' + detail[:200] if detail else ''})"
        if err.code == 429:
            return f"{who()} is rate-limiting or the account is out of credit (HTTP 429{': ' + detail[:160] if detail else ''})"
        return f"{who()} answered HTTP {err.code}{': ' + detail[:200] if detail else ''}"
    if isinstance(err, urllib.error.URLError):
        return f"{who()} could not be reached ({err.reason})"
    if isinstance(err, TimeoutError):
        return f"{who()} took too long to answer"
    return f"{type(err).__name__}: {str(err)[:200]}"


def generate(
    key: str,
    prompt: str,
    *,
    refs: Sequence[str] = (),
    aspect: str = "4:3",
    timeout: float = TIMEOUT_S,
    quality: str = "medium",
) -> bytes:
    """One JPEG from GPT Image: an edit from ``refs`` when there are any,
    else a picture from words alone, at ``quality`` (low, medium or high) and
    the Images API size nearest ``aspect``. Raises :class:`OpenAIError`."""
    if not key:
        raise OpenAIError("no OpenAI key")
    if server():
        timeout = max(timeout, SERVER_TIMEOUT_S)
    fields = {
        "model": MODEL,
        "prompt": prompt,
        "size": server_size_for(aspect, server_edge()) if server() else size_for(aspect),
        "quality": quality if quality in ("low", "medium", "high") else "medium",
        "output_format": "jpeg",
        "n": "1",
    }
    base = api_base()
    try:
        if refs:
            files = [("image[]", *_ref_bytes(r)) for r in list(refs)[:MAX_REFS]]
            body, ctype = _multipart(fields, files)
            answer = _post(f"{base}/images/edits", body, ctype, key, timeout)
        else:
            payload = {k: (1 if k == "n" else v) for k, v in fields.items()}
            answer = _post(
                f"{base}/images/generations",
                json.dumps(payload).encode("utf-8"),
                "application/json",
                key,
                timeout,
            )
    except OpenAIError:
        raise
    except Exception as err:
        auth = isinstance(err, urllib.error.HTTPError) and err.code == 401
        raise OpenAIError(explain(err), auth=auth) from err
    data = answer.get("data") if isinstance(answer, dict) else None
    first = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
    b64 = first.get("b64_json")
    if not b64:
        raise OpenAIError(f"{who()} sent no picture")
    try:
        raw = base64.b64decode(b64)
    except (ValueError, TypeError) as err:
        raise OpenAIError(f"{who()} sent a picture that could not be read") from err
    if not raw:
        raise OpenAIError(f"{who()} sent an empty picture")
    return raw


def check_key(key: str, timeout: float = 8.0) -> tuple[bool, str]:
    """(ok, a sentence). Lists the account's models, which costs nothing."""
    key = (key or "").strip()
    if not key:
        return False, "No key to check."
    req = urllib.request.Request(
        f"{api_base()}/models", headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            return False, f"{who()} refused the key."
        return False, f"{who()} answered HTTP {err.code}."
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
        return False, f"{who()} could not be reached ({type(err).__name__})."
    ids = {str(m.get("id")) for m in (payload.get("data") or []) if isinstance(m, dict)}
    if server():
        return True, f"The image server at {server()} answered" + (
            f", offering {', '.join(sorted(ids)[:3])}." if ids else "."
        )
    if ids and MODEL not in ids:
        return True, f"{who()} accepted the key, but this account does not list {MODEL} yet."
    return True, f"{who()} accepted the key."
