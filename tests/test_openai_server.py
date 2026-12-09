"""A self-hosted server that speaks OpenAI's Images API (stable-diffusion.cpp's
sd-server, LocalAI and the like) in place of OpenAI: its address and size
under Settings › Generative AI, no key needed, nothing charged.
No network: every call is faked."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from flask import Flask

from app import fal, gemini_images, genai, openai_images
from app.main import REPO_ROOT, create_app

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
REF = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nref").decode()
SERVER = "http://192.168.1.20:1234/v1"


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_IMAGE_SIZE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "FAL_KEY",
        "FAL_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(openai_images, "_BOUND_STORE", None)
    monkeypatch.setattr(gemini_images, "_BOUND_STORE", None)


@pytest.fixture
def posted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, body: bytes, content_type: str, key: str, timeout: float) -> Any:
        calls.append({"url": url, "body": body, "key": key})
        return {"data": [{"b64_json": base64.b64encode(JPEG).decode()}]}

    monkeypatch.setattr(openai_images, "_post", fake_post)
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


@pytest.mark.parametrize(
    ("typed", "clean"),
    [
        ("", ""),
        ("  http://nas:1234/v1/ ", "http://nas:1234/v1"),
        ("192.168.1.20:1234/v1", "http://192.168.1.20:1234/v1"),
        ("https://img.example/v1", "https://img.example/v1"),
    ],
)
def test_an_address_is_cleaned(typed: str, clean: str) -> None:
    assert openai_images.clean_base_url(typed) == clean


@pytest.mark.parametrize(
    ("aspect", "edge", "size"),
    [
        ("4:3", 800, "800x608"),
        ("3:4", 800, "608x800"),
        ("1:1", 1024, "1024x1024"),
        ("16:9", 1024, "1024x576"),
        ("nonsense", 800, "800x608"),
    ],
)
def test_server_sizes_keep_the_aspect_in_multiples_of_16(aspect: str, edge: int, size: str) -> None:
    assert openai_images.server_size_for(aspect, edge) == size


def test_without_an_address_nothing_changes(posted: list[dict[str, Any]]) -> None:
    assert openai_images.server() == "" and openai_images.resolve_key() == ""
    openai_images.generate("sk-test", "p", refs=[REF], aspect="4:3")
    (call,) = posted
    assert call["url"] == "https://api.openai.com/v1/images/edits"
    assert b'name="size"\r\n\r\n1536x1024' in call["body"]


def test_the_environment_can_name_a_server(
    posted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", SERVER + "/")
    monkeypatch.setenv("OPENAI_IMAGE_SIZE", "800")
    assert openai_images.resolve_key() == openai_images.NO_KEY
    openai_images.generate(openai_images.resolve_key(), "p", refs=[REF], aspect="4:3")
    (call,) = posted
    assert call["url"] == SERVER + "/images/edits" and call["key"] == openai_images.NO_KEY
    assert b'name="size"\r\n\r\n800x608' in call["body"]


def test_a_saved_server_paints_every_picture_and_charges_nothing(
    app: Flask, posted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = app.config["SETTINGS_STORE"]
    with app.app_context():
        assert fal.painting_key({}) == ""
        genai.save(store, {"openai_base_url": SERVER, "openai_size": "800", "openai_api_key": ""})
        assert fal.painting_key({}) == fal.DIRECT_ONLY
    # A painting thread has no app context: the bound store answers.
    openai_images.bind_store(store)
    monkeypatch.setattr(fal, "_http_json", lambda *a, **k: pytest.fail("went to fal.ai"))
    charged: list[tuple[int, str]] = []
    client = fal.FalClient(
        fal.DIRECT_ONLY, gemini_key="", charge=lambda c, m: charged.append((c, m))
    )
    client.generate("nano_banana", "a heron", refs=[REF], aspect="4:3")
    client.generate("flux_schnell", "a heron", aspect="1:1")
    assert [c["url"] for c in posted] == [SERVER + "/images/edits", SERVER + "/images/generations"]
    assert b'name="size"\r\n\r\n800x608' in posted[0]["body"]
    assert b'"size": "800x800"' in posted[1]["body"]
    assert charged == [] and client.spent_cents == 0


def test_errors_name_the_server_not_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", SERVER)

    def refuse(*a: Any, **k: Any) -> Any:
        raise TimeoutError

    monkeypatch.setattr(openai_images, "_post", refuse)
    with pytest.raises(openai_images.OpenAIError, match="The image server took too long"):
        openai_images.generate(openai_images.NO_KEY, "p", refs=[REF])


def test_the_check_asks_the_server_for_its_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", SERVER)
    asked: list[str] = []

    class Answer:
        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"data": [{"id": "sd-cpp-local"}]}'

    def fake_urlopen(req: Any, timeout: float) -> Answer:
        asked.append(req.full_url)
        return Answer()

    monkeypatch.setattr(openai_images.urllib.request, "urlopen", fake_urlopen)
    ok, note = openai_images.check_key(openai_images.resolve_key())
    assert ok and asked == [SERVER + "/models"] and "sd-cpp-local" in note


def test_the_page_saves_the_server_and_check_uses_it(
    app: Flask, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = app.test_client()
    client.post("/setup", data={"password": "abcdefgh", "password_confirm": "abcdefgh"})
    page = client.get("/settings/genai").get_data(as_text=True)
    assert 'name="openai_base_url"' in page and 'name="openai_size"' in page
    seen: list[str] = []
    monkeypatch.setattr(
        openai_images, "check_key", lambda key: (seen.append(openai_images.server()) or True, "ok")
    )
    resp = client.post(
        "/settings/genai/check-openai",
        data={"openai_api_key": "", "openai_base_url": "nas:1234/v1", "openai_size": "800"},
    )
    assert resp.status_code == 302 and "ok_openai=1" in resp.location
    assert seen == ["http://nas:1234/v1"]
    vals = app.config["SETTINGS_STORE"].get_for_runtime("app", "openai", openai_images.FIELDS)
    assert vals["base_url"] == "http://nas:1234/v1" and int(vals["size"]) == 800
    page = client.get("/settings/genai").get_data(as_text=True)
    assert "Own server" in page and "http://nas:1234/v1" in page


def test_a_server_is_given_longer_than_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    waited: list[float] = []

    def fake_post(url: str, body: bytes, content_type: str, key: str, timeout: float) -> Any:
        waited.append(timeout)
        return {"data": [{"b64_json": base64.b64encode(JPEG).decode()}]}

    monkeypatch.setattr(openai_images, "_post", fake_post)
    openai_images.generate("sk-test", "p", refs=[REF])
    monkeypatch.setenv("OPENAI_BASE_URL", SERVER)
    openai_images.generate(openai_images.NO_KEY, "p", refs=[REF])
    assert waited == [openai_images.TIMEOUT_S, openai_images.SERVER_TIMEOUT_S]
