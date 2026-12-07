"""HTTP insertion flow with a fake image transport and real page publication."""
import io
from pathlib import Path
import threading
import time

from PIL import Image
import pytest

from pipeline import manga_library, manga_page_generation, story_page_images


def picture(color="green"):
    output = io.BytesIO()
    Image.new("RGB", (40, 60), color).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as server
    directory = tmp_path / "demo"
    directory.mkdir()
    monkeypatch.setattr(server.config, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(story_page_images, "connection_status", lambda: {
        "configured": True, "label": "Test image connection", "message": "Configured"})
    calls = []
    entered, release = threading.Event(), threading.Event()
    release.set()

    class FakeMCP:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def call_tool(self, name, args, **kwargs):
            calls.append((name, args))
            entered.set()
            assert release.wait(5)
            output = Path(args["output_dir"]) / "page.png"
            output.write_bytes(picture("blue"))
            return {"images": [{"path": str(output)}]}

    monkeypatch.setattr(manga_page_generation, "ImageMCPClient", FakeMCP)
    manga_library.upload(directory, "123", picture())
    manga_library.upload(directory, "124", picture("red"))
    with server.app.test_client() as browser:
        yield browser, directory, calls, entered, release, server
    release.set()
    settle(directory)


def settle(directory):
    deadline = time.monotonic() + 5
    while str(directory.resolve()) in manga_page_generation._RUNNING and time.monotonic() < deadline:
        time.sleep(.01)
    assert str(directory.resolve()) not in manga_page_generation._RUNNING
    return manga_page_generation.status(directory)


BASE = "/api/project/demo/manga-pages"


def test_generate_http_saves_inserted_page_and_releases_project_claim(client):
    browser, directory, calls, _, _, server = client
    assert browser.get(BASE + "/generation").json["status"] == "idle"
    assert calls == []
    response = browser.post(BASE + "/generate", json={"label": "123_a", "after": "123", "prompt": "A map opens."})
    assert response.status_code == 202
    state = settle(directory)
    assert state["status"] == "ready", state
    assert len(calls) == 1 and calls[0][0] == "edit_image"
    saved = browser.get(BASE).json
    assert [row["label"] for row in saved["pages"]] == ["123", "123_a", "124"]
    assert browser.get(BASE + "/123_a/image").data == picture("blue")
    assert browser.get(BASE + "/123/image").data == picture()
    assert browser.get(BASE + "/124/image").data == picture("red")
    assert ("demo", "manga-page-generation") not in server._prompt_jobs


def test_inflight_generation_blocks_conflicts_and_reserved_label(client):
    browser, directory, calls, entered, release, server = client
    release.clear()
    try:
        assert browser.post(BASE + "/generate", json={"label": "123_a", "after": "123"}).status_code == 202
        assert entered.wait(5)
        assert browser.post(BASE + "/generate", json={"label": "123_b", "after": "123"}).status_code == 409
        assert browser.post("/api/project/demo/page-prompts", json={"action": "start"}).status_code == 409
        assert browser.patch(BASE + "/124", json={"label": "123_a"}).status_code == 409
        assert browser.get(BASE + "/generation").json["status"] == "running"
        assert len(calls) == 1
    finally:
        release.set()
    assert settle(directory)["status"] == "ready"
    assert ("demo", "manga-page-generation") not in server._prompt_jobs


@pytest.mark.parametrize("body", [[], {}, {"label": "../1"}, {"label": "123"},
                                  {"label": "123_a", "after": "missing"}, {"label": "123_a", "prompt": []},
                                  {"label": "123_a", "options": {"quality": "invalid"}},
                                  {"label": "123_a", "unsupported": True}])
def test_invalid_generation_requests_never_dispatch_or_hold_project_claim(client, body):
    browser, _, calls, _, _, server = client
    response = browser.post(BASE + "/generate", json=body)
    assert response.status_code in (400, 404, 409)
    assert calls == []
    assert ("demo", "manga-page-generation") not in server._prompt_jobs


def test_generation_unknown_project_is_404(client):
    browser, _, calls, _, _, _ = client
    assert browser.get("/api/project/missing/manga-pages/generation").status_code == 404
    assert browser.post("/api/project/missing/manga-pages/generate", json={"label": "1"}).status_code == 404
    assert calls == []


def test_middle_insertion_uses_selected_gap_even_with_later_filename(client):
    browser, directory, calls, _, _, _ = client
    manga_library.upload(directory, "123_a", picture("yellow"))
    manga_library.upload(directory, "999", picture("purple"))
    response = browser.post(BASE + "/generate", json={"label": "1000", "after": "123", "before": "123_a"})
    assert response.status_code == 202
    state = settle(directory)
    assert state["status"] == "ready", state
    assert state["after"] == "123" and state["before"] == "123_a"
    prompt = calls[0][1]["prompt"]
    assert "previous page 123 " in prompt and "next page 123_a " in prompt
    assert "previous page 999" not in prompt and "previous page 124" not in prompt
    assert [row["label"] for row in browser.get(BASE).json["pages"]] == ["123", "1000", "123_a", "124", "999"]


def test_stale_gap_rejected_before_dispatch_and_project_claim_released(client):
    browser, _, calls, _, _, server = client
    response = browser.post(BASE + "/generate", json={"label": "123_a", "after": "123", "before": None})
    assert response.status_code == 409
    assert calls == [] and ("demo", "manga-page-generation") not in server._prompt_jobs
    response = browser.post(BASE + "/generate", json={"label": "123_a"})
    assert response.status_code == 400
    assert calls == [] and ("demo", "manga-page-generation") not in server._prompt_jobs
