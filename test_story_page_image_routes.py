import time
import threading
from pathlib import Path

from PIL import Image
import pytest

from pipeline import image_mcp, story_page_images, story_pages
from test_story_pages import Model, project, wait_for


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as server
    directory = tmp_path / "demo"
    directory.mkdir()
    project(directory)
    story_pages.start(str(directory), Model)
    assert wait_for(str(directory))["status"] == "ready"
    folder = directory / "story_pages" / "charecters"
    folder.mkdir()
    Image.new("RGB", (64, 96), "grey").save(folder / "maya.png")
    monkeypatch.setattr(server.config, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(story_page_images, "connection_status", lambda: {"configured": True, "label": "Test MCP", "message": "Configured"})
    monkeypatch.setattr(image_mcp.ImageMCPClient, "__enter__", lambda self: self)
    calls = []
    entered, release = threading.Event(), threading.Event()
    release.set()

    def call_tool(self, name, args, **kwargs):
        calls.append((name, args))
        entered.set()
        assert release.wait(5)
        path = Path(args["output_dir"]) / "result.png"
        Image.new("RGB", (64, 96), "blue").save(path)
        return {"images": [{"path": str(path)}]}

    monkeypatch.setattr(image_mcp.ImageMCPClient, "call_tool", call_tool)
    with server.app.test_client() as browser:
        yield browser, directory, calls, entered, release, server
    release.set()
    deadline = time.monotonic() + 5
    while str(directory) in story_page_images._RUNNING and time.monotonic() < deadline:
        time.sleep(.01)


def settled(directory):
    deadline = time.monotonic() + 5
    while str(directory) in story_page_images._RUNNING and time.monotonic() < deadline:
        time.sleep(.01)
    assert str(directory) not in story_page_images._RUNNING
    return story_page_images.status(str(directory))


def test_image_route_end_to_end_reference_request_saved_preview_and_cache(client):
    browser, directory, calls, _, _, server = client
    base = "/api/project/demo/page-prompts/images"
    assert browser.get(base).json["status"] == "idle"
    assert browser.get(base + "/1").status_code == 404
    response = browser.post(base, json={"action": "start", "pages": [1], "settings": {"model": "gpt-image-2.6-flare", "quality": "high"}})
    assert response.status_code == 202
    data = settled(directory)
    assert data["status"] == "ready" and len(calls) == 1
    assert (directory / "manga_pages" / "1.png").is_file()
    assert calls[0][0] == "edit_image" and len(calls[0][1]["images"]) == 1
    assert ("demo", "page-images") not in server._prompt_jobs
    image = browser.get(base + "/1")
    assert image.status_code == 200 and image.mimetype == "image/png" and image.data.startswith(b"\x89PNG")
    assert "page_0001.png" in browser.get(base + "/1?download=1").headers["Content-Disposition"]
    assert browser.post(base, json={"pages": [1]}).status_code == 202
    assert settled(directory)["status"] == "ready" and len(calls) == 1
    assert browser.post(base, json={"pages": [1], "force": True}).status_code == 202
    assert settled(directory)["status"] == "ready" and len(calls) == 2


def test_image_route_conflict_stop_and_project_lock_release(client):
    browser, directory, calls, entered, release, server = client
    base = "/api/project/demo/page-prompts/images"
    release.clear()
    try:
        assert browser.post(base, json={"pages": [1, 2]}).status_code == 202
        assert entered.wait(5)
        assert browser.post(base, json={"pages": [1]}).status_code == 409
        assert browser.post("/api/project/demo/page-prompts", json={"action": "start"}).status_code == 409
        assert browser.delete("/api/project/demo/page-prompts").status_code == 409
        assert browser.post(base, json={"action": "stop"}).json["status"] == "stopping"
    finally:
        release.set()
    data = settled(directory)
    assert data["status"] == "stopped" and len(calls) == 1
    assert browser.get(base + "/1").status_code == 200
    assert ("demo", "page-images") not in server._prompt_jobs


@pytest.mark.parametrize("body", [[], {"action": "oops"}, {"settings": []}, {"force": "true"}, {"pages": [True]}, {"pages": [999]}])
def test_invalid_image_actions_do_not_dispatch_or_leave_project_busy(client, body):
    browser, _, calls, _, _, server = client
    assert browser.post("/api/project/demo/page-prompts/images", json=body).status_code == 400
    assert not calls and ("demo", "page-images") not in server._prompt_jobs


def test_unknown_projects_and_unavailable_images_return_404(client):
    browser, _, calls, _, _, _ = client
    assert browser.get("/api/project/missing/page-prompts/images").status_code == 404
    assert browser.post("/api/project/missing/page-prompts/images", json={}).status_code == 404
    assert browser.get("/api/project/demo/page-prompts/images/999").status_code == 404
    assert not calls


def test_character_library_reads_provided_references_without_generating_or_saving(client):
    browser, directory, calls, _, _, _ = client
    base = "/api/project/demo/page-prompts"
    registry = directory / "story_pages" / "charecters" / "characters.json"
    assert not registry.exists()
    data = browser.get(base + "/images").json
    maya = next(character for character in data["characters"] if character["name"] == "Maya")
    assert maya["origin"] == "provided" and maya["status"] == "ready" and maya["description"]
    assert browser.get(maya["url"]).status_code == 200
    listed = browser.get(base + "/characters")
    assert listed.status_code == 200 and listed.json["characters"]
    assert browser.get(base + "/characters/not-a-profile/image").status_code == 404
    assert browser.get("/api/project/missing/page-prompts/characters").status_code == 404
    assert not registry.exists() and not calls
