from copy import deepcopy
import json
from pathlib import Path
import threading

import pytest

from pipeline import story_page_images as images
from pipeline.image_mcp import MCPError
from test_story_page_images import FakeMCP, wait_for


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "state.json").write_text(json.dumps({"characters": {"Maya": {
        "gender": "female", "pronouns": "she/her", "description": "A 25-year-old archivist."}}}))
    source = {"stale": False, "settings": {"aspect": "2:3"}, "pages": [
        {"number": number, "chapter": 1, "scene": number, "prompt": f"Page {number}: Maya studies a map in the archive.",
         "references": [{"name": "Maya"}]} for number in (1, 2)]}
    monkeypatch.setattr(images.story_pages, "payload", lambda _: deepcopy(source))
    monkeypatch.setattr(images, "connection_status", lambda: {"configured": True, "label": "Test MCP", "message": "Configured"})
    return root, source


def test_missing_character_is_created_once_and_attached_to_every_page_after_restart(project):
    root, source = project
    before = (root / "state.json").read_bytes()
    client = FakeMCP()
    images.start(str(root), client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "ready" and state["pages_done"] == 2
    assert [call[0] for call in client.calls] == ["generate_image", "edit_image", "edit_image"]
    assert client.calls[1][1]["images"] == client.calls[2][1]["images"]
    profile = next(profile for profile in state["characters"] if profile["name"] == "Maya")
    assert profile["origin"] == "generated" and profile["status"] == "ready" and profile["description"]
    assert profile["url"].endswith("/image")
    assert all(render["generated_references"] for render in state["renders"])
    assert (root / "story_pages" / "charecters" / "characters.json").is_file()
    assert (root / "state.json").read_bytes() == before

    source["pages"].append(dict(source["pages"][1], number=3, prompt="Page 3: Maya waits at the archive door."))
    restarted = FakeMCP()
    images.start(str(root), pages=[3], client_factory=lambda: restarted)
    after = wait_for(root)
    assert after["status"] == "ready" and [call[0] for call in restarted.calls] == ["edit_image"]
    assert restarted.calls[0][1]["images"] == client.calls[1][1]["images"]


def test_reference_failure_blocks_page_and_is_not_retried_for_each_page_in_batch(project):
    root, _ = project
    client = FakeMCP(failures={1: MCPError("The character portrait request failed.")})
    images.start(str(root), client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "failed" and state["pages_done"] == 0 and state["pages_failed"] == 2
    assert len(client.calls) == 1 and client.calls[0][0] == "generate_image"
    profile = next(profile for profile in state["characters"] if profile["name"] == "Maya")
    assert profile["status"] == "failed" and profile["description"]
    assert not any(Path(root / "story_pages" / "images" / "renders").glob("*.png"))


def test_stop_during_reference_generation_saves_reference_without_dispatching_page(project):
    root, _ = project
    release = threading.Event()
    client = FakeMCP(gate=release)
    images.start(str(root), pages=[1], client_factory=lambda: client)
    try:
        assert client.entered.wait(5)
        images.stop(str(root))
    finally:
        release.set()
    state = wait_for(root)
    assert state["status"] == "stopped" and state["pages_done"] == 0 and state["pages_failed"] == 0
    assert len(client.calls) == 1
    profile = next(profile for profile in state["characters"] if profile["name"] == "Maya")
    assert profile["origin"] == "generated" and profile["status"] == "ready"
    next_client = FakeMCP()
    images.start(str(root), pages=[1], client_factory=lambda: next_client)
    assert wait_for(root)["status"] == "ready"
    assert [call[0] for call in next_client.calls] == ["edit_image"]
