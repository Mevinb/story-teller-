from copy import deepcopy
import json
import os
from pathlib import Path
import threading
import time

from PIL import Image
import pytest

from pipeline import story_page_images as images
from pipeline.image_mcp import MCPError


class FakeMCP:
    def __init__(self, *, failures=None, gate=None, output=None):
        self.calls = []
        self.failures = failures or {}
        self.gate = gate
        self.output = output
        self.entered = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def call_tool(self, name, args, on_progress=None, timeout=900):
        index = len(self.calls) + 1
        self.calls.append((name, deepcopy(args), timeout))
        self.entered.set()
        if on_progress:
            on_progress({"message": "PRIVATE PROVIDER PAYLOAD", "progress": 1, "total": 2})
        if self.gate:
            assert self.gate.wait(5)
        if index in self.failures:
            raise self.failures[index]
        if self.output:
            return self.output(args, index)
        path = Path(args["output_dir"]) / "provider" / f"image_{index}.png"
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (4, 4), (index * 30, 80, 120)).save(path)
        return {"images": [{"path": str(path), "id": f"fake-{index}"}], "errors": []}


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "chapter.txt").write_text("Original private chapter")
    ref = root / "maya.png"
    Image.new("RGB", (4, 4), "red").save(ref)
    source = {"stale": False, "settings": {"aspect": "2:3"}, "pages": [
        {"number": 1, "prompt": "Maya studies a map at the archive."},
        {"number": 2, "prompt": "Rain strikes the archive window."},
    ]}
    references = {1: [{"name": "Maya", "image": 1, "path": str(ref)}], 2: []}
    monkeypatch.setattr(images.story_pages, "payload", lambda path: deepcopy(source))
    monkeypatch.setattr(images, "prepare_page", lambda path, page: {"prompt": page["prompt"], "references": references[page["number"]], "missing": [], "warnings": []})
    monkeypatch.setattr(images, "connection_status", lambda: {"configured": True, "label": "Image MCP", "message": "Configured"})
    return root, source, references, ref


def wait_for(root):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        with images._LOCK:
            if str(root.resolve()) not in images._RUNNING:
                return images.status(str(root))
        time.sleep(0.01)
    raise AssertionError("Image worker did not finish")


def test_page_images_use_edit_with_frozen_identity_refs_and_generate_for_environment(project):
    root, source, _, ref = project
    client = FakeMCP()
    images.start(str(root), client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "ready" and state["pages_done"] == 2 and state["pages_failed"] == 0
    assert [call[0] for call in client.calls] == ["edit_image", "generate_image"]
    first = client.calls[0][1]
    assert first["prompt"].startswith("Create a NEW complete photographic story page")
    assert "identity references only" in first["prompt"]
    assert first["model"] == "gpt-image-2.6-flare" and first["quality"] == "high"
    assert first["aspect"] == "2:3" and first["output_format"] == "png" and first["background"] == "opaque"
    assert first["n"] == 1 and first["include_image_data"] is False
    assert first["images"] != [str(ref)] and Path(first["images"][0]).read_bytes() == ref.read_bytes()
    assert "images" not in client.calls[1][1]
    for record in state["renders"]:
        assert record["status"] == "ready" and record["url"].endswith(f"/images/{record['number']}")
        assert images.image_path(str(root), record["number"])
    snapshots = sorted((root / "story_pages" / "images" / "inputs").glob("page_*.json"))
    assert len(snapshots) == 2
    assert "Maya studies a map" in json.loads(snapshots[0].read_text())["prompt"]
    assert (root / "chapter.txt").read_text() == "Original private chapter"
    assert "PRIVATE PROVIDER PAYLOAD" not in json.dumps(state)


def test_fresh_cache_is_free_and_force_keeps_versioned_prior_images(project):
    root, _, _, _ = project
    first = FakeMCP()
    images.start(str(root), client_factory=lambda: first)
    before = wait_for(root)
    original = Path(images.image_path(str(root), 1))
    original_bytes = original.read_bytes()

    def no_client():
        pytest.fail("A fresh cached page must not create an MCP session")

    images.start(str(root), client_factory=no_client)
    assert wait_for(root)["pages_done"] == 2
    forced = FakeMCP()
    images.start(str(root), pages=[1], force=True, client_factory=lambda: forced)
    after = wait_for(root)
    assert len(forced.calls) == 1 and after["pages_done"] == 1
    assert Path(images.image_path(str(root), 1)) != original
    assert original.read_bytes() == original_bytes
    assert before["renders"][0]["fingerprint"] == after["renders"][0]["fingerprint"]


def test_nonfatal_page_failure_continues_and_preserves_the_good_replacement(project):
    root, _, _, _ = project
    images.start(str(root), client_factory=FakeMCP)
    wait_for(root)
    original = images.image_path(str(root), 1)
    client = FakeMCP(failures={1: MCPError("This page was declined by the image service.")})
    images.start(str(root), force=True, client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "failed" and state["pages_done"] == state["pages_failed"] == 1
    assert len(client.calls) == 2
    assert state["renders"][0]["status"] == "failed" and "declined" in state["renders"][0]["error"]
    assert images.image_path(str(root), 1) == original
    assert state["renders"][0]["url"]
    assert state["renders"][1]["status"] == "ready"


def test_fatal_transport_error_submits_only_one_page_and_leaves_others_pending(project):
    root, _, _, _ = project
    client = FakeMCP(failures={1: MCPError("Check the image-service credentials.", fatal=True)})
    images.start(str(root), client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "failed" and state["pages_failed"] == 1 and state["pages_done"] == 0
    assert len(client.calls) == 1
    assert state["renders"][0]["status"] == "failed" and state["renders"][1]["status"] == "queued"
    assert "credentials" in state["error"] and "not submitted" in state["message"]


def test_source_reference_bytes_and_options_change_image_freshness(project):
    root, source, _, ref = project
    images.start(str(root), client_factory=FakeMCP)
    wait_for(root)
    source["pages"][1]["prompt"] = "A new view of the archive window."
    assert images.status(str(root))["renders"][1]["status"] == "stale"
    stamp = ref.stat()
    Image.new("RGB", (4, 4), "blue").save(ref)
    os.utime(ref, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert images.status(str(root))["renders"][0]["status"] == "stale"
    client = FakeMCP()
    images.start(str(root), options={"quality": "low"}, client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "ready" and len(client.calls) == 2
    assert all(call[1]["quality"] == "low" for call in client.calls)
    source["settings"]["aspect"] = "1:1"
    assert all(record["status"] == "stale" for record in images.status(str(root))["renders"])


def test_stop_saves_current_page_then_start_resumes_from_cache(project):
    root, _, _, _ = project
    gate = threading.Event()
    client = FakeMCP(gate=gate)
    images.start(str(root), client_factory=lambda: client)
    assert client.entered.wait(5)
    with pytest.raises(ValueError, match="already running"):
        images.start(str(root), client_factory=FakeMCP)
    assert images.stop(str(root))["status"] == "stopping"
    gate.set()
    stopped = wait_for(root)
    assert stopped["status"] == "stopped" and stopped["pages_done"] == 1 and len(client.calls) == 1
    resumed = FakeMCP()
    images.start(str(root), client_factory=lambda: resumed)
    assert wait_for(root)["status"] == "ready" and len(resumed.calls) == 1


def test_interrupted_running_state_is_stopped_and_keeps_finished_images(project):
    root, _, _, _ = project
    images.start(str(root), client_factory=FakeMCP)
    wait_for(root)
    file = root / "story_pages" / "images" / "run.json"
    state = json.loads(file.read_text())
    state["status"] = "running"
    state["renders"]["2"]["status"] = "rendering"
    file.write_text(json.dumps(state))
    interrupted = images.status(str(root))
    assert interrupted["status"] == "stopped"
    assert interrupted["renders"][0]["status"] == "ready"
    assert interrupted["renders"][1]["status"] == "failed"
    assert images.image_path(str(root), 1)


@pytest.mark.parametrize("kwargs", [
    {"pages": []}, {"pages": [True]}, {"pages": [0]}, {"pages": [-1]}, {"pages": [99]}, {"pages": "1"},
    {"pages": [1, 1]}, {"force": "yes"}, {"options": []}, {"options": {"quality": "auto"}},
    {"options": {"model": "bad; command"}}, {"options": {"output_dir": "/tmp"}},
])
def test_invalid_render_arguments_are_rejected_before_dispatch(project, kwargs):
    root, _, _, _ = project
    with pytest.raises(ValueError):
        images.start(str(root), client_factory=FakeMCP, **kwargs)
    assert str(root.resolve()) not in images._RUNNING


def test_stale_empty_or_unsupported_aspect_prompts_are_not_dispatched(project):
    root, source, _, _ = project
    source["stale"] = True
    with pytest.raises(ValueError, match="Update"):
        images.start(str(root), client_factory=FakeMCP)
    source["stale"] = False
    source["settings"]["aspect"] = "1:5"
    with pytest.raises(ValueError, match="aspect"):
        images.start(str(root), client_factory=FakeMCP)
    source["pages"] = []
    with pytest.raises(ValueError, match="Generate page prompts"):
        images.start(str(root), client_factory=FakeMCP)


@pytest.mark.parametrize("symlink", [False, True])
def test_output_outside_requested_directory_or_symlink_is_never_imported(project, tmp_path, symlink):
    root, _, _, _ = project
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 4), "green").save(outside)
    original = outside.read_bytes()

    def invalid_output(args, index):
        path = outside
        if symlink:
            path = Path(args["output_dir"]) / "linked.png"
            path.symlink_to(outside)
        return {"images": [{"path": str(path)}], "errors": []}

    images.start(str(root), pages=[1], client_factory=lambda: FakeMCP(output=invalid_output))
    state = wait_for(root)
    assert state["status"] == "failed" and images.image_path(str(root), 1) is None
    assert outside.read_bytes() == original


def test_returned_non_png_is_rejected_and_provider_details_are_not_exposed(project):
    root, _, _, _ = project

    def bad_output(args, index):
        if index == 1:
            return {"images": [], "errors": [{"message": "PRIVATE SOURCE PROMPT AND PROVIDER BODY"}]}
        path = Path(args["output_dir"]) / "not_png.png"
        Image.new("RGB", (4, 4), "red").save(path, format="JPEG")
        return {"images": [{"path": str(path)}], "errors": []}

    images.start(str(root), client_factory=lambda: FakeMCP(output=bad_output))
    state = wait_for(root)
    assert state["status"] == "failed" and state["pages_failed"] == 2
    assert "PRIVATE SOURCE" not in json.dumps(state)
    assert all(images.image_path(str(root), number) is None for number in (1, 2))


def test_image_storage_symlinks_and_manifest_traversal_cannot_serve_other_files(project, tmp_path):
    root, _, _, _ = project
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "story_pages").mkdir()
    (root / "story_pages" / "images").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        images.start(str(root), client_factory=FakeMCP)
    assert not list(outside.iterdir())
    (root / "story_pages" / "images").unlink()
    images.start(str(root), pages=[1], client_factory=FakeMCP)
    wait_for(root)
    file = root / "story_pages" / "images" / "run.json"
    state = json.loads(file.read_text())
    state["renders"]["1"]["file"] = "../../outside.png"
    file.write_text(json.dumps(state))
    assert images.image_path(str(root), 1) is None


def test_default_client_can_be_replaced_by_the_host_without_external_calls(project, monkeypatch):
    root, _, _, _ = project
    client = FakeMCP()
    monkeypatch.setattr(images, "ImageMCPClient", lambda: client)
    images.start(str(root), pages=[1])
    assert wait_for(root)["status"] == "ready" and len(client.calls) == 1
