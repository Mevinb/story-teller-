from copy import deepcopy
import io
import json
from pathlib import Path
import threading
import time

from PIL import Image
import pytest

from pipeline import manga_library as library, manga_page_generation as generation
from pipeline.image_mcp import MCPError


def png(color="red", size=(40, 60)):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class FakeMCP:
    def __init__(self, *, gate=None, error=None, output=None):
        self.calls = []
        self.gate = gate
        self.error = error
        self.output = output
        self.entered = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def call_tool(self, tool, arguments, timeout=900):
        self.calls.append((tool, deepcopy(arguments), timeout))
        self.entered.set()
        if self.gate:
            assert self.gate.wait(8)
        if self.error:
            raise self.error
        if self.output:
            return self.output(arguments)
        path = Path(arguments["output_dir"]) / "result.png"
        path.write_bytes(png("green"))
        return {"images": [{"path": str(path)}], "errors": []}


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    monkeypatch.setattr(generation.story_page_images, "_connection", lambda: {"configured": True, "label": "Image Harness MCP", "message": "Configured"})
    return root


def wait_for(root):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        with generation._LOCK:
            if str(root) not in generation._RUNNING:
                return generation.status(root)
        time.sleep(.01)
    raise AssertionError("Inserted page generation did not finish")


def test_insertion_uses_frozen_previous_artwork_source_and_next_boundary(project):
    root = project
    library.upload(root, "123", png("blue"))
    library.upload(root, "124", png("yellow"))
    ref = root / "manga" / "refs" / "mira.png"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(png("purple"))
    save(root / "manga" / "cast.json", {"characters": {"Mira": {"reference": "refs/mira.png"}}})
    # The source page number is independent of its library label.
    save(root / "manga_pages" / ".library.json", {"sources": {
        "Page prompts:7": {"label": "123", "source": "Page prompts", "chapter": 3, "scene": 2},
        "Page prompts:8": {"label": "124", "source": "Page prompts"},
    }})
    save(root / "story_pages" / "page_prompts.json", {"settings": {"aspect": "2:3"}, "pages": [
        {"number": 7, "chapter": 3, "scene": 2, "prompt": "Mira opens the red archive door.\n\nCharacter references: Image 1 = Mira",
         "references": [{"name": "Mira"}], "context": {"location": "archive", "time": "evening"}},
        {"number": 8, "prompt": "The curator arrives carrying a lantern."},
    ]})
    chapter = root / "chapters" / "chapter_003.md"
    chapter.parent.mkdir()
    chapter.write_text("Original chapter must be preserved.")
    gate = threading.Event()
    client = FakeMCP(gate=gate)
    initial = generation.start(root, "123_a", after="123", prompt="Mira finds a folded letter.", client_factory=lambda: client)
    assert initial["id"] and initial["status"] == "running"
    assert client.entered.wait(5)
    tool, args, timeout = client.calls[0]
    assert tool == "edit_image" and timeout == 900
    assert "Mira opens the red archive door" in args["prompt"]
    assert "future boundary" in args["prompt"] and "curator arrives" in args["prompt"]
    assert "Mira finds a folded letter" in args["prompt"]
    assert "Image 1 = previous page 123 (continuity reference)" in args["prompt"]
    assert "Image 3 = Mira (identity reference)" in args["prompt"]
    assert "Character references: Image 1" not in args["prompt"]
    assert args["aspect"] == "2:3" and args["n"] == 1
    assert Path(args["images"][0]).read_bytes() == png("blue")
    assert Path(args["images"][2]).read_bytes() == png("purple")
    # Both artwork and cast references remain frozen if their originals change.
    ref.write_bytes(png("black"))
    (root / "manga_pages" / "123.png").write_bytes(png("white"))
    assert Path(args["images"][0]).read_bytes() == png("blue")
    assert Path(args["images"][2]).read_bytes() == png("purple")
    gate.set()
    state = wait_for(root)
    assert state["status"] == "ready"
    assert [p["label"] for p in library.payload(root, synchronize=False)["pages"]] == ["123", "123_a", "124"]
    assert library.image_path(root, "124").read_bytes() == png("yellow")
    index = json.loads((root / "manga_pages" / ".library.json").read_text())
    saved = index["sources"]["Image Harness:" + initial["id"]]
    assert saved["chapter"] == 3 and saved["scene"] == 2 and saved["after"] == "123"
    assert (root / "manga_pages" / saved["file"]).read_bytes() == png("green")
    assert chapter.read_text() == "Original chapter must be preserved."


def test_renamed_anchor_resolves_original_prompt_and_inserted_context_is_reused(project):
    root = project
    library.upload(root, "7", png())
    save(root / "manga_pages" / ".library.json", {"sources": {"Page prompts:7": {"label": "7", "source": "Page prompts"}}})
    save(root / "story_pages" / "page_prompts.json", {"pages": [{"number": 7, "chapter": 2, "scene": 1, "prompt": "The drawer is locked."}]})
    library.rename(root, "7", "99")
    first = FakeMCP()
    generation.start(root, "99_a", after="99", prompt="A brass key turns in the lock.", client_factory=lambda: first)
    assert wait_for(root)["status"] == "ready"
    assert "The drawer is locked" in first.calls[0][1]["prompt"]
    second = FakeMCP()
    generation.start(root, "99_b", after="99_a", client_factory=lambda: second)
    assert wait_for(root)["status"] == "ready"
    prompt = second.calls[0][1]["prompt"]
    assert "A brass key turns in the lock" in prompt
    assert "previous page 99_a" in prompt
    assert len(second.calls[0][1]["images"]) == 2


def test_saved_render_input_is_preferred_to_refreshed_prompt(project):
    root = project
    library.upload(root, "4", png())
    save(root / "manga_pages" / ".library.json", {"sources": {"Page prompts:4": {"label": "4"}}})
    save(root / "story_pages" / "page_prompts.json", {"pages": [{"number": 4, "prompt": "A newer changed outfit."}]})
    fingerprint = "a" * 64
    save(root / "story_pages" / "images" / "run.json", {"renders": {"4": {"fingerprint": fingerprint}}})
    save(root / "story_pages" / "images" / "inputs" / f"page_0004_{fingerprint}.json", {"prompt": "The original blue jacket."})
    client = FakeMCP()
    generation.start(root, "4_a", after="4", client_factory=lambda: client)
    assert wait_for(root)["status"] == "ready"
    assert "The original blue jacket" in client.calls[0][1]["prompt"]
    assert "A newer changed outfit" not in client.calls[0][1]["prompt"]


def test_empty_library_can_generate_without_images_and_get_never_dispatches(project, monkeypatch):
    root = project
    calls = []
    monkeypatch.setattr(generation, "ImageMCPClient", lambda: calls.append("opened"))
    assert generation.status(root)["status"] == "idle"
    assert not calls and not (root / "manga_pages").exists()
    client = FakeMCP()
    generation.start(root, "1", prompt="A new page of a rain-soaked archive.", options={"quality": "low"}, client_factory=lambda: client)
    assert wait_for(root)["status"] == "ready"
    tool, args, _ = client.calls[0]
    assert tool == "generate_image" and "images" not in args
    assert args["quality"] == "low"
    assert generation.status(root)["options"]["quality"] == "low"
    assert not calls


def test_busy_duplicate_invalid_and_reserved_labels_never_dispatch_again(project):
    root = project
    library.upload(root, "1", png())
    with pytest.raises(library.PageConflictError):
        generation.start(root, "1", after="1", client_factory=FakeMCP)
    for kwargs in ({"label": "../bad"}, {"label": "2", "after": "9"}, {"label": "1_a", "after": "2"},
                   {"label": "2", "prompt": []}, {"label": "2", "options": {"quality": "bad"}}):
        with pytest.raises((ValueError, FileNotFoundError)):
            generation.start(root, client_factory=FakeMCP, **kwargs)
    gate = threading.Event()
    client = FakeMCP(gate=gate)
    generation.start(root, "1_a", after="1", client_factory=lambda: client)
    assert client.entered.wait(5)
    with pytest.raises(library.PageConflictError):
        generation.start(root, "1_b", after="1", client_factory=FakeMCP)
    with pytest.raises(library.PageConflictError):
        library.upload(root, "1_a", png())
    gate.set()
    assert wait_for(root)["status"] == "ready" and len(client.calls) == 1


@pytest.mark.parametrize("error", [MCPError("The image service needs valid credentials."), RuntimeError("PRIVATE PROMPT BODY")])
def test_failures_preserve_existing_images_and_allow_retry(project, error):
    root = project
    library.upload(root, "5", png())
    client = FakeMCP(error=error)
    generation.start(root, "5_a", after="5", client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "failed"
    assert "PRIVATE" not in json.dumps(state)
    assert library.image_path(root, "5").read_bytes() == png()
    assert library.image_path(root, "5_a") is None
    retry = FakeMCP()
    generation.start(root, "5_a", after="5", client_factory=lambda: retry)
    assert wait_for(root)["status"] == "ready" and len(retry.calls) == 1


def test_restart_reports_interruption_without_provider_request(project):
    root = project
    save(root / "manga_pages" / ".generation" / "run.json", {"id": "old", "status": "running", "label": "2", "options": {"quality": "medium"}})
    assert generation.status(root)["status"] == "stopped"
    client = FakeMCP()
    generation.start(root, "2", client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "ready" and state["id"] != "old"
    assert state["options"]["quality"] == "medium"


def test_provider_output_cannot_escape_its_directory(project, tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(png())
    client = FakeMCP(output=lambda args: {"images": [{"path": str(outside)}], "errors": []})
    generation.start(project, "1", client_factory=lambda: client)
    state = wait_for(project)
    assert state["status"] == "failed" and library.image_path(project, "1") is None
    assert outside.read_bytes() == png()


def test_image_service_error_details_survive_until_successful_retry(project):
    root = project
    library.upload(root, "5", png())
    details = {"status": 400, "code": "unsupported_parameter", "param": "background", "request_id": "req_test123456"}
    error = MCPError("The image service rejected the background setting (HTTP 400).", diagnostic=details)
    client = FakeMCP(error=error)
    generation.start(root, "5_a", after="5", client_factory=lambda: client)
    failed = wait_for(root)
    assert failed["status"] == "failed" and failed["error_details"] == details
    assert "background" in failed["error"]
    generation.start(root, "5_a", after="5", client_factory=FakeMCP)
    ready = wait_for(root)
    assert ready["status"] == "ready" and ready["error_details"] == {} and ready["error"] == ""


def test_unsafe_generation_storage_and_symlinked_references_are_rejected(project, tmp_path):
    root = project
    library.upload(root, "1", png())
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "manga_pages" / ".generation").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        generation.start(root, "1_a", client_factory=FakeMCP)
    assert not list(outside.iterdir())


def test_repeated_insertions_keep_latest_direction_without_nested_requests(project):
    root = project
    library.upload(root, "10", png())
    after = "10"
    for index, suffix in enumerate(("a", "b", "c", "d"), 1):
        client = FakeMCP()
        label = "10_" + suffix
        generation.start(root, label, after=after, prompt=f"Unique new action {index}. " + "Story detail. " * 200,
                         client_factory=lambda: client)
        assert wait_for(root)["status"] == "ready"
        prompt = client.calls[0][1]["prompt"]
        if index > 1:
            assert f"Unique new action {index - 1}." in prompt
        assert prompt.count("Create a NEW complete graphic novel page") == 1
        assert len(prompt) < 13000
        after = label


def test_copied_page_uses_its_original_fingerprint_when_source_render_advances(project):
    root = project
    library.upload(root, "4", png())
    original, latest = "a" * 64, "b" * 64
    save(root / "manga_pages" / ".library.json", {"sources": {"Page prompts:4": {
        "label": "4", "signature": [f"/old/location/page_0004_{original}_cccccccccccc.png", 50, 1]}}})
    save(root / "story_pages" / "images" / "run.json", {"renders": {"4": {"fingerprint": latest}}})
    save(root / "story_pages" / "images" / "inputs" / f"page_0004_{original}.json", {"prompt": "Original outfit shown in preserved library page."})
    save(root / "story_pages" / "images" / "inputs" / f"page_0004_{latest}.json", {"prompt": "A different later outfit."})
    client = FakeMCP()
    generation.start(root, "4_a", after="4", client_factory=lambda: client)
    assert wait_for(root)["status"] == "ready"
    prompt = client.calls[0][1]["prompt"]
    assert "Original outfit shown" in prompt and "different later outfit" not in prompt


def middle_library(root):
    for label, color in (("2", "red"), ("2_a", "green"), ("3", "blue"), ("100", "black")):
        library.upload(root, label, png(color))
    save(root / "manga_pages" / ".library.json", {"sources": {
        "Page prompts:2": {"source": "Page prompts", "label": "2", "chapter": 2, "scene": 1,
                           "prompt": "ANCHOR_MIDDLE_ROOM"},
        "Image Harness:earlier": {"source": "Image Harness", "label": "2_a", "chapter": 9, "scene": 3,
                                  "direction": "FOLLOWING_INSERTED_ROOM"},
        "Page prompts:3": {"source": "Page prompts", "label": "3", "chapter": 3, "scene": 2,
                           "prompt": "LATER_THIRD_ROOM"},
        "Page prompts:100": {"source": "Page prompts", "label": "100", "chapter": 100, "scene": 8,
                             "prompt": "UNRELATED_STORY_END"},
    }})


def test_middle_anchor_controls_context_and_saved_position_for_end_looking_label(project):
    root = project
    middle_library(root)
    client = FakeMCP()
    initial = generation.start(root, "101", after="2", before="2_a", prompt="Pause at the middle door.", client_factory=lambda: client)
    state = wait_for(root)
    assert state["status"] == "ready" and state["after"] == "2" and state["before"] == "2_a"
    arguments = client.calls[0][1]
    prompt = arguments["prompt"]
    assert prompt.startswith("INSERTION POINT: after page 2, before page 2_a.")
    assert "ANCHOR_MIDDLE_ROOM" in prompt and "FOLLOWING_INSERTED_ROOM" in prompt
    assert "LATER_THIRD_ROOM" not in prompt and "UNRELATED_STORY_END" not in prompt
    assert [Path(path).read_bytes() for path in arguments["images"]] == [png("red"), png("green")]
    snapshot_path = root / "manga_pages" / ".generation" / "inputs" / (initial["id"] + ".json")
    snapshot = json.loads(snapshot_path.read_text())
    assert snapshot["position"] == {"after": "2", "before": "2_a", "previous_labels": ["2"]}
    assert [(ref["name"], ref["kind"]) for ref in snapshot["references"]] == [
        ("previous page 2", "continuity"), ("next page 2_a", "future boundary")]
    index = json.loads((root / "manga_pages" / ".library.json").read_text())
    saved = index["sources"]["Image Harness:" + initial["id"]]
    assert (saved["chapter"], saved["scene"], saved["after"], saved["before"]) == (2, 1, "2", "2_a")
    assert [page["label"] for page in library.payload(root, synchronize=False)["pages"]] == ["2", "101", "2_a", "3", "100"]


def test_second_middle_insertion_uses_selected_anchor_not_last_generated_page(project):
    root = project
    middle_library(root)
    first = FakeMCP()
    generation.start(root, "101", after="2", before="2_a", prompt="FIRST_INSERT_DIRECTION", client_factory=lambda: first)
    assert wait_for(root)["status"] == "ready"
    second = FakeMCP()
    second_state = generation.start(root, "102", after="2", before="101", prompt="SECOND_INSERT_DIRECTION", client_factory=lambda: second)
    assert wait_for(root)["status"] == "ready"
    snapshot = json.loads((root / "manga_pages" / ".generation" / "inputs" / (second_state["id"] + ".json")).read_text())
    assert snapshot["position"] == {"after": "2", "before": "101", "previous_labels": ["2"]}
    assert snapshot["metadata"]["chapter"] == 2 and snapshot["metadata"]["scene"] == 1
    assert "UNRELATED_STORY_END" not in snapshot["prompt"]
    assert [(ref["name"], ref["kind"]) for ref in snapshot["references"]] == [
        ("previous page 2", "continuity"), ("next page 101", "future boundary")]
    assert [page["label"] for page in library.payload(root, synchronize=False)["pages"]] == ["2", "102", "101", "2_a", "3", "100"]


def test_nonempty_library_requires_explicit_anchor_and_never_falls_back_to_end(project):
    root = project
    middle_library(root)
    with pytest.raises(ValueError, match="Choose the page"):
        generation.start(root, "101", prompt="A middle beat", client_factory=FakeMCP)
    assert str(root.resolve()) not in generation._RUNNING
    assert not (root / "manga_pages" / ".generation").exists()


@pytest.mark.parametrize("before", [None, "3", "100"])
def test_stale_middle_gap_is_rejected_before_dispatch(project, before):
    root = project
    middle_library(root)
    with pytest.raises(library.PageConflictError, match="insertion point changed"):
        generation.start(root, "101", after="2", before=before, client_factory=FakeMCP)
    assert str(root.resolve()) not in generation._RUNNING
    assert library.image_path(root, "101") is None
    assert not (root / "manga_pages" / ".generation").exists()


def test_explicit_end_guard_differs_from_omitted_before_and_keeps_last_anchor(project):
    root = project
    middle_library(root)
    client = FakeMCP()
    initial = generation.start(root, "1", after="100", before=None, client_factory=lambda: client)
    assert wait_for(root)["status"] == "ready"
    snapshot = json.loads((root / "manga_pages" / ".generation" / "inputs" / (initial["id"] + ".json")).read_text())
    assert snapshot["position"] == {"after": "100", "before": None, "previous_labels": ["3", "100"]}
    assert "UNRELATED_STORY_END" in snapshot["prompt"]
    assert [page["label"] for page in library.payload(root, synchronize=False)["pages"]] == ["2", "2_a", "3", "100", "1"]
