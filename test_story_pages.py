import copy
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import manga, story_pages
from pipeline.errors import PipelineCancelledError
from models.llm import LocalModelNotReadyError


def adapted(description="Rain glows on the station windows.", approach="direct"):
    return {
        "visual_plan": {"purpose": "Maya waits for the train.", "treatment": "Establish the station and her waiting action."},
        "wardrobe": {"Maya": "grey raincoat"},
        "pages": [{"page_turn_hook": "A train approaches.", "panels": [
            {"size": "large", "shot": "wide", "angle": "eye_level", "description": description, "beat": "ordinary", "focus": "interaction",
             "setting": "station", "lighting": "overcast afternoon", "characters": [
                 {"name": "Maya", "expression": "thoughtful", "pose": "standing", "action": "waiting"}],
             "dialogue": [{"speaker": "Maya", "type": "speech", "text": "We should go."}]}]}],
        "adaptation": {"approach": approach, "note": "A quiet view establishes the passing time."},
        "continuity": "Maya waits at the station in her grey raincoat.",
        "scene_context": {"transition": "new_scene", "location": "station", "time": "overcast afternoon",
                          "reason": "Establishing the scene at the station."},
    }


class Model:
    def __init__(self, *responses, gate=None, entered=None):
        self.responses = list(responses) or [adapted()]
        self.calls = []
        self.gate, self.entered = gate, entered

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.entered:
            self.entered.set()
        if self.gate:
            assert self.gate.wait(5)
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(as_json=lambda: copy.deepcopy(response))


def project(tmp_path):
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "chapter_002.md").write_text("# Chapter 2\n\nThey return to the station.")
    (tmp_path / "chapters" / "chapter_001.md").write_text(
        "# Chapter 1\n\nThey meet at the station.\n\n* * *\n\nThey spend an intimate night together.")
    (tmp_path / "state.json").write_text(json.dumps({"metadata": {"genre": "erotica"}, "characters": {"Maya": {}}}))
    manga.update_cast_entry(str(tmp_path), "Maya", {"identity": {"age_range": "25", "hair": "short black hair"}})
    return str(tmp_path)


def wait_for(directory):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        with story_pages._LOCK:
            if directory not in story_pages._RUNNING:
                return story_pages.payload(directory)
        time.sleep(0.01)
    raise AssertionError("Page prompt worker did not finish")


def test_whole_story_is_separate_photographic_and_continuous(tmp_path):
    directory = project(tmp_path)
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    model = Model(adapted(), adapted("The opaque curtains glow above a quiet street.", "exterior"), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and not data["stale"]
    assert data["scenes_done"] == data["scenes_total"] == 3
    assert [(p["number"], p["chapter"], p["scene"]) for p in data["pages"]] == [(1, 1, 1), (2, 1, 2), (3, 2, 1)]
    assert data["settings"]["color"] == "color"
    assert "live-action cinematic photograph" in data["pages"][0]["prompt"]
    assert "including nudity or sexual content" not in story_pages.export_text(data)
    assert "PREVIOUS ADAPTATION" in model.calls[1]["prompt"] and "grey raincoat" in model.calls[2]["prompt"]
    assert "unknown or anyone is under 18" in model.calls[0]["system"]
    assert "coercion or abuse" in model.calls[0]["system"].lower()
    assert "silhouette" in model.calls[0]["system"].lower() and "do not reenact it behind" in model.calls[0]["system"]
    assert "consenting adults" not in model.calls[0]["system"]
    for path, content in before.items():
        assert Path(path).read_bytes() == content
    assert not (tmp_path / "manga" / "chapters").exists()
    story_pages.start(directory, lambda: pytest.fail("Cached scenes should not initialize a model"))
    assert wait_for(directory)["status"] == "ready"


def test_intimate_scene_can_stay_inside_its_setting_with_safe_interaction(tmp_path):
    directory = project(tmp_path)
    scene = adapted("Inside the inn room, Maya and Arun stand together, holding hands and exchanging a quiet look.", "interior")
    scene["wardrobe"] = {"Maya": "cardigan and trousers", "Arun": "shirt and trousers"}
    panel = scene["pages"][0]["panels"][0]
    panel.update(setting="inn room", lighting="warm lamplight", shot="medium")
    panel["characters"] = [
        {"name": "Maya", "expression": "tender", "pose": "standing", "action": "holding Arun's hand"},
        {"name": "Arun", "expression": "reassured", "pose": "standing", "action": "meeting Maya's gaze"},
    ]
    scene["adaptation"]["note"] = "Their expressions and joined hands carry the relationship beat inside the room."
    scene["continuity"] = "Maya and Arun stand together in the inn room in their ordinary day clothes."
    manga.update_cast_entry(directory, "Arun", {"identity": {"age_range": "30"}})
    model = Model(scene)
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready"
    page = data["pages"][0]
    assert page["adaptation"]["approach"] == "interior"
    assert "Inside the inn room" in page["prompt"] and "holding hands" in page["prompt"]
    assert "wearing cardigan and trousers" in page["prompt"] and "wearing shirt and trousers" in page["prompt"]
    assert "do not reenact it behind" in model.calls[0]["system"]
    archive = zipfile.ZipFile(io.BytesIO(story_pages.export_zip(directory, data)))
    assert "Inside the inn room" in archive.read("page_prompts.txt").decode()


def test_new_adaptation_rules_make_existing_prompts_stale(tmp_path, monkeypatch):
    directory = project(tmp_path)
    story_pages.start(directory, Model)
    assert wait_for(directory)["status"] == "ready"
    monkeypatch.setattr(story_pages, "VERSION", story_pages.VERSION + 1)
    assert story_pages.payload(directory)["stale"]
    model = Model(adapted(approach="interior"))
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and not data["stale"] and len(model.calls) == 3


def test_bed_scene_uses_opaque_blanket_coverage_without_inventing_clothes(tmp_path):
    directory = project(tmp_path)
    manga.update_cast_entry(directory, "Arun", {"identity": {"age_range": "30"}})
    scene = adapted("Maya and Arun rest side by side in the inn bed beneath an opaque blanket covering both "
                    "from the upper chest to their feet. Only their faces, hands and shoulders are visible.", "interior")
    scene["wardrobe"] = {}
    panel = scene["pages"][0]["panels"][0]
    panel.update(setting="inn bedroom", shot="medium", lighting="soft morning light")
    panel["characters"] = [
        {"name": "Maya", "pose": "resting", "expression": "peaceful", "action": "looking at Arun"},
        {"name": "Arun", "pose": "resting", "expression": "relaxed", "action": "looking at Maya"},
    ]
    scene["adaptation"]["note"] = "The blanket provides modest coverage while their expressions carry the moment."
    scene["continuity"] = "Both adults rest beneath opaque bedding in the inn bedroom."
    model = Model(scene)
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready"
    prompt = data["pages"][0]["prompt"]
    assert "opaque blanket covering both" in prompt and "faces, hands and shoulders" in prompt
    assert "wearing " not in prompt and "fully clothed" not in prompt
    assert data["pages"][0]["context"]["panels"][0]["characters"][0]["coverage"]
    archive = zipfile.ZipFile(io.BytesIO(story_pages.export_zip(directory, data)))
    assert "opaque blanket covering both" in archive.read("page_prompts.txt").decode()


@pytest.mark.parametrize("field", ["description", "dialogue", "wardrobe", "continuity", "adaptation", "extras", "hook"])
def test_explicit_output_in_every_field_is_rewritten_before_saving(tmp_path, field):
    directory = project(tmp_path)
    bad = adapted()
    if field == "description":
        bad["pages"][0]["panels"][0]["description"] = "They have sex."
    elif field == "dialogue":
        bad["pages"][0]["panels"][0]["dialogue"][0]["text"] = "Explicit sexual detail."
    elif field == "extras":
        bad["pages"][0]["panels"][0]["extras"] = "naked figures"
    elif field == "hook":
        bad["pages"][0]["page_turn_hook"] = "sexual detail"
    elif field == "wardrobe":
        bad["wardrobe"]["Maya"] = "nude"
    elif field == "continuity":
        bad["continuity"] = "sexual detail"
    else:
        bad["adaptation"]["note"] = "sexual detail"
    model = Model(bad, adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and len(model.calls) == 4
    assert "different source-supported visible beat or camera focus" in model.calls[1]["prompt"]
    assert "sexual detail" not in json.dumps(data)
    for file in (tmp_path / "story_pages" / "scenes").glob("*.json"):
        assert not story_pages._UNSUITABLE.search(file.read_text())


def test_unrecoverable_cycle_retries_automatically_and_stop_preserves_completed_work(tmp_path):
    directory = project(tmp_path)
    bad = adapted("They have sex.")
    model = Model(adapted(), bad)
    story_pages.start(directory, lambda: model)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        data = story_pages.payload(directory)
        if data.get("phase") == "retrying_scene":
            break
        time.sleep(0.01)
    assert data["status"] == "running" and data["phase"] == "retrying_scene"
    assert data["scenes_done"] == 1 and len(data["pages"]) == 1 and data["retry_at"] > time.time()
    assert "They have sex" not in json.dumps(data)
    story_pages.stop(directory)
    data = wait_for(directory)
    assert data["status"] == "stopped"
    saved = json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text())
    assert saved == data and saved["status"] == "stopped"
    assert len(list((tmp_path / "story_pages" / "pages").glob("page_*.txt"))) == 1
    resumed = Model(adapted())
    story_pages.start(directory, lambda: resumed)
    assert wait_for(directory)["status"] == "ready" and len(resumed.calls) == 2
    assert json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text())["status"] == "ready"


def test_stop_finishes_scene_and_restart_resumes(tmp_path):
    directory = project(tmp_path)
    gate, entered = threading.Event(), threading.Event()
    model = Model(gate=gate, entered=entered)
    story_pages.start(directory, lambda: model)
    assert entered.wait(5)
    assert story_pages.stop(directory)["status"] == "stopping"
    with pytest.raises(ValueError, match="already running"):
        story_pages.start(directory, lambda: model)
    gate.set()
    data = wait_for(directory)
    assert data["status"] == "stopped" and data["scenes_done"] == 1
    assert json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text()) == data
    resumed = Model()
    story_pages.start(directory, lambda: resumed)
    assert wait_for(directory)["status"] == "ready" and len(resumed.calls) == 2
    saved = story_pages.status(directory)
    manga._write_json(story_pages._path(directory, "run.json"), dict(saved, status="running"))
    assert story_pages.status(directory)["status"] == "stopped"


def test_source_changes_invalidate_downstream_continuity_and_stale_prompts(tmp_path):
    directory = project(tmp_path)
    story_pages.start(directory, Model)
    assert wait_for(directory)["status"] == "ready"
    (tmp_path / "chapters" / "chapter_002.md").write_text("# Chapter 2\n\nThe station closes.")
    assert story_pages.payload(directory)["stale"]
    model = Model()
    story_pages.start(directory, lambda: model)
    assert wait_for(directory)["status"] == "ready" and len(model.calls) == 1
    manga.update_cast_entry(directory, "Maya", {"identity": {"age_range": "16"}})
    assert story_pages.payload(directory)["stale"]
    younger = Model()
    story_pages.start(directory, lambda: younger)
    assert wait_for(directory)["status"] == "ready" and len(younger.calls) == 3
    assert '"Maya": "16"' in younger.calls[0]["prompt"]


def test_exports_include_references_and_omit_raw_prose_and_cast_notes(tmp_path):
    directory = project(tmp_path)
    manga.update_cast_entry(directory, "Maya", {"notes": "Explicit sexual details in cast notes.",
                                              "identity": {"age_range": "25", "build": "naked", "hair": "short black bob"}})
    cast = manga._stored_cast(directory)
    cast["Maya"]["reference"] = "refs/maya-test.png"
    manga._save_cast(directory, cast)
    (tmp_path / "manga" / "refs").mkdir()
    (tmp_path / "manga" / "refs" / "maya-test.png").write_bytes(b"test-reference")
    story_pages.start(directory, Model)
    data = wait_for(directory)
    prompt = data["pages"][0]["prompt"]
    assert "Image 1 = Maya" in prompt and "short black bob" in prompt and "naked" not in prompt
    archive = zipfile.ZipFile(io.BytesIO(story_pages.export_zip(directory, data)))
    assert set(archive.namelist()) == {"page_prompts.txt", "page_prompts.json", "refs/maya-test.png"}
    text = archive.read("page_prompts.txt").decode()
    assert "Image 1 = Maya: refs/maya-test.png" in text
    assert "sexual details" not in text and "intimate night" not in text
    (tmp_path / "manga" / "refs" / "maya-test.png").unlink()
    data = story_pages.payload(directory)
    assert not data["pages"][0]["references"][0]["available"]
    assert "Image 1 = Maya" not in data["pages"][0]["prompt"] and data["warnings"]
    assert json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text()) == data
    assert "Image 1 = Maya" not in (tmp_path / "story_pages" / "pages" / "page_0001.txt").read_text()


def test_api_start_status_export_and_busy_handling(tmp_path, monkeypatch):
    import app as server
    import config
    directory = tmp_path / "demo"
    directory.mkdir()
    project(directory)
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    model = Model()
    monkeypatch.setattr(server, "PipelineOrchestrator", lambda *args, **kwargs: SimpleNamespace(
        cloud_model=model, _cloud_available=True))
    client = server.create_app().test_client()
    base = "/api/project/demo/page-prompts"
    assert client.get(base).json["status"] == "idle"
    assert client.get("/api/project/missing/page-prompts").status_code == 404
    assert client.get(base + "/export").status_code == 404
    assert client.post(base, json=[]).status_code == 400
    assert client.post(base, json={"action": "oops"}).status_code == 400
    assert client.post(base, json={"settings": []}).status_code == 400
    with server._generation_lock:
        server._prompt_jobs.add(("demo", "test"))
    try:
        assert client.post(base, json={}).status_code == 409
    finally:
        server._prompt_jobs.discard(("demo", "test"))
    assert client.post(base, json={"action": "start", "settings": {"reading": "ltr"}}).status_code == 202
    assert wait_for(str(directory))["status"] == "ready"
    assert ("demo", "page-prompts") not in server._prompt_jobs
    data = client.get(base).json
    assert "left-to-right" in data["pages"][0]["prompt"]
    assert client.get(base + "/export?format=text").status_code == 200
    assert client.get(base + "/export?format=json").json["pages"] == data["pages"]
    assert client.get(base + "/export?format=zip").mimetype == "application/zip"
    assert client.get(base + "/export?format=pdf").status_code == 400
    (directory / "chapters" / "chapter_003.md").write_text("# Chapter 3\n\nThey board the train.")
    assert client.get(base).json["stale"] and client.get(base + "/export").status_code == 409
    assert client.post(base, json={"action": "stop"}).status_code == 200


def test_empty_chapter_is_skipped_and_model_errors_remain_actionable(tmp_path):
    directory = project(tmp_path)
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n")
    story_pages.start(directory, Model)
    data = wait_for(directory)
    assert data["status"] == "ready" and data["scenes_done"] == 1
    assert data["empty_chapters"] == [1] and data["pages"][0]["chapter"] == 2
    assert any("Chapter 1 contains no story text" in warning for warning in data["warnings"])
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n\nThe station is quiet.")
    story_pages.start(directory, lambda: Model(RuntimeError("Provider echo of private source")))
    data = wait_for(directory)
    assert data["status"] == "failed" and "private source" not in json.dumps(data)


def test_all_empty_chapters_are_rejected_without_fabricating_pages(tmp_path):
    directory = project(tmp_path)
    for chapter in (tmp_path / "chapters").glob("*.md"):
        chapter.write_text("# Empty chapter\n\n")
    with pytest.raises(ValueError, match="no story text"):
        story_pages.start(directory, lambda: pytest.fail("An empty project must not call the model"))
    assert story_pages.payload(directory)["pages"] == []


def test_long_single_paragraphs_are_fully_covered_without_truncation():
    body = " ".join(f"word{i}" for i in range(7000))
    chunks = story_pages._scenes("# Chapter 1\n\n" + body)
    assert len(chunks) > 1 and all(len(chunk) <= manga.MAX_SCENE_CHARS for chunk in chunks)
    assert " ".join(chunks).split() == body.split()


def test_rendered_prompts_are_saved_incrementally_without_opening_the_view(tmp_path):
    directory = project(tmp_path)
    entered, release = threading.Event(), threading.Event()

    class Midway(Model):
        def generate(self, **kwargs):
            if len(self.calls) == 1:
                entered.set()
                assert release.wait(5)
            return super().generate(**kwargs)

    model = Midway()
    story_pages.start(directory, lambda: model)
    try:
        assert entered.wait(5)
        saved = json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text())
        assert saved["status"] == "running" and saved["scenes_done"] == 1 and len(saved["pages"]) == 1
        text = (tmp_path / "story_pages" / "page_prompts.txt").read_text()
        assert text == story_pages.export_text(saved)
        one_page = (tmp_path / "story_pages" / "pages" / "page_0001.txt").read_text()
        assert saved["pages"][0]["prompt"] in one_page and "Chapter 1 / Scene 1" in one_page
        assert "intimate night" not in text
    finally:
        release.set()
        data = wait_for(directory)
    assert data["status"] == "ready"
    assert json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text()) == data
    assert (tmp_path / "story_pages" / "page_prompts.txt").read_text() == story_pages.export_text(data)
    assert len(list((tmp_path / "story_pages" / "pages").glob("page_*.txt"))) == 3


def test_saved_prompt_files_refresh_with_cast_changes_and_backfill_old_runs(tmp_path):
    directory = project(tmp_path)
    story_pages.start(directory, Model)
    original = wait_for(directory)
    output = tmp_path / "story_pages"
    for file in (output / "page_prompts.txt", output / "page_prompts.json", output / "pages" / "page_0001.txt"):
        file.unlink()
    # Existing cached runs materialize final prompts without another model call.
    data = story_pages.payload(directory)
    assert data == original and (output / "pages" / "page_0001.txt").is_file()
    assert json.loads((output / "page_prompts.json").read_text()) == data
    before = (output / "page_prompts.txt").stat().st_mtime_ns
    story_pages.payload(directory)
    assert (output / "page_prompts.txt").stat().st_mtime_ns == before
    manga.update_cast_entry(directory, "Maya", {"identity": {"age_range": "25", "hair": "short brown bob"}})
    data = story_pages.payload(directory)
    assert data["stale"] and "short brown bob" in data["pages"][0]["prompt"]
    assert json.loads((output / "page_prompts.json").read_text()) == data
    text = (output / "page_prompts.txt").read_text()
    assert "short brown bob" in text and "Update page prompts before using these saved pages" in text
    assert "Update page prompts before using this saved page" in (output / "pages" / "page_0001.txt").read_text()


def test_rerun_removes_obsolete_page_files_and_preserves_other_files(tmp_path):
    directory = project(tmp_path)
    story_pages.start(directory, Model)
    assert len(wait_for(directory)["pages"]) == 3
    pages = tmp_path / "story_pages" / "pages"
    (pages / "notes.txt").write_text("User notes")
    (tmp_path / "chapters" / "chapter_002.md").unlink()
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n\nThe station is quiet.")
    story_pages.start(directory, Model)
    data = wait_for(directory)
    assert data["status"] == "ready" and len(data["pages"]) == 1
    assert sorted(file.name for file in pages.iterdir()) == ["notes.txt", "page_0001.txt"]
    assert (pages / "notes.txt").read_text() == "User notes"


def test_prompt_file_replacement_failure_preserves_previous_complete_file(tmp_path, monkeypatch):
    path = tmp_path / "page_prompts.txt"
    path.write_text("Prior complete prompts")

    def failed_replace(source, target):
        raise OSError("Simulated interrupted write")

    monkeypatch.setattr(story_pages.os, "replace", failed_replace)
    with pytest.raises(OSError, match="interrupted write"):
        story_pages._write_text(str(path), "Updated prompts")
    assert path.read_text() == "Prior complete prompts"
    assert list(tmp_path.iterdir()) == [path]


def test_clear_removes_saved_prompts_and_cache_but_preserves_settings_and_source(tmp_path):
    directory = project(tmp_path)
    options = {"color": "bw", "reading": "ltr", "aspect": "3:4", "panels_per_page": 6}
    (tmp_path / "manga" / "refs").mkdir()
    (tmp_path / "manga" / "refs" / "maya.png").write_bytes(b"character reference")
    (tmp_path / "manga" / "storyboard.json").write_text("Original manga storyboard")
    protected = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    story_pages.start(directory, Model, options)
    assert wait_for(directory)["has_saved_data"]
    root = tmp_path / "story_pages"
    custom = [root / "notes.txt", root / "scenes" / "manual.json", root / "pages" / "notes.txt"]
    for path in custom:
        path.write_text("User-owned notes")
    data = story_pages.clear(directory)
    assert data["status"] == "idle" and data["pages"] == [] and not data["has_saved_data"]
    assert data["settings"] == options and not data["stale"]
    assert not (root / "run.json").exists()
    assert not (root / "page_prompts.txt").exists() and not (root / "page_prompts.json").exists()
    assert not list((root / "pages").glob("page_*.txt"))
    assert list((root / "scenes").glob("*.json")) == [root / "scenes" / "manual.json"]
    assert all(path.read_text() == "User-owned notes" for path in custom)
    for path, content in protected.items():
        assert path.read_bytes() == content
    assert story_pages.payload(directory) == data
    assert not (root / "page_prompts.txt").exists() and not (root / "page_prompts.json").exists()
    model = Model()
    story_pages.start(directory, lambda: model)
    regenerated = wait_for(directory)
    assert regenerated["status"] == "ready" and len(model.calls) == 3
    assert regenerated["settings"] == options and regenerated["has_saved_data"]


def test_clear_detects_cache_only_data_and_empty_clear_does_not_create_exports(tmp_path):
    directory = project(tmp_path)
    assert not story_pages.payload(directory)["has_saved_data"]
    assert story_pages.clear(directory)["status"] == "idle"
    assert not (tmp_path / "story_pages").exists()
    cached = tmp_path / "story_pages" / "scenes" / ("a" * 64 + ".json")
    cached.parent.mkdir(parents=True)
    cached.write_text(json.dumps(adapted()))
    data = story_pages.payload(directory)
    assert data["status"] == "idle" and data["pages"] == [] and data["has_saved_data"]
    assert story_pages.clear(directory)["has_saved_data"] is False
    assert not cached.exists() and not (tmp_path / "story_pages" / "scenes").exists()
    assert not (tmp_path / "story_pages" / "page_prompts.txt").exists()


def test_clear_can_recover_from_invalid_saved_run_metadata(tmp_path):
    directory = project(tmp_path)
    root = tmp_path / "story_pages"
    root.mkdir()
    (root / "run.json").write_text('{"settings":["invalid legacy metadata"]}')
    (root / "settings.json").write_text('{"reading":"ltr","panels_per_page":6}')
    data = story_pages.clear(directory)
    assert data["status"] == "idle" and not data["has_saved_data"]
    assert data["settings"]["reading"] == "ltr" and data["settings"]["panels_per_page"] == 6


def test_stop_while_model_is_loading_finishes_without_generating_a_scene(tmp_path):
    directory = project(tmp_path)
    entered = threading.Event()

    class WaitingModel(Model):
        def prepare_for_generation(self, on_status, should_cancel):
            on_status("waiting_for_model", "Waiting for local model to load…", model="test", model_state="loading")
            entered.set()
            deadline = time.monotonic() + 5
            while not should_cancel() and time.monotonic() < deadline:
                time.sleep(0.01)
            if should_cancel():
                raise PipelineCancelledError("Stopped while loading")
            raise AssertionError("Expected the loading wait to be stopped")

    model = WaitingModel()
    story_pages.start(directory, lambda: model)
    assert entered.wait(5)
    waiting = story_pages.status(directory)
    assert waiting["phase"] == "waiting_for_model" and waiting["model_state"] == "loading"
    assert story_pages.stop(directory)["status"] == "stopping"
    data = wait_for(directory)
    assert data["status"] == data["phase"] == "stopped" and data["scenes_done"] == 0
    assert not data["error"] and model.calls == []


def test_missing_local_weights_error_is_actionable_and_saved(tmp_path):
    directory = project(tmp_path)

    class MissingModel(Model):
        def prepare_for_generation(self, **kwargs):
            raise LocalModelNotReadyError("Local model weights are missing: /models/missing.gguf. Restore the GGUF file, then resume.")

    model = MissingModel()
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == data["phase"] == "failed"
    assert "weights are missing" in data["error"] and "/models/missing.gguf" in data["error"]
    assert model.calls == []
    assert json.loads((tmp_path / "story_pages" / "page_prompts.json").read_text())["error"] == data["error"]


def test_page_prompt_groq_selection_bypasses_the_global_story_backend(tmp_path, monkeypatch):
    import app as server
    import config
    directory = tmp_path / "demo"
    directory.mkdir()
    project(directory)
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(config, "GROQ_MODEL", "qwen/test-configured")
    monkeypatch.setattr(server, "PipelineOrchestrator", lambda *args, **kwargs: pytest.fail("Groq page prompts must not initialize the selected local story pipeline"))
    models = []

    def make_model(model):
        models.append(model)
        result = Model()
        result.model = model
        return result

    monkeypatch.setattr(server, "GroqModel", make_model)
    client = server.create_app().test_client()
    base = "/api/project/demo/page-prompts"
    result = client.post(base, json={"settings": {"model_backend": "groq"}})
    assert result.status_code == 202
    data = wait_for(str(directory))
    assert data["status"] == "ready" and data["settings"]["model_backend"] == "groq"
    assert data["model"] == "qwen/test-configured" and models == ["qwen/test-configured"]
    cleared = client.delete(base)
    assert cleared.status_code == 200 and cleared.json["settings"]["model_backend"] == "groq"
    assert client.post(base, json={}).status_code == 202
    assert wait_for(str(directory))["status"] == "ready"
    assert models == ["qwen/test-configured", "qwen/test-configured"]


def test_optional_model_settings_preserve_old_settings_shape():
    assert story_pages.settings() == story_pages.DEFAULTS
    assert story_pages.settings({"model_backend": "invalid", "groq_model": "bad model; value"}) == story_pages.DEFAULTS
    selected = story_pages.settings({"model_backend": "groq", "groq_model": "openai/gpt-oss-120b"})
    assert selected == {**story_pages.DEFAULTS, "model_backend": "groq", "groq_model": "openai/gpt-oss-120b"}


def test_clear_unlinks_nested_generated_symlinks_without_following_targets(tmp_path):
    directory = tmp_path / "project"
    directory.mkdir()
    project(directory)
    root = directory / "story_pages"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    files = {
        outside / ("a" * 64 + ".json"): "External cached data",
        outside / "page_0001.txt": "External page data",
        outside / "run.json": '{"settings":{"reading":"ltr"}}',
        outside / "settings.json": '{"reading":"ltr"}',
    }
    for path, content in files.items():
        path.write_text(content)
    (root / "scenes").symlink_to(outside, target_is_directory=True)
    (root / "pages").symlink_to(outside, target_is_directory=True)
    (root / "run.json").symlink_to(outside / "run.json")
    (root / "page_prompts.txt").symlink_to(outside / "page_0001.txt")
    (root / "settings.json").symlink_to(outside / "settings.json")
    data = story_pages.clear(str(directory))
    assert data["status"] == "idle" and not data["has_saved_data"]
    assert data["settings"] == story_pages.DEFAULTS
    assert not (root / "scenes").exists() and not (root / "pages").exists()
    assert not (root / "settings.json").is_symlink()
    assert all(path.read_text() == content for path, content in files.items())


def test_clear_rejects_symlinked_storage_root_without_modifying_target(tmp_path):
    directory = tmp_path / "project"
    directory.mkdir()
    project(directory)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "run.json").write_text("External run data")
    (directory / "story_pages").symlink_to(outside, target_is_directory=True)
    with pytest.raises(story_pages.StoragePathError, match="symbolic link"):
        story_pages.clear(str(directory))
    assert (outside / "run.json").read_text() == "External run data"
    assert (directory / "story_pages").is_symlink()


def test_delete_api_returns_idle_and_rejects_busy_projects_or_active_workers(tmp_path, monkeypatch):
    import app as server
    import config
    directory = tmp_path / "demo"
    directory.mkdir()
    project(directory)
    cached = directory / "story_pages" / "scenes" / ("a" * 64 + ".json")
    cached.parent.mkdir(parents=True)
    cached.write_text(json.dumps(adapted()))
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path))
    client = server.create_app().test_client()
    base = "/api/project/demo/page-prompts"
    assert client.get(base).json["has_saved_data"]
    assert client.delete("/api/project/missing/page-prompts").status_code == 404
    with server._generation_lock:
        server._prompt_jobs.add(("demo", "another-operation"))
    try:
        assert client.delete(base).status_code == 409
        assert cached.exists()
    finally:
        server._prompt_jobs.discard(("demo", "another-operation"))
    with monkeypatch.context() as patch:
        patch.setitem(story_pages._RUNNING, str(directory), threading.Event())
        assert client.delete(base).status_code == 409
        assert cached.exists()
    result = client.delete(base)
    assert result.status_code == 200
    assert result.json["status"] == "idle" and result.json["pages"] == [] and not result.json["has_saved_data"]
    assert client.get(base).json == result.json
    assert client.get(base + "/export").status_code == 404
    assert not (directory / "story_pages" / "page_prompts.txt").exists()


def test_missing_scene_metadata_is_repaired_from_supported_draft_setup(tmp_path):
    directory = project(tmp_path)
    old = adapted()
    old.pop('scene_context')
    model = Model(old, adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 3
    assert data['pages'][0]['recovery']['method'] == 'schema_repair'
    assert 'scene_context' in model.calls[0]['system']
    assert 'PREVIOUS SCENE END STATE' in model.calls[1]['prompt']
    cached = story_pages._validate(old, manga.read_cast(directory))
    assert cached['scene_context']['transition'] == 'unspecified'


def test_scene_context_and_visible_outfit_reach_next_scene_and_saved_prompts(tmp_path):
    directory = project(tmp_path)
    first = adapted()
    first['pages'][0]['panels'][0]['characters'][0]['outfit'] = 'navy jacket and trousers'
    first['pages'][0]['panels'][0]['characters'][0]['action'] = 'holding a train ticket'
    second = adapted('Maya looks down at the train ticket.')
    second['wardrobe'] = {'Maya': 'navy jacket and trousers'}
    second['scene_context'] = {'transition': 'continuation', 'location': 'station', 'time': 'overcast afternoon', 'reason': 'The same wait at the station continues.'}
    model = Model(first, second, adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready'
    prompt = model.calls[1]['prompt']
    end_state = json.loads(prompt.split('PREVIOUS SCENE END STATE (last visible setup; do not invent identity facts):\n', 1)[1].split('\nSCENE PROSE DATA', 1)[0])
    assert end_state['wardrobe']['Maya'] == 'navy jacket and trousers'
    assert end_state['location'] == 'station'
    assert 'holding a train ticket' in json.dumps(end_state)
    page = data['pages'][1]
    assert page['context']['transition'] == 'continuation'
    assert 'navy jacket and trousers' in page['prompt'] and 'station' in page['prompt']
    assert 'previous' in page['prompt'].lower() and 'continu' in page['prompt'].lower()
    saved = json.loads((tmp_path / 'story_pages' / 'page_prompts.json').read_text())
    assert saved['pages'][1]['context'] == page['context']
    assert 'navy jacket and trousers' in (tmp_path / 'story_pages' / 'pages' / 'page_0002.txt').read_text()


def test_legacy_saved_scenes_gain_context_without_regenerating_or_changing_source(tmp_path):
    directory = project(tmp_path)
    old = adapted()
    old.pop('scene_context')
    chapter = (tmp_path / 'chapters' / 'chapter_001.md').read_text()
    manga._write_json(story_pages._path(directory, 'run.json'), {
        'status': 'stopped', 'settings': dict(story_pages.DEFAULTS), 'scenes': [{'chapter': 1, 'index': 0, **old}],
    })
    data = story_pages.payload(directory)
    assert len(data['pages']) == 1 and data['pages'][0]['context']['location'] == 'station'
    assert data['pages'][0]['context']['transition'] != 'continuation'
    assert 'grey raincoat' in data['pages'][0]['prompt']
    assert (tmp_path / 'chapters' / 'chapter_001.md').read_text() == chapter
    assert (tmp_path / 'story_pages' / 'page_prompts.txt').is_file()


def test_outfit_change_stays_consistent_in_next_page_header_and_panel_body(tmp_path):
    directory = project(tmp_path)
    scene = adapted()
    following_page = copy.deepcopy(scene['pages'][0])
    scene['pages'][0]['panels'][0]['characters'][0]['outfit'] = 'navy jacket and trousers'
    scene['pages'].append(following_page)
    story_pages.start(directory, lambda: Model(scene, adapted(), adapted()))
    data = wait_for(directory)
    assert data['status'] == 'ready'
    second = data['pages'][1]
    assert second['context']['transition'] == 'continuation'
    assert 'navy jacket and trousers' in second['prompt']
    assert 'wearing navy jacket and trousers' in second['prompt']
    assert 'wearing grey raincoat' not in second['prompt']


@pytest.mark.parametrize('missing', ['clothing', 'action'])
def test_incomplete_visible_setup_is_rewritten_before_saving(tmp_path, missing):
    directory = project(tmp_path)
    bad = adapted()
    if missing == 'clothing':
        bad['wardrobe'] = {}
    else:
        bad['pages'][0]['panels'][0]['characters'][0].update(pose='', action='', expression='')
    model = Model(bad, adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 4
    assert 'grey raincoat' in data['pages'][0]['prompt']
    assert 'waiting' in data['pages'][0]['prompt']


def face_scene(known_outfit=''):
    value = adapted("A tight portrait of Maya's face, showing an affectionate expression.", 'interior')
    value['wardrobe'] = {'Maya': known_outfit} if known_outfit else {}
    value['visual_plan'] = {'purpose': 'An emotional connection is established.',
                            'treatment': 'Keep remembered clothing for a later wide view; show the expression here.'}
    panel = value['pages'][0]['panels'][0]
    panel.update(beat='before', focus='faces', shot='wide')
    panel['characters'][0].update(visible_region='face', expression='affectionate', pose='standing', action='adjusting the coat')
    return value


@pytest.mark.parametrize('known_outfit', ['', 'grey raincoat'])
def test_face_only_frame_needs_no_clothes_or_bedding_and_hides_known_wardrobe(tmp_path, known_outfit):
    directory = project(tmp_path)
    scene = face_scene(known_outfit)
    scene['visual_plan']['treatment'] += ' The known grey raincoat belongs to later wider framing.'
    story_pages.start(directory, lambda: Model(scene, adapted(), adapted()))
    data = wait_for(directory)
    assert data['status'] == 'ready'
    first = data['pages'][0]
    assert 'face close-up' in first['prompt'] and 'affectionate' in first['prompt']
    assert 'raincoat' not in first['prompt'] and 'standing' not in first['prompt']
    assert 'adjusting the coat' not in first['prompt'] and 'blanket' not in first['prompt']
    assert 'Clothing/coverage:' not in first['prompt']
    assert first['context']['panels'][0]['characters'][0]['wardrobe_visible'] is False
    assert 'grey raincoat' in first['visual_plan']['treatment']
    if known_outfit:
        assert first['context']['ending_context']['wardrobe']['Maya'] == known_outfit


def test_hand_frame_uses_visible_action_without_face_expression_or_outfit(tmp_path):
    directory = project(tmp_path)
    scene = adapted('A close view of Maya\'s hands holding a folded letter.')
    scene['wardrobe'] = {}
    panel = scene['pages'][0]['panels'][0]
    panel.update(beat='before', focus='hands')
    panel['characters'][0].update(visible_region='hands', outfit='', pose='', expression='sorrowful', action='holding a folded letter')
    story_pages.start(directory, lambda: Model(scene, adapted(), adapted()))
    data = wait_for(directory)
    assert data['status'] == 'ready'
    prompt = data['pages'][0]['prompt']
    assert 'hands close-up' in prompt and 'holding a folded letter' in prompt
    assert 'sorrowful' not in prompt and 'Clothing/coverage:' not in prompt and 'wearing ' not in prompt


def test_single_transition_panel_needs_no_people_clothing_or_invented_aftermath(tmp_path):
    directory = project(tmp_path)
    scene = adapted('A quiet view of the sitting room wall and its established window.', 'environment')
    scene['wardrobe'] = {}
    scene['visual_plan'] = {'purpose': 'A private moment passes within the existing setting.',
                            'treatment': 'Use one location detail, then return to the next source event.'}
    panel = scene['pages'][0]['panels'][0]
    panel.update(beat='transition', focus='environment', characters=[], dialogue=[], extras='', setting='sitting room')
    story_pages.start(directory, lambda: Model(scene, adapted(), adapted()))
    data = wait_for(directory)
    assert data['status'] == 'ready'
    prompt = data['pages'][0]['prompt']
    assert 'transition; environment' in prompt and 'sitting room' in prompt
    assert 'Clothing/coverage:' not in prompt and 'blanket' not in prompt
    assert 'morning' not in prompt and 'conversation' not in prompt


def test_mixed_visual_sequence_survives_cache_json_text_and_zip(tmp_path):
    directory = project(tmp_path)
    scene = face_scene('navy jacket')
    face = scene['pages'][0]['panels'][0]
    hands = copy.deepcopy(face)
    hands.update(beat='before', focus='hands', description='Close on Maya\'s hands resting on a letter.')
    hands['characters'][0].update(visible_region='hands', pose='', action='resting hands on a letter')
    detail = copy.deepcopy(face)
    detail.update(beat='transition', focus='detail', description='The established window catches the room light.', characters=[], dialogue=[])
    after = copy.deepcopy(face)
    after.update(beat='after', description='A face portrait of Maya with a quiet, reflective expression.')
    after['characters'][0]['expression'] = 'reflective'
    scene['pages'][0]['panels'] = [face, hands, detail, after]
    story_pages.start(directory, lambda: Model(scene, adapted(), adapted()))
    data = wait_for(directory)
    assert data['status'] == 'ready'
    stored = story_pages.status(directory)['scenes'][0]
    panels = stored['pages'][0]['panels']
    assert [panel['beat'] for panel in panels] == ['before', 'before', 'transition', 'after']
    assert [panel['focus'] for panel in panels] == ['faces', 'hands', 'detail', 'faces']
    assert panels[0]['characters'][0]['visible_region'] == 'face'
    assert stored['visual_plan'] == scene['visual_plan']
    prompt = data['pages'][0]['prompt']
    assert 'navy jacket' not in prompt and 'blanket' not in prompt
    assert 'face close-up' in prompt and 'hands close-up' in prompt and 'detail shot' in prompt
    assert 'reflective' in prompt and 'established window' in prompt
    assert (tmp_path/'story_pages'/'pages'/'page_0001.txt').read_text().endswith(prompt)
    archive = zipfile.ZipFile(io.BytesIO(story_pages.export_zip(directory, data)))
    zipped = json.loads(archive.read('page_prompts.json'))
    assert zipped['pages'][0]['visual_plan'] == scene['visual_plan']
    assert zipped['pages'][0]['context']['panels'][1]['characters'][0]['visible_region'] == 'hands'


def test_incomplete_body_frame_can_be_replanned_as_face_instead_of_supplied_clothes(tmp_path):
    directory = project(tmp_path)
    bad = adapted()
    bad['wardrobe'] = {}
    model = Model(bad, face_scene(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 4
    first = data['pages'][0]['prompt']
    assert 'face close-up' in first and 'wearing ' not in first and 'blanket' not in first
    assert 'reframe unsuitable body-inclusive shots instead of inventing covering' in model.calls[1]['prompt']


def test_outside_frame_placeholder_is_not_treated_as_visible_clothing(tmp_path):
    directory = project(tmp_path)
    bad = adapted()
    bad['wardrobe'] = {'Maya': 'outfit not specified in this scene'}
    bad['pages'][0]['panels'][0]['characters'][0]['outfit'] = 'outside the frame'
    bad['pages'][0]['panels'][0]['characters'][0]['coverage'] = 'not visible'
    model = Model(bad, face_scene(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 4
    assert 'face close-up' in data['pages'][0]['prompt']
    assert 'wearing outside' not in data['pages'][0]['prompt']


def compact_spec():
    return {'location': 'station', 'time': 'afternoon', 'transition': 'new_scene',
            'purpose': 'Maya waits for her companion at the station.', 'frames': [
                {'beat': 'before', 'focus': 'faces', 'description': 'A face portrait of Maya, looking thoughtful.',
                 'people': [{'name': 'Maya', 'expression': 'thoughtful'}]},
                {'beat': 'transition', 'focus': 'environment', 'description': 'A quiet view of the established platform.', 'people': []}]}


def test_missing_panel_tags_are_repaired_without_rewriting_matching_images(tmp_path):
    directory = project(tmp_path)
    scene = adapted()
    original = scene['pages'][0]['panels'][0]['description']
    scene['pages'][0]['panels'][0].pop('beat')
    scene['pages'][0]['panels'][0].pop('focus')
    model = Model(scene, adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 3
    assert original in data['pages'][0]['prompt']
    assert data['pages'][0]['recovery']['method'] == 'schema_repair'
    assert data['recovered_scenes'] == 0


def test_compact_source_matched_recovery_continues_and_is_cached(tmp_path):
    directory = project(tmp_path)
    model = Model(None, None, compact_spec(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and data['scenes_done'] == 3 and len(model.calls) == 5
    first = data['pages'][0]
    assert first['recovery']['method'] == 'minimal_storyboard' and first['recovery']['attempts'] == 3
    assert data['recovered_scenes'] == 1
    assert 'station' in first['prompt'] and 'thoughtful' in first['prompt']
    assert 'blanket' not in first['prompt']
    saved = json.loads((tmp_path/'story_pages'/'page_prompts.json').read_text())
    assert saved['pages'][0]['recovery'] == first['recovery']
    story_pages.start(directory, lambda: pytest.fail('Recovered scenes should be reused from cache'))
    assert wait_for(directory)['status'] == 'ready'


def test_valid_whole_frame_can_be_retained_when_other_draft_fields_are_unsuitable(tmp_path):
    directory = project(tmp_path)
    draft = adapted('Maya checks the station clock.')
    draft['adaptation']['note'] = 'sexual detail'
    model = Model(draft, draft, None, None, adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 6
    assert data['pages'][0]['recovery']['method'] == 'validated_partial'
    assert 'Maya checks the station clock' in data['pages'][0]['prompt']
    assert 'sexual detail' not in json.dumps(data)


def test_temporary_provider_capacity_wait_resumes_without_user_retry(tmp_path):
    from models.base import RateLimitExhaustedError
    directory = project(tmp_path)
    model = Model(RateLimitExhaustedError('Capacity temporarily unavailable', wait_seconds=0), adapted(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and data['scenes_done'] == 3
    assert len(model.calls) == 4 and data['retry_count'] == 0 and data['retry_at'] == 0


def test_stop_after_invalid_response_does_not_dispatch_another_request(tmp_path):
    directory = project(tmp_path)
    gate, entered = threading.Event(), threading.Event()
    model = Model(None, gate=gate, entered=entered)
    story_pages.start(directory, lambda: model)
    try:
        assert entered.wait(5)
        story_pages.stop(directory)
    finally:
        gate.set()
    data = wait_for(directory)
    assert data['status'] == 'stopped' and len(model.calls) == 1
    assert data['scenes_done'] == 0 and not data['pages']


def test_exhausted_adaptation_cycle_retries_and_clears_schedule_during_next_request(tmp_path):
    directory = project(tmp_path)
    entered, release = threading.Event(), threading.Event()

    class Recovering(Model):
        def generate(self, **kwargs):
            if len(self.calls) == 4:
                entered.set()
                assert release.wait(5)
            return super().generate(**kwargs)

    model = Recovering(None, None, None, None, adapted(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    try:
        assert entered.wait(5)
        midway = story_pages.payload(directory)
        assert midway['status'] == 'running' and midway['phase'] == 'generating_scene'
        assert midway['retry_count'] == 1 and midway['retry_at'] == 0
    finally:
        release.set()
    data = wait_for(directory)
    assert data['status'] == 'ready' and data['scenes_done'] == 3 and len(model.calls) == 7


@pytest.mark.parametrize('failure', ['connection', 'timeout', 'server'])
def test_transient_sdk_errors_retry_automatically(tmp_path, failure):
    import httpx
    from openai import APIConnectionError, APITimeoutError, InternalServerError
    directory = project(tmp_path)
    request = httpx.Request('POST', 'https://example.test/generate')
    errors = {'connection': APIConnectionError(request=request), 'timeout': APITimeoutError(request=request),
              'server': InternalServerError('Temporary outage', response=httpx.Response(503, request=request), body={})}
    model = Model(errors[failure], adapted(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 4


def test_permanent_authentication_error_does_not_spin_in_retry_loop(tmp_path):
    import httpx
    from openai import AuthenticationError
    directory = project(tmp_path)
    request = httpx.Request('POST', 'https://example.test/generate')
    model = Model(AuthenticationError('private provider response', response=httpx.Response(401, request=request), body={}))
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'failed' and len(model.calls) == 1
    assert 'private provider response' not in json.dumps(data)


def test_provider_retry_delay_is_honored_and_stop_interrupts_the_wait(tmp_path):
    from models.base import RateLimitExhaustedError
    directory = project(tmp_path)
    model = Model(RateLimitExhaustedError('Temporary capacity limit', wait_seconds=90))
    story_pages.start(directory, lambda: model)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        data = story_pages.payload(directory)
        if data.get('retry_at'):
            break
        time.sleep(0.01)
    assert data['status'] == 'running' and data['retry_at'] > time.time() + 85
    story_pages.stop(directory)
    stopped = wait_for(directory)
    assert stopped['status'] == 'stopped' and stopped['retry_at'] == 0 and len(model.calls) == 1


def test_provider_rejection_requests_a_different_visible_adaptation(tmp_path):
    from models.base import ContentBlockedError
    directory = project(tmp_path)
    model = Model(ContentBlockedError('Provider declined the draft'), adapted(), adapted(), adapted())
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data['status'] == 'ready' and len(model.calls) == 4
    assert 'different source-supported visible beat or camera focus' in model.calls[1]['prompt']
