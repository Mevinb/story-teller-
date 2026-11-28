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


def adapted(description="Rain glows on the station windows.", approach="direct"):
    return {
        "wardrobe": {"Maya": "grey raincoat"},
        "pages": [{"page_turn_hook": "A train approaches.", "panels": [
            {"size": "large", "shot": "wide", "angle": "eye_level", "description": description,
             "setting": "station", "lighting": "overcast afternoon", "characters": [
                 {"name": "Maya", "expression": "thoughtful", "pose": "standing", "action": "waiting"}],
             "dialogue": [{"speaker": "Maya", "type": "speech", "text": "We should go."}]}]}],
        "adaptation": {"approach": approach, "note": "A quiet view establishes the passing time."},
        "continuity": "Maya waits at the station in her grey raincoat.",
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
    assert "coercion or abuse" in model.calls[0]["system"]
    assert "shadows" in model.calls[0]["system"].lower() and "never outlines of an act" in model.calls[0]["system"]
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
    assert "cropping alone must never conceal an explicit act" in model.calls[0]["system"]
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
    assert "Clothing is not required underneath the blanket" in model.calls[0]["system"]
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
    assert "Rewrite as safe visible environment" in model.calls[1]["prompt"]
    assert "sexual detail" not in json.dumps(data)
    for file in (tmp_path / "story_pages" / "scenes").glob("*.json"):
        assert not story_pages._UNSUITABLE.search(file.read_text())


def test_failed_scene_is_not_exported_and_resume_keeps_completed_work(tmp_path):
    directory = project(tmp_path)
    bad = adapted("They have sex.")
    model = Model(adapted(), bad)
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "failed" and data["scenes_done"] == 1 and len(data["pages"]) == 1
    assert "They have sex" not in json.dumps(data)
    resumed = Model(adapted())
    story_pages.start(directory, lambda: resumed)
    assert wait_for(directory)["status"] == "ready" and len(resumed.calls) == 2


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


def test_empty_chapter_and_model_error_never_report_complete(tmp_path):
    directory = project(tmp_path)
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n")
    story_pages.start(directory, Model)
    data = wait_for(directory)
    assert data["status"] == "failed" and "Chapter 1 has no prose" in data["error"]
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n\nThe station is quiet.")
    story_pages.start(directory, lambda: Model(RuntimeError("Provider echo of private source")))
    data = wait_for(directory)
    assert data["status"] == "failed" and "private source" not in json.dumps(data)


def test_long_single_paragraphs_are_fully_covered_without_truncation():
    body = " ".join(f"word{i}" for i in range(7000))
    chunks = story_pages._scenes("# Chapter 1\n\n" + body)
    assert len(chunks) > 1 and all(len(chunk) <= manga.MAX_SCENE_CHARS for chunk in chunks)
    assert " ".join(chunks).split() == body.split()
