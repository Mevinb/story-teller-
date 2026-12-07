"""Saved Local manga lifecycle, using in-memory Groq/Comfy substitutes only."""
import copy
import json
from pathlib import Path
import threading

import pytest

from pipeline import local_manga as local
from test_local_manga import FakeComfy, FakeModel, make_project, options, script, wait_finished


class SceneModel:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("An unrelated or already saved scene was sent to Groq.")
        value = copy.deepcopy(self.responses.pop(0))
        return type("Response", (), {"as_json": lambda self: value})()


def paced_scene(*panel_counts):
    value = script()
    template = value["pages"][0]["panels"][0]
    value["pages"] = []
    for page_index, count in enumerate(panel_counts):
        panels = []
        for panel_index in range(count):
            panel = copy.deepcopy(template)
            panel["size"] = "medium"
            panel["description"] = f"Maya reads the letter in the study, moment {page_index + 1}.{panel_index + 1}."
            panels.append(panel)
        value["pages"].append({"page_turn_hook": "", "panels": panels})
    return value


def scene_options():
    result = options()
    result.pop("panels_per_page")
    return result


def source_scenes(root, count):
    scenes = [f"Maya reads letter {index + 1} in the study." for index in range(count)]
    (root / "chapters/chapter_001.md").write_text("# Chapter 1\n\n" + "\n\n* * *\n\n".join(scenes))


def no_new_model():
    raise AssertionError("Saved or manually edited storyboards must not be sent to Groq again.")


def test_adaptive_panel_counts_pause_and_continue_keep_saved_work(tmp_path):
    root = make_project(tmp_path / "adaptive")
    source_scenes(root, 3)
    original_story = (root / "chapters/chapter_001.md").read_bytes()
    model = SceneModel(paced_scene(1), paced_scene(3), paced_scene(6))
    gate = threading.Event()
    client = FakeComfy(gate)
    local.start("adaptive", root, lambda: model, client, scene_options())
    assert client.queued.wait(3)
    paused = local.pause(root, client)
    assert paused["status"] == "stopping" and len(paused["pages"]) == 1
    gate.set()
    wait_finished(root)
    first = local.status(root, client)
    assert first["status"] == "stopped" and first["scenes_done"] == 1
    assert first["pages"][0]["panel_count"] == 1 and first["can_continue"]
    first_image = Path(local.image_path(root, first["pages"][0]["number"]))
    saved_image = first_image.read_bytes()
    saved_settings = copy.deepcopy(first["settings"])

    local.continue_run("adaptive", root, lambda: model, client)
    wait_finished(root)
    final = local.status(root, client)
    assert final["status"] == "ready" and final["scenes_done"] == final["scenes_total"] == 3
    assert [page["panel_count"] for page in final["pages"]] == [1, 3, 6]
    assert final["settings"] == saved_settings and "panels_per_page" not in final["settings"]
    assert len(model.calls) == 3 and len(client.workflows) == 3
    assert [sum(node["class_type"] == "TextEncodeQwenImage21" for node in graph.values()) for graph in client.workflows] == [1, 3, 6]
    assert Path(local.image_path(root, final["pages"][0]["number"])) == first_image
    assert first_image.read_bytes() == saved_image
    assert (root / "chapters/chapter_001.md").read_bytes() == original_story


def test_manual_visual_edits_survive_continue_and_image_remake_adds_version(tmp_path):
    root = make_project(tmp_path / "manual")
    original_state = (root / "state.json").read_bytes()
    model = FakeModel(paced_scene(2))
    client = FakeComfy()
    local.start("manual", root, lambda: model, client, scene_options())
    wait_finished(root)
    page = local.status(root, client)["pages"][0]
    number = page["number"]
    original_image = Path(local.image_path(root, number))
    original_pixels = original_image.read_bytes()
    edited = copy.deepcopy(page["script"])
    edited["panels"].append(copy.deepcopy(edited["panels"][-1]))
    edited["panels"][-1]["description"] = "Maya folds the letter at the study desk."
    for panel in edited["panels"]:
        panel["characters"][0]["outfit"] = "Olive cardigan and dark trousers"
    result = local.edit_page(root, number, {"revision": page["revision"], "script": edited}, client)
    changed = result["pages"][0]
    assert changed["revision"] == page["revision"] + 1 and changed["dirty"]
    assert changed["panel_count"] == 3 and len(client.workflows) == 1
    assert Path(local.image_path(root, number)).read_bytes() == original_pixels

    local.continue_run("manual", root, no_new_model, client)
    wait_finished(root)
    continued = local.status(root, client)["pages"][0]
    assert continued["panel_count"] == 3 and not continued["dirty"]
    assert continued["revision"] == changed["revision"] and len(client.workflows) == 2
    assert all(actor["outfit"] == "Olive cardigan and dark trousers" for panel in continued["script"]["panels"] for actor in panel["characters"])
    continued_image = Path(local.image_path(root, number))
    before_seeds = [node["inputs"]["seed"] for node in client.workflows[-1].values() if node["class_type"] == "KSampler"]

    local.remake("manual", root, no_new_model, client, scope="page", page=number)
    wait_finished(root)
    remade = local.status(root, client)["pages"][0]
    after_seeds = [node["inputs"]["seed"] for node in client.workflows[-1].values() if node["class_type"] == "KSampler"]
    assert len(client.workflows) == 3 and len(model.calls) == 1
    assert remade["revision"] == changed["revision"] and remade["panel_count"] == 3
    assert before_seeds != after_seeds and len(remade["versions"]) == 3
    assert all(type(version["id"]) is int and version["id"] > 0 for version in remade["versions"])
    assert sum(version["current"] for version in remade["versions"]) == 1
    assert local.image_path(root, number, version=remade["versions"][0]["id"]) == str(original_image)
    assert original_image.read_bytes() == original_pixels and continued_image.is_file()
    assert (root / "state.json").read_bytes() == original_state


def test_dialogue_edit_reletters_existing_art_and_rejects_stale_revision(tmp_path):
    root = make_project(tmp_path / "lettering")
    model = FakeModel(paced_scene(2))
    client = FakeComfy()
    local.start("lettering", root, lambda: model, client, scene_options())
    wait_finished(root)
    before = local.status(root, client)["pages"][0]
    old_image = Path(local.image_path(root, before["number"]))
    original_art = old_image.with_name(old_image.name.replace("_lettered", "")).read_bytes()
    edited = copy.deepcopy(before["script"])
    edited["panels"][0]["dialogue"][0]["text"] = "All right."
    updated = local.edit_page(root, before["number"], {"revision": before["revision"], "script": edited}, client)
    after = updated["pages"][0]
    new_image = Path(local.image_path(root, before["number"]))
    assert after["revision"] == before["revision"] + 1 and after["status"] == "ready" and not after["dirty"]
    assert new_image != old_image and old_image.is_file()
    assert new_image.with_name(new_image.name.replace("_lettered", "")).read_bytes() == original_art
    assert len(client.workflows) == len(model.calls) == 1
    assert len(after["versions"]) == 2 and after["script"]["panels"][0]["dialogue"][0]["text"] == "All right."
    with pytest.raises(local.RevisionConflictError, match="changed"):
        local.edit_page(root, before["number"], {"revision": before["revision"], "script": before["script"]}, client)
    assert local.status(root, client)["pages"][0]["script"] == after["script"]


def test_partial_scene_dialogue_edit_then_continue_only_renders_the_unsaved_page(tmp_path):
    root = make_project(tmp_path / "partial")
    model = SceneModel(paced_scene(2, 3))
    gate = threading.Event()
    client = FakeComfy(gate)
    local.start("partial", root, lambda: model, client, scene_options())
    assert client.queued.wait(3)
    local.pause(root, client)
    gate.set()
    wait_finished(root)
    paused = local.status(root, client)
    assert paused["status"] == "stopped" and paused["scenes_done"] == 0
    assert len(paused["pages"]) == 2 and len(client.workflows) == 1
    assert [page["status"] for page in paused["pages"]] == ["ready", "queued"]
    first = paused["pages"][0]
    revised = copy.deepcopy(first["script"])
    revised["panels"][0]["dialogue"][0]["text"] = "I will read it again."
    saved = local.edit_page(root, first["number"], {"revision": first["revision"], "script": revised}, client)
    edited_first = saved["pages"][0]
    edited_image = Path(local.image_path(root, first["number"]))
    edited_pixels = edited_image.read_bytes()
    assert edited_first["status"] == "ready" and not edited_first["dirty"]
    assert len(client.workflows) == len(model.calls) == 1

    local.continue_run("partial", root, no_new_model, client)
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and result["scenes_done"] == result["scenes_total"] == 1
    assert [page["panel_count"] for page in result["pages"]] == [2, 3]
    assert len(client.workflows) == 2 and len(model.calls) == 1
    assert result["pages"][0]["revision"] == edited_first["revision"]
    assert result["pages"][0]["script"]["panels"][0]["dialogue"][0]["text"] == "I will read it again."
    assert Path(local.image_path(root, first["number"])) == edited_image
    assert edited_image.read_bytes() == edited_pixels


def test_scene_remake_only_targets_selected_source_and_archives_replaced_layout(tmp_path):
    root = make_project(tmp_path / "scenes")
    source_scenes(root, 2)
    original_source = (root / "chapters/chapter_001.md").read_bytes()
    initial_model = SceneModel(paced_scene(1, 2), paced_scene(3))
    client = FakeComfy()
    local.start("scenes", root, lambda: initial_model, client, scene_options())
    wait_finished(root)
    initial = local.status(root, client)
    assert [page["panel_count"] for page in initial["pages"]] == [1, 2, 3]
    replaced = initial["pages"][1]
    unrelated = initial["pages"][2]
    unrelated_image = Path(local.image_path(root, unrelated["number"]))
    unrelated_pixels = unrelated_image.read_bytes()
    remake_model = SceneModel(paced_scene(6))

    local.remake("scenes", root, lambda: remake_model, client, scope="scene", chapter=1, scene=1)
    wait_finished(root)
    final = local.status(root, client)
    assert final["status"] == "ready", final
    assert len(remake_model.calls) == 1 and len(client.workflows) == 4
    assert "SOURCE SCENE 1" in remake_model.calls[0]["prompt"]
    assert [(page["scene"], page["panel_count"]) for page in final["pages"]] == [(1, 6), (2, 3)]
    assert [page["display_number"] for page in final["pages"]] == [1, 2]
    assert final["pages"][1]["number"] == unrelated["number"]
    assert Path(local.image_path(root, unrelated["number"])) == unrelated_image
    assert unrelated_image.read_bytes() == unrelated_pixels
    archived = next(page for page in final["archived_pages"] if page["number"] == replaced["number"])
    assert archived["superseded"] and archived["image_url"] and local.image_path(root, replaced["number"])
    assert len(final["pages"][0]["versions"]) == 2
    assert (root / "chapters/chapter_001.md").read_bytes() == original_source


def test_legacy_fixed_preference_records_resume_without_replanning_or_rendering(tmp_path):
    root = make_project(tmp_path / "legacy")
    client = FakeComfy()
    model = FakeModel(paced_scene(3))
    legacy_options = scene_options() | {"panels_per_page": 4}
    local.start("legacy", root, lambda: model, client, legacy_options)
    wait_finished(root)
    before = local.status(root, client)
    image = Path(local.image_path(root, before["pages"][0]["number"]))
    original_pixels = image.read_bytes()
    run_file = root / "local_manga/run.json"
    stored = json.loads(run_file.read_text())
    for field in ("cursor", "completed_scenes", "operation"):
        stored.pop(field, None)
    for page in stored["pages"]:
        for field in ("revision", "versions", "rendered_revision", "manual_edit"):
            page.pop(field, None)
    stored["status"] = "stopped"
    run_file.write_text(json.dumps(stored))
    settings_file = root / "local_manga/settings.json"
    old_settings = json.loads(settings_file.read_text())
    old_settings.pop("pacing", None)
    old_settings["panels_per_page"] = 4
    settings_file.write_text(json.dumps(old_settings))
    for working in (root / "local_manga/working").glob("*.json"):
        working.unlink()

    legacy_page = local.status(root, client)["pages"][0]
    assert legacy_page["revision"] == 1 and legacy_page["panel_count"] == 3
    assert legacy_page["versions"][0]["id"] == 1
    local.continue_run("legacy", root, no_new_model, client)
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and result["pages"][0]["panel_count"] == 3
    assert result["pages"][0]["revision"] == 1 and len(client.workflows) == len(model.calls) == 1
    assert "panels_per_page" not in result["settings"]
    assert Path(local.image_path(root, result["pages"][0]["number"])) == image
    assert image.read_bytes() == original_pixels
