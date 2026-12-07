"""Legacy abstract outfits are repaired without replacing the user's story or saved art."""
import copy
import hashlib
import json
from pathlib import Path

from pipeline import local_manga as local
from pipeline.local_manga_wardrobe import is_generic_outfit
from test_local_manga import FakeComfy, FakeModel, make_project, options, script, wait_finished


def no_model():
    raise AssertionError("A wardrobe repair must reuse the saved source storyboard")


def vague_scene():
    result = script()
    result["wardrobe"]["Maya"] = "unspecified ordinary college attire"
    result["scene_context"]["location"] = "College classroom"
    result["pages"][0]["panels"][0]["characters"][0]["outfit"] = "ordinary college attire"
    return result


def legacy_page(root):
    client = FakeComfy()
    local.start("legacy", root, FakeModel, client, options())
    wait_finished(root)
    state = local._read(root, "run.json", {})
    record = state["pages"][0]
    record["script"]["wardrobe"] = {"Maya": "unspecified ordinary college attire"}
    record["script"]["panels"][0]["characters"][0]["outfit"] = "ordinary college attire"
    record["script"]["context"]["location"] = "College classroom"
    record["script"]["context"]["ending_context"]["wardrobe"] = {"Maya": "ordinary college attire"}
    record["rendered_page_hash"] = local._picture_hash(record["script"])
    local._write(root, "run.json", state)
    working = local._read(root, local._working_path(1, 1), {})
    working["result"] = vague_scene()
    local._write(root, local._working_path(1, 1), working)
    return client, record


def assert_concrete(record):
    actor = record["script"]["panels"][0]["characters"][0]
    assert not is_generic_outfit(actor["outfit"])
    assert "long-sleeved" in actor["outfit"] and "trousers" in actor["outfit"]
    return actor["outfit"]


def test_new_vague_outfits_become_concrete_before_cache_and_qwen_workflow(tmp_path):
    root = make_project(tmp_path / "new")
    before = (root / "state.json").read_bytes()
    original_chapter = (root / "chapters/chapter_001.md").read_bytes()
    model = FakeModel(vague_scene())
    client = FakeComfy()
    local.start("new", root, lambda: model, client, options())
    wait_finished(root)
    result = local._read(root, "run.json", {})
    assert result["status"] == "ready"
    outfit = assert_concrete(result["pages"][0])
    text = next(node["inputs"]["prompt"] for node in client.workflows[0].values()
                if node["class_type"] == "TextEncodeQwenImage21")
    assert outfit in text and "Replace the reference clothing completely" in text
    working = local._read(root, local._working_path(1, 1), {})
    assert working["result"]["pages"][0]["panels"][0]["characters"][0]["outfit"] == outfit
    assert (root / "state.json").read_bytes() == before
    assert (root / "chapters/chapter_001.md").read_bytes() == original_chapter


def test_remake_repairs_legacy_outfit_and_retains_prior_image_and_working_scene(tmp_path):
    root = make_project(tmp_path / "remake")
    client, old_record = legacy_page(root)
    old_file = Path(local.image_path(root, 1))
    original_image = old_file.read_bytes()
    original_state = (root / "state.json").read_bytes()
    status = local.status(root, client)
    assert status["pages"][0]["status"] == "stale" and status["pages"][0]["dirty"]
    local.remake("remake", root, no_model, client, scope="page", page=1)
    wait_finished(root)
    saved = local._read(root, "run.json", {})["pages"][0]
    outfit = assert_concrete(saved)
    assert saved["revision"] == old_record.get("revision", 1) + 1
    assert len(saved["versions"]) == 2 and old_file.read_bytes() == original_image
    working = local._read(root, local._working_path(1, 1), {})
    assert working["result"]["pages"][0]["panels"][0]["characters"][0]["outfit"] == outfit
    assert (root / "state.json").read_bytes() == original_state
    assert not local.status(root, client)["pages"][0]["dirty"]


def test_continue_repairs_a_completed_legacy_scene_without_another_planner_call(tmp_path):
    root = make_project(tmp_path / "continue")
    client, _ = legacy_page(root)
    assert local.status(root, client)["can_continue"]
    local.continue_run("continue", root, no_model, client)
    wait_finished(root)
    result = local._read(root, "run.json", {})
    assert result["status"] == "ready" and len(client.workflows) == 2
    assert_concrete(result["pages"][0])


def test_manual_costumes_are_not_replaced_by_wardrobe_repair(tmp_path):
    root = make_project(tmp_path / "manual")
    client, _ = legacy_page(root)
    page = local.status(root, client)["pages"][0]
    edit = copy.deepcopy(page["script"])
    edit["panels"][0]["characters"][0]["outfit"] = "Red blazer over a white shirt and a black skirt"
    local.edit_page(root, 1, {"revision": page["revision"], "script": edit}, client)
    local.remake("manual", root, no_model, client, scope="page", page=1, visual_style="cartoon")
    wait_finished(root)
    saved = local._read(root, "run.json", {})["pages"][0]
    assert saved["script"]["panels"][0]["characters"][0]["outfit"] == edit["panels"][0]["characters"][0]["outfit"]


def test_generic_reviewed_stage_remains_concrete_in_final_render_context(tmp_path):
    root = make_project(tmp_path / "stage")
    text = local._scenes(dict(local._chapters(root))[1])[0]
    plan = {"scenes": {"1:1": {"source_sha256": hashlib.sha256(text.encode()).hexdigest(), "page_start": 125,
            "page_policies": [{"outfits": {"Maya": "ordinary college attire"}}]}}}
    path = root / "story_pages/wardrobe_plan.json"
    path.write_text(json.dumps(plan))
    client = FakeComfy()
    local.start("stage", root, lambda: FakeModel(vague_scene()), client, options())
    wait_finished(root)
    result = local._read(root, "run.json", {})
    assert result["status"] == "ready", result.get("error")
    outfit = assert_concrete(result["pages"][0])
    assert result["pages"][0]["script"]["context"]["panels"][0]["characters"][0]["outfit"] == outfit
    assert json.loads(path.read_text()) == plan
