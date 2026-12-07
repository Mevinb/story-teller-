import copy
import hashlib
import io
import json
from pathlib import Path
import threading
import time

from PIL import Image
import pytest

from pipeline import local_manga as local
from pipeline import manga, manga_comfy, story_page_identity
from pipeline.story_page_context import build_page_context


def make_project(root, reference=True):
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.json").write_text(json.dumps({"characters": {"Maya": {}}}))
    chapters = root / "chapters"
    chapters.mkdir()
    for number in (1, 2):
        (chapters / f"chapter_{number:03d}.md").write_text(f"# Chapter {number}\n\nMaya reads a letter in the study.")
    if reference:
        path = root / "story_pages/charecters/maya.png"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 12), "navy").save(path)
    return root


def script():
    return {"wardrobe": {"Maya": "White cotton shirt and dark trousers"},
            "scene_context": {"transition": "new_scene", "location": "Study", "time": "Daytime"},
            "continuity": "Maya remains in the study with the letter.",
            "pages": [{"page_turn_hook": "", "panels": [{"size": "large", "shot": "medium", "angle": "eye_level", "focus": "interaction", "wardrobe_stage": 0,
                "setting": "Study", "lighting": "Window light", "description": "Maya reads a letter at the desk.", "extras": "",
                "characters": [{"name": "Maya", "visible_region": "upper_body", "outfit": "White cotton shirt", "coverage": "", "expression": "Thoughtful", "pose": "Seated", "action": "Reading"}],
                "dialogue": [{"speaker": "Maya", "type": "speech", "text": "I understand."}]}]}]}


class FakeModel:
    def __init__(self, value=None):
        self.calls = []
        self.value = value or script()

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        value = copy.deepcopy(self.value)
        return type("Response", (), {"as_json": lambda self: value})()


class FakeComfy:
    def __init__(self, gate=None):
        self.workflows = []
        self.uploads = []
        self.queued = threading.Event()
        self.gate = gate

    def reachable(self):
        return True

    def options(self):
        return {"unets": ["qwen_image_2.1_Q4_K_M.gguf"], "clips": ["qwen3vl_8b_int8_convrot.safetensors"],
                "vaes": ["qwen_image_2.1_vae_bf16.safetensors"], "nodes": ["UnetLoaderGGUF", "TextEncodeQwenImage21"]}

    def upload_image(self, name, data):
        self.uploads.append((name, data))

    def queue_prompt(self, graph):
        self.workflows.append(copy.deepcopy(graph))
        self.queued.set()
        return f"fake-{len(self.workflows)}"

    def history(self, prompt_id):
        if self.gate and not self.gate.is_set():
            return None
        return {"status": {"status_str": "success"}, "outputs": {"save": {"images": [{"filename": "page.png", "type": "output"}]}}}

    def queue_ids(self):
        return {f"fake-{len(self.workflows)}"}, set()

    def fetch(self, image):
        buffer = io.BytesIO()
        Image.new("RGB", (512, 768), (120, 160, 140)).save(buffer, "PNG")
        return buffer.getvalue()


def options(chapter=1):
    return {"groq_model": "test-model", "start_chapter": chapter, "end_chapter": chapter,
            "panels_per_page": 1, "steps": 4, "width": 512, "height": 768}


def wait_finished(root):
    deadline = time.monotonic() + 8
    while str(root.resolve()) in local._RUNNING and time.monotonic() < deadline:
        time.sleep(.02)
    assert str(root.resolve()) not in local._RUNNING


def test_complete_local_source_workflow_cache_resume_and_cross_range_gallery(tmp_path):
    root = make_project(tmp_path / "project")
    original = (root / "state.json").read_bytes()
    model = FakeModel(); client = FakeComfy()
    local.start("project", root, lambda: model, client, options())
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready", result
    assert result["pages"][0]["image_url"] and result["pages_done"] == 1
    assert "ORIGINAL SOURCE SCENE DATA" in model.calls[0]["prompt"]
    assert "source-faithful" in model.calls[0]["system"] and len(model.calls) == 1
    graph = client.workflows[0]
    kinds = {node["class_type"] for node in graph.values()}
    assert {"UnetLoaderGGUF", "TextEncodeQwenImage21", "LoadImage"} <= kinds
    assert "LoraLoader" not in kinds
    prompt = next(node["inputs"] for node in graph.values() if node["class_type"] == "TextEncodeQwenImage21")
    assert "NEW photographic" in prompt["prompt"] and "images.image_1" in prompt
    assert client.uploads[0][1] == (root / "story_pages/charecters/maya.png").read_bytes()
    image = Path(local.image_path(root, 1))
    assert (root / "manga_pages" / "1.png").read_bytes() == image.read_bytes()
    with Image.open(image) as png:
        assert png.size == (512, 768) and (0, 0, 0) in png.getdata()
    local.start("project", root, lambda: (_ for _ in ()).throw(AssertionError("cached scene must not invoke model")), client, options())
    wait_finished(root)
    assert len(client.workflows) == 1
    local.start("project", root, lambda: FakeModel(), client, options(2))
    wait_finished(root)
    result = local.status(root, client)
    assert [(row["number"], row["chapter"], row["status"]) for row in result["pages"]] == [(1, 1, "ready"), (2, 2, "ready")]
    assert local.image_path(root, 1) == str(image)
    assert (root / "state.json").read_bytes() == original
    assert not (root / "manga").exists()


def test_missing_reference_or_unsuitable_model_output_never_queues_an_image(tmp_path):
    missing = make_project(tmp_path / "missing", reference=False)
    client = FakeComfy()
    local.start("missing", missing, FakeModel, client, options())
    wait_finished(missing)
    result = local.status(missing, client)
    assert result["status"] == "failed" and "Maya" in result["error"]
    assert not client.workflows
    unsafe = make_project(tmp_path / "unsafe")
    value = script(); value["pages"][0]["panels"][0]["description"] = "A nude person."
    model = FakeModel(value)
    local.start("unsafe", unsafe, lambda: model, client, options())
    wait_finished(unsafe)
    assert local.status(unsafe, client)["status"] == "failed"
    assert len(model.calls) == 3 and not client.workflows


def test_stop_returns_full_state_and_resume_adopts_completed_comfy_job(tmp_path):
    root = make_project(tmp_path / "project")
    gate = threading.Event(); client = FakeComfy(gate)
    local.start("project", root, FakeModel, client, options())
    assert client.queued.wait(3)
    stopped = local.stop(root, client)
    assert stopped["status"] == "stopping" and {"settings", "pages", "chapters", "comfy"} <= stopped.keys()
    gate.set(); wait_finished(root)
    assert local.status(root, client)["status"] == "stopped"
    record = json.loads((root / "local_manga/run.json").read_text())
    Path(local.image_path(root, 1)).unlink()
    record["status"] = "running"; record["pages"][0]["status"] = "rendering"
    (root / "local_manga/run.json").write_text(json.dumps(record))
    assert local.status(root, client)["status"] == "stopped"
    local.start("project", root, lambda: (_ for _ in ()).throw(AssertionError("reuse storyboard")), client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready"
    assert len(client.workflows) == 1 and local.image_path(root, 1)


def test_source_coordinates_and_reviewed_costume_stages_are_layout_independent(tmp_path):
    root = make_project(tmp_path / "project")
    long = "Maya " + "word " * 4500
    chunks = local._scenes(long)
    assert len(chunks) == 3 and all(len(chunk) <= 9000 for chunk in chunks)
    source = "Maya takes off her coat and continues reading in a white shirt."
    plan = {"scenes": {"1:1": {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "page_start": 125,
        "prompt_note": "The coat is removed, then the shirt remains.", "page_policies": [
            {"outfits": {"Maya": "Blue coat"}, "changes": [{"panel": 1, "name": "Maya", "outfit": "Blue coat", "verified": True},
             {"panel": 4, "name": "Maya", "outfit": "White shirt", "verified": True}]}]}}}
    (root / "story_pages/wardrobe_plan.json").write_text(json.dumps(plan))
    facts = local._wardrobe_note(root, 1, 1, source)
    assert facts["stages"] == [{"Maya": "Blue coat"}, {"Maya": "White shirt"}]
    raw = script(); raw["wardrobe"] = {"Maya": "Blue coat"}
    first_panel = raw["pages"][0]["panels"][0]
    raw["pages"][0]["panels"] = [copy.deepcopy(first_panel), copy.deepcopy(first_panel)]
    for stage, panel in enumerate(raw["pages"][0]["panels"]):
        panel["wardrobe_stage"] = stage
        panel["characters"][0]["outfit"] = "Blue coat"
    cast = story_page_identity.read_cast(root)
    binding = story_page_identity.build_context(root, 1, 0, source, source, cast)
    result = local._validate(raw, cast, binding, facts, source)
    policies = local._local_policies(root, 1, 1, source, result, [1], None)
    context = build_page_context(dict(result["pages"][0], number=1, chapter=1, scene=1, wardrobe=result["wardrobe"]), wardrobe_policy=policies[0])
    assert context["panels"][0]["characters"][0]["outfit"] == "Blue coat"
    assert context["panels"][1]["characters"][0]["outfit"] == "White shirt"
    assert context["ending_context"]["wardrobe"]["Maya"] == "White shirt"
    face = script(); face["pages"][0]["panels"][0]["characters"][0].update(visible_region="face", outfit="Reference costume")
    cleaned = local._validate(face, cast, binding)
    style = local._style(root, local.settings(root, options()))
    graph = manga_comfy.page_workflow(dict(cleaned["pages"][0], number=1, wardrobe=cleaned["wardrobe"]), cast, style, "test", {"Maya": "maya.png"})
    positive = next(node["inputs"]["prompt"] for node in graph.values() if node["class_type"] == "TextEncodeQwenImage21")
    assert "Reference costume" not in positive and "scene outfit is" not in positive


def test_resume_requeues_failed_comfy_history_instead_of_adopting_the_error(tmp_path):
    class FailedFirstComfy(FakeComfy):
        def history(self, prompt_id):
            if prompt_id == "fake-1":
                return {"status": {"status_str": "error"}, "outputs": {}}
            return super().history(prompt_id)

        def queue_ids(self):
            return set(), set()

    root = make_project(tmp_path / "project")
    client = FailedFirstComfy()
    local.start("project", root, FakeModel, client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "failed"
    assert len(client.workflows) == 1
    local.start("project", root, lambda: (_ for _ in ()).throw(AssertionError("reuse storyboard")), client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready"
    assert len(client.workflows) == 2 and local.image_path(root, 1)


def test_render_adopts_an_inflight_prompt_without_uploading_or_queuing_again(tmp_path):
    class InflightComfy(FakeComfy):
        def __init__(self):
            super().__init__()
            self.workflows = [{"existing": {}}]
            self.lookups = 0

        def history(self, prompt_id):
            self.lookups += 1
            return None if self.lookups == 1 else super().history(prompt_id)

    root = make_project(tmp_path / "project")
    client = InflightComfy()
    cast = story_page_identity.read_cast(root)
    style = local._style(root, local.settings(root, options()), client.options())
    page = dict(script()["pages"][0], number=1, chapter=1, scene=1, wardrobe=script()["wardrobe"])
    reference_hash = local._hash(local._refs(root, page))
    fingerprint = local._hash([local.VERSION, page, reference_hash, style])[:16]
    record = {"number": 1, "prompt_id": "fake-1", "fingerprint": fingerprint, "references_hash": reference_hash}
    local._render("project", root, record, page, cast, style, client, {"status": "running", "pages": [record]})
    assert record["status"] == "ready" and record["prompt_id"] == "fake-1"
    assert len(client.workflows) == 1 and client.uploads == []


def test_local_txt_scene_uses_source_hashed_young_child_reference_stage(tmp_path):
    root = make_project(tmp_path / "project", reference=False)
    source = "# Chapter 1\n\nSara reads a letter in the study."
    (root / "state.json").write_text(json.dumps({"characters": {"Sara": {}}}))
    (root / "chapters/chapter_001.md").unlink()
    (root / "chapters/chapter_001.txt").write_text(source)
    chunk = local._scenes(source)[0]
    folder = root / "story_pages/charecters"
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 12), "navy").save(folder / "sara_4.png")
    Image.new("RGB", (8, 12), "red").save(folder / "sara_18.png")
    Image.new("RGB", (8, 12), "green").save(folder / "sara_young_child.png")
    mapping = {"scenes": {"1:1": {"source_sha256": hashlib.sha256(chunk.encode()).hexdigest(),
                "present": ["Sara"], "character_stages": {"Sara": "young_child"}}}}
    (folder.parent / "identity_map.json").write_text(json.dumps(mapping))
    value = script()
    value["wardrobe"] = {"Sara": "Blue cotton shirt and grey trousers"}
    actor = value["pages"][0]["panels"][0]["characters"][0]
    actor.update(name="Sara", outfit="Blue cotton shirt")
    panel = value["pages"][0]["panels"][0]
    panel["description"] = "Sara reads a letter at the desk."
    panel["dialogue"][0]["speaker"] = "Sara"
    value["continuity"] = "Sara remains in the study with the letter."
    client = FakeComfy()
    local.start("project", root, lambda: FakeModel(value), client, options())
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready", result
    assert client.uploads[0][1] == (folder / "sara_young_child.png").read_bytes()
    stored = json.loads((root / "local_manga/run.json").read_text())
    assert stored["pages"][0]["script"]["character_stages"] == {"Sara": "young_child"}
    assert not (folder / "characters.json").exists()


def test_wardrobe_prose_rewrite_is_retried_before_caching_and_survives_resume(tmp_path):
    root = make_project(tmp_path / "project")
    source = "Maya adjusts her white shirt collar before reading the letter."
    (root / "chapters/chapter_001.md").write_text("# Chapter 1\n\n" + source)
    plan = {"scenes": {"1:1": {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "page_start": 125,
        "page_policies": [{"outfits": {"Maya": "White cotton shirt"}, "changes": []}]}}}
    (root / "story_pages/wardrobe_plan.json").write_text(json.dumps(plan))
    bad = script()
    bad["wardrobe"] = {"Maya": "Blue coat"}
    bad["pages"][0]["panels"][0]["characters"][0]["outfit"] = "Blue coat"
    bad["pages"][0]["panels"][0]["description"] = "Maya adjusts the blue coat collar."
    good = script()
    good["wardrobe"] = {"Maya": "White cotton shirt"}
    good["pages"][0]["panels"][0]["description"] = "Maya adjusts her white shirt collar before reading the letter."

    class Drafts(FakeModel):
        def generate(self, **kwargs):
            self.value = bad if not self.calls else good
            return super().generate(**kwargs)

    # Reproduce a schema-valid draft saved by the old worker before wardrobe
    # reconciliation. Resume must reject that cache, rather than fail on it
    # forever without giving the planner another attempt.
    cast = story_page_identity.read_cast(root, local._chapters(root))
    key = local._hash([local.VERSION, 1, 0, source, cast, options()["groq_model"], options()["panels_per_page"], {},
                       story_page_identity.cache_signature(root), local.story_page_wardrobe.cache_signature(root)])
    local._write(root, f"scenes/{key}.json", bad)
    model = Drafts(); client = FakeComfy()
    local.start("project", root, lambda: model, client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready"
    assert len(model.calls) == 2 and len(client.workflows) == 1
    cached = list((root / "local_manga/scenes").glob("*.json"))
    assert len(cached) == 1 and "blue coat" not in cached[0].read_text().casefold()
    local.start("project", root, lambda: (_ for _ in ()).throw(AssertionError("reuse corrected storyboard")), client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready" and len(client.workflows) == 1


def test_cross_range_generation_does_not_inherit_a_changed_predecessor(tmp_path):
    root = make_project(tmp_path / "project")
    client = FakeComfy()
    local.start("project", root, FakeModel, client, options())
    wait_finished(root)
    original_image = Path(local.image_path(root, 1))
    original_pixels = original_image.read_bytes()
    (root / "chapters/chapter_001.md").write_text("# Chapter 1\n\nMaya changes into a green coat and leaves the study.")
    model = FakeModel()
    local.start("project", root, lambda: model, client, options(2))
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready", result
    end_state = json.loads(model.calls[0]["prompt"].split("PREVIOUS END STATE: ", 1)[1].split("\nORIGINAL SOURCE", 1)[0])
    assert end_state == {}
    assert [(row["chapter"], row["status"]) for row in result["pages"]] == [(1, "stale"), (2, "ready")]
    assert Path(local.image_path(root, 1)).read_bytes() == original_pixels


@pytest.mark.parametrize("field,placeholder", [
    ("description", "visible photograph only"), ("pose", "visible posture"),
    ("action", "visible ordinary action"), ("dialogue", "short source-faithful line"),
])
def test_visible_panel_fields_cannot_echo_schema_instructions(tmp_path, field, placeholder):
    root = make_project(tmp_path / "project")
    value = script(); panel = value["pages"][0]["panels"][0]
    if field == "description":
        panel[field] = placeholder
    elif field == "dialogue":
        panel["dialogue"][0]["text"] = placeholder
    else:
        panel["characters"][0][field] = placeholder
    cast = story_page_identity.read_cast(root)
    source = local._scenes((root / "chapters/chapter_001.md").read_text())[0]
    binding = story_page_identity.build_context(root, 1, 0, source, source, cast)
    with pytest.raises(ValueError, match="placeholder"):
        local._validate(value, cast, binding, source_text=source)


def test_placeholder_description_cache_is_replanned_then_reused(tmp_path):
    root = make_project(tmp_path / "project")
    source = local._scenes((root / "chapters/chapter_001.md").read_text())[0]
    bad = script(); bad["pages"][0]["panels"][0]["description"] = "visible photograph only"
    good = script()
    good["pages"][0]["panels"][0]["description"] = "Maya reads a letter at the study desk beside the window."
    good["pages"][0]["panels"][0]["lighting"] = "practical light"
    good["scene_context"]["time"] = "not specified"

    class Drafts(FakeModel):
        def generate(self, **kwargs):
            self.value = bad if not self.calls else good
            return super().generate(**kwargs)

    cast = story_page_identity.read_cast(root, local._chapters(root))
    key = local._hash([local.VERSION, 1, 0, source, cast, options()["groq_model"], options()["panels_per_page"], {},
                       story_page_identity.cache_signature(root), local.story_page_wardrobe.cache_signature(root)])
    local._write(root, f"scenes/{key}.json", bad)
    model = Drafts(); client = FakeComfy()
    local.start("project", root, lambda: model, client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready"
    assert len(model.calls) == 2 and len(client.workflows) == 1
    cached = json.loads((root / f"local_manga/scenes/{key}.json").read_text())
    assert cached["pages"][0]["panels"][0]["description"] == good["pages"][0]["panels"][0]["description"]
    assert cached["pages"][0]["panels"][0]["lighting"] == "practical light"
    assert cached["scene_context"]["time"] == "not specified"
    local.start("project", root, lambda: (_ for _ in ()).throw(AssertionError("reuse concrete storyboard")), client, options())
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready" and len(client.workflows) == 1


def test_continue_requires_an_existing_checkpoint(tmp_path):
    root = make_project(tmp_path / "project")
    client = FakeComfy()
    with pytest.raises(ValueError, match="Start a Local manga run"):
        local.continue_run("project", root, FakeModel, client)
    assert client.workflows == [] and not (root / "local_manga/run.json").exists()


def test_pending_image_retry_preserves_nonce_and_parent_generation_cursor(tmp_path):
    class RetryClient(FakeComfy):
        def history(self, prompt_id):
            if prompt_id == "fake-2":
                return {"status": {"status_str": "error"}, "outputs": {}}
            return super().history(prompt_id)

        def queue_ids(self):
            return set(), set()

    root = make_project(tmp_path / "project")
    gate = threading.Event(); client = RetryClient(gate)
    model = FakeModel()
    run_options = dict(options(), end_chapter=2)
    local.start("project", root, lambda: model, client, run_options)
    assert client.queued.wait(3)
    local.pause(root, client); gate.set(); wait_finished(root)
    paused = local.status(root, client)
    assert paused["scenes_done"] == 1 and paused["scenes_total"] == 2
    old_file = local.image_path(root, 1)
    forbid = lambda: (_ for _ in ()).throw(AssertionError("Image remake must not invoke Groq"))
    local.remake("project", root, forbid, client, scope="page", page=1)
    wait_finished(root)
    failed = json.loads((root / "local_manga/run.json").read_text())
    nonce = failed["pages"][0]["render_nonce"]
    assert failed["status"] == "failed" and local.image_path(root, 1) == old_file
    local.continue_run("project", root, forbid, client)
    wait_finished(root)
    saved = json.loads((root / "local_manga/run.json").read_text())
    result = local.status(root, client)
    assert saved["pages"][0]["render_nonce"] == nonce
    assert result["status"] == "stopped" and result["can_continue"]
    assert result["scenes_done"] == 1 and result["scenes_total"] == 2 and len(client.workflows) == 3
    next_model = FakeModel()
    local.continue_run("project", root, lambda: next_model, client)
    wait_finished(root)
    assert local.status(root, client)["status"] == "ready"
    assert len(next_model.calls) == 1 and len(client.workflows) == 4


def test_pending_scene_continue_uses_saved_plan_outside_the_parent_range(tmp_path):
    root = make_project(tmp_path / "project")
    client = FakeComfy()
    local.start("project", root, FakeModel, client, options())
    wait_finished(root)

    class PauseAfterPlanning(FakeModel):
        def generate(self, **kwargs):
            response = super().generate(**kwargs)
            local.pause(root, client)
            return response

    model = PauseAfterPlanning()
    local.remake("project", root, lambda: model, client, scope="scene", chapter=2, scene=1)
    wait_finished(root)
    paused = local.status(root, client)
    assert paused["status"] == "stopped" and len(model.calls) == 1
    assert any(page["chapter"] == 2 and page["status"] == "queued" for page in paused["pages"])
    assert len(client.workflows) == 1
    local.continue_run("project", root, lambda: (_ for _ in ()).throw(AssertionError("Resume the saved scene plan")), client)
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and len(client.workflows) == 2
    assert result["settings"]["start_chapter"] == result["settings"]["end_chapter"] == 1
    assert result["scenes_done"] == result["scenes_total"] == 1
    assert [(page["chapter"], page["status"]) for page in result["pages"]] == [(1, "ready"), (2, "ready")]


def test_corrupt_unlettered_image_does_not_half_commit_a_dialogue_edit(tmp_path):
    root = make_project(tmp_path / "project")
    client = FakeComfy()
    local.start("project", root, FakeModel, client, options())
    wait_finished(root)
    original = Path(local.image_path(root, 1)); pixels = original.read_bytes()
    original.with_name(original.name.replace("_lettered", "")).write_bytes(b"broken image")
    page = local.status(root, client)["pages"][0]
    edited = copy.deepcopy(page["script"])
    edited["panels"][0]["dialogue"][0]["text"] = "I will read it again."
    result = local.edit_page(root, 1, {"revision": page["revision"], "script": edited}, client)
    saved = result["pages"][0]
    assert saved["revision"] == page["revision"] + 1 and saved["dirty"]
    assert "unlettered" in saved["error"] and saved["script"] == edited
    assert original.read_bytes() == pixels and len(client.workflows) == 1
    working = json.loads((root / "local_manga/working/chapter_001_scene_001.json").read_text())
    assert working["result"]["pages"][0]["panels"][0]["dialogue"][0]["text"] == "I will read it again."


def test_failed_stale_rerender_with_last_good_preview_is_not_marked_complete(tmp_path):
    class FailSecond(FakeComfy):
        def history(self, prompt_id):
            if prompt_id == "fake-2":
                return {"status": {"status_str": "error"}, "outputs": {}}
            return super().history(prompt_id)

        def queue_ids(self):
            return set(), set()

    root = make_project(tmp_path / "project")
    client = FailSecond()
    local.start("project", root, FakeModel, client, options())
    wait_finished(root)
    original = local.image_path(root, 1)
    forbid = lambda: (_ for _ in ()).throw(AssertionError("Reuse the existing source storyboard"))
    local.start("project", root, forbid, client, dict(options(), steps=5))
    wait_finished(root)
    failed = local.status(root, client)
    assert failed["status"] == "failed" and local.image_path(root, 1) == original
    local.continue_run("project", root, forbid, client)
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and result["scenes_done"] == 1
    assert len(client.workflows) == 3 and local.image_path(root, 1) != original


def test_out_of_range_edits_require_explicit_remake_instead_of_looping_continue(tmp_path):
    root = make_project(tmp_path / "project")
    first = script(); first["pages"].append(copy.deepcopy(first["pages"][0]))
    client = FakeComfy()
    local.start("project", root, lambda: FakeModel(first), client, options())
    wait_finished(root)
    local.start("project", root, FakeModel, client, options(2))
    wait_finished(root)
    before = local.status(root, client)
    chapter_two_image = local.image_path(root, 3)
    for number in (1, 2):
        page = next(row for row in local.status(root, client)["pages"] if row["number"] == number)
        changed = copy.deepcopy(page["script"])
        changed["panels"][0]["description"] = "Maya reads the letter beside the study window."
        local.edit_page(root, number, {"revision": page["revision"], "script": changed}, client)
    edited = local.status(root, client)
    assert edited["settings"]["start_chapter"] == edited["settings"]["end_chapter"] == 2
    assert edited["scenes_done"] == before["scenes_done"] == edited["scenes_total"] == 1
    assert not edited["can_continue"]
    forbid = lambda: (_ for _ in ()).throw(AssertionError("No Groq request is needed"))
    with pytest.raises(ValueError, match="No unfinished work"):
        local.continue_run("project", root, forbid, client)
    assert len(client.workflows) == 3
    old_first = local.image_path(root, 1)
    local.remake("project", root, forbid, client, scope="page", page=1)
    wait_finished(root)
    remade = local.status(root, client)
    assert remade["status"] == "ready" and not remade["can_continue"]
    assert local.image_path(root, 1) != old_first and local.image_path(root, 3) == chapter_two_image
    assert next(row for row in remade["pages"] if row["number"] == 2)["dirty"]
    assert remade["scenes_done"] == remade["scenes_total"] == 1 and len(client.workflows) == 4
