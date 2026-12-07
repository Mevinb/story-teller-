"""Art style changes affect local images while keeping source and saved storyboards."""
import copy
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from flask import Flask
import pytest

import config
from pipeline import local_manga as local
from pipeline import manga_comfy, story_page_identity
from test_local_manga import FakeComfy, FakeModel, make_project, options, wait_finished
from web import routes_local_manga


def no_model():
    raise AssertionError("Changing art style must reuse the saved storyboard")


def prompt(graph):
    return next(node["inputs"]["prompt"] for node in graph.values()
                if node["class_type"] == "TextEncodeQwenImage21")


def test_legacy_settings_and_hashes_keep_realistic_pages_current(tmp_path):
    root = make_project(tmp_path / "legacy")
    old = local.settings(root)
    old.pop("visual_style")
    local._write(root, "settings.json", old)
    actual = local.settings(root)
    assert actual["visual_style"] == "realistic"
    assert local._render_settings(actual) == local._render_settings(old)
    cast = story_page_identity.read_cast(root)
    chapters = local._chapters(root)
    cartoon = dict(actual, visual_style="cartoon")
    assert local._source_hash(root, chapters, cast, actual) == local._source_hash(root, chapters, cast, old)
    assert local._source_hash(root, chapters, cast, cartoon) == local._source_hash(root, chapters, cast, actual)
    assert local._planner_signature(root, cast, cartoon) == local._planner_signature(root, cast, actual)
    assert local._render_settings(cartoon) != local._render_settings(actual)


@pytest.mark.parametrize("invalid", ["anime", "", None, 1, False, [], {}])
def test_settings_reject_invalid_art_styles_without_persisting(tmp_path, invalid):
    root = make_project(tmp_path / "invalid")
    with pytest.raises(ValueError, match="Cartoon or Realistic"):
        local.settings(root, {"visual_style": invalid})
    assert not (root / "local_manga/settings.json").exists()


@pytest.mark.parametrize("mode", ["realistic", "cartoon"])
def test_style_selects_realistic_or_drawn_qwen_prompts_and_keeps_references(tmp_path, mode):
    root = make_project(tmp_path / mode)
    client = FakeComfy()
    local.start(mode, root, FakeModel, client, dict(options(), visual_style=mode))
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and result["settings"]["visual_style"] == mode
    graph = client.workflows[0]
    text = prompt(graph)
    if mode == "realistic":
        assert "NEW photographic image" in text and "No drawn, cartoon or anime rendering" in text
        assert "translate that character into a real human actor" in text
        encode = next(node["inputs"] for node in graph.values() if node["class_type"] == "TextEncodeQwenImage21")
        assert "drawn face" in encode["negative_prompt"] and "anime" in encode["negative_prompt"]
    else:
        assert "A single manga panel" in text and "cartoon manga illustration" in text
        assert "NEW photographic image" not in text and "No drawn, cartoon or anime rendering" not in text
    assert any(node["class_type"] == "LoadImage" for node in graph.values())
    assert "images.image_1" in next(node["inputs"] for node in graph.values()
                                    if node["class_type"] == "TextEncodeQwenImage21")
    page = result["pages"][0]["script"]
    style = local._style(root, local.settings(root), client.options())
    assert not manga_comfy.missing_requirements(manga_comfy.page_workflow(
        dict(page, number=1), {"Maya": {}}, style, "style-test", {}), client.options())


def test_changing_style_reuses_manual_storyboard_and_preserves_previous_images(tmp_path):
    root = make_project(tmp_path / "manual")
    client = FakeComfy()
    model = FakeModel()
    local.start("manual", root, lambda: model, client, options())
    wait_finished(root)
    page = local.status(root, client)["pages"][0]
    previous = Path(local.image_path(root, page["number"]))
    pixels = previous.read_bytes()
    edit = copy.deepcopy(page["script"])
    edit["panels"][0]["characters"][0]["outfit"] = "Olive cardigan and dark trousers"
    edited = local.edit_page(root, page["number"], {"revision": page["revision"], "script": edit}, client)
    revision = edited["pages"][0]["revision"]
    source = (root / "state.json").read_bytes()
    local.start("manual", root, no_model, client, dict(options(), visual_style="cartoon"))
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and not result["stale"]
    assert len(model.calls) == 1 and len(client.workflows) == 2
    saved = result["pages"][0]
    assert saved["revision"] == revision and not saved["dirty"]
    assert saved["script"]["panels"][0]["characters"][0]["outfit"] == "Olive cardigan and dark trousers"
    assert len(saved["versions"]) == 2 and previous.read_bytes() == pixels
    assert "cartoon manga illustration" in prompt(client.workflows[-1])
    assert (root / "state.json").read_bytes() == source


def test_remake_uses_selected_style_and_keeps_other_saved_options(tmp_path):
    root = make_project(tmp_path / "remake")
    client = FakeComfy()
    local.start("remake", root, FakeModel, client, options())
    wait_finished(root)
    before = local.status(root, client)
    local.remake("remake", root, no_model, client, scope="page", page=1, visual_style="cartoon")
    wait_finished(root)
    after = local.status(root, client)
    assert after["settings"]["visual_style"] == "cartoon"
    assert {key: value for key, value in before["settings"].items() if key != "visual_style"} == {
        key: value for key, value in after["settings"].items() if key != "visual_style"}
    assert "cartoon manga illustration" in prompt(client.workflows[-1])
    assert len(after["pages"][0]["versions"]) == 2
    assert after["pages"][0]["revision"] == before["pages"][0]["revision"]


def test_route_accepts_selected_remake_style_and_rejects_other_remake_settings(tmp_path, monkeypatch):
    root = make_project(tmp_path / "projects/demo")
    monkeypatch.setattr(config, "PROJECTS_DIR", str(root.parent))
    client = FakeComfy()
    monkeypatch.setattr(routes_local_manga, "comfy_client", client)
    made_models = []

    def factory(**kwargs):
        made_models.append(kwargs)
        return FakeModel()

    server = SimpleNamespace(_generation_lock=threading.Lock(), _prompt_jobs=set(), GroqModel=factory)
    server._project_busy = lambda name: any(key[0] == name for key in server._prompt_jobs)
    app = Flask(__name__)
    app.testing = True
    routes_local_manga.register(app, server)
    browser = app.test_client()
    base = "/api/project/demo/local-manga"
    start_settings = {key: value for key, value in options().items() if key != "panels_per_page"}
    assert browser.post(base, json={"settings": start_settings}).status_code == 202
    wait_finished(root)
    saved = json.loads((root / "local_manga/settings.json").read_text())
    for settings in ({"visual_style": "anime"}, {"visual_style": []}, {"steps": 1}):
        response = browser.post(base, json={"action": "remake", "scope": "page", "page": 1, "settings": settings})
        assert response.status_code == 400 and not server._prompt_jobs
        assert json.loads((root / "local_manga/settings.json").read_text()) == saved
    response = browser.post(base, json={"action": "remake", "scope": "page", "page": 1,
                                       "settings": {"visual_style": "cartoon"}})
    assert response.status_code == 202
    wait_finished(root)
    assert not server._prompt_jobs and len(made_models) == 1
    assert browser.get(base).json["settings"]["visual_style"] == "cartoon"
    assert "cartoon manga illustration" in prompt(client.workflows[-1])
