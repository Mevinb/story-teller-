"""Local Manga routing is isolated from prose settings and external image APIs."""
from copy import deepcopy
import sys
import threading
from types import SimpleNamespace

from flask import Flask
from PIL import Image
import pytest

import config
from pipeline import comfy_client
from web import routes_local_manga


class RevisionConflictError(ValueError):
    pass


class Core:
    RevisionConflictError = RevisionConflictError

    def __init__(self):
        self.state = {"status": "idle", "message": "Ready", "error": "", "pages": [],
                      "settings": {"groq_model": "saved/project-groq", "start_chapter": 1, "end_chapter": 1,
                                   "panels_per_page": 4, "steps": 12, "width": 1024, "height": 1536},
                      "comfy": {"reachable": True, "models_ready": True, "missing": [], "url": "http://127.0.0.1:8188"}}
        self.status_calls = []
        self.start_calls = []
        self.stop_calls = []
        self.pause_calls = []
        self.continue_calls = []
        self.remake_calls = []
        self.edit_calls = []
        self.image_calls = []
        self.finished = None
        self.failure = None
        self.path = None
        self.version_paths = {}

    def status(self, directory, client=None):
        self.status_calls.append((directory, client))
        return deepcopy(self.state)

    def start(self, project, directory, model_factory, client, options=None, finished=None):
        if self.failure:
            raise self.failure
        for key in ("start_chapter", "end_chapter", "steps", "width", "height"):
            if type(options[key]) is not int or options[key] < 1:
                raise ValueError("Choose positive integer Local Manga settings.")
        if options["end_chapter"] < options["start_chapter"]:
            raise ValueError("End chapter cannot precede the start chapter.")
        self.start_calls.append((project, directory, model_factory(), client, deepcopy(options)))
        self.finished = finished
        self.state.update(status="running", settings=deepcopy(options))
        return deepcopy(self.state)

    def stop(self, directory, client=None):
        self.stop_calls.append(directory)
        self.state["status"] = "stopping"
        return deepcopy(self.state)

    def pause(self, directory, client=None):
        self.pause_calls.append((directory, client))
        self.state["status"] = "stopping"
        return deepcopy(self.state)

    def continue_run(self, project, directory, model_factory, client, finished=None):
        if self.failure:
            raise self.failure
        self.continue_calls.append((project, directory, model_factory(), client))
        self.finished = finished
        self.state["status"] = "running"
        return deepcopy(self.state)

    def remake(self, project, directory, model_factory, client, scope="page", page=None, chapter=None, scene=None, finished=None):
        if self.failure:
            raise self.failure
        if scope == "scene":
            model_factory()
        self.remake_calls.append((project, directory, client, {"scope": scope, "page": page, "chapter": chapter, "scene": scene}))
        self.finished = finished
        self.state["status"] = "running"
        return deepcopy(self.state)

    def edit_page(self, directory, number, data, client=None):
        if self.failure:
            raise self.failure
        page = next((page for page in self.state["pages"] if page["number"] == number), None)
        if page is None:
            raise LookupError("Page not found")
        if data["revision"] != page.get("revision", 1):
            raise RevisionConflictError("This page changed. Refresh before saving your edit.")
        self.edit_calls.append((directory, number, deepcopy(data), client))
        page.update(script=deepcopy(data["script"]), revision=page.get("revision", 1) + 1, dirty=True,
                    prompt="Edited: " + data["script"]["panels"][0].get("description", ""))
        return deepcopy(self.state)

    def image_path(self, directory, number, version=None):
        self.image_calls.append((directory, number, version))
        return self.path if version is None else self.version_paths.get(version)


@pytest.fixture
def client(tmp_path, monkeypatch):
    import pipeline
    root = tmp_path / "projects"
    root.mkdir()
    project = root / "demo"
    project.mkdir()
    (project / "state.json").write_text('{"metadata":{"title":"Test"},"characters":{}}')
    monkeypatch.setattr(config, "PROJECTS_DIR", str(root))
    core = Core()
    monkeypatch.setitem(sys.modules, "pipeline.local_manga", core)
    monkeypatch.setattr(pipeline, "local_manga", core, raising=False)
    models = []
    def groq(**kwargs):
        models.append(kwargs["model"])
        return SimpleNamespace(model=kwargs["model"])
    server = SimpleNamespace(_generation_lock=threading.Lock(), _prompt_jobs=set(),
                             GroqModel=groq, _selected_backend="local", busy=set())
    server._project_busy = lambda name: name in server.busy or any(key[0] == name for key in server._prompt_jobs)
    server.PipelineOrchestrator = lambda *args, **kwargs: pytest.fail("Local Manga must never initialize the global prose pipeline")
    server._current_pipeline_kwargs = lambda: pytest.fail("Local Manga must never select the global prose backend")
    app = Flask(__name__)
    app.testing = True
    routes_local_manga.register(app, server)
    return app.test_client(), core, server, project, models


def test_get_and_start_use_saved_groq_and_local_comfy_without_changing_prose(client, monkeypatch):
    browser, core, server, project, models = client
    before = (project / "state.json").read_bytes()
    old_backend = config.USE_CLOUD_MODEL
    old_model = config.GROQ_MODEL
    assert browser.get("/api/project/demo/local-manga").json["status"] == "idle"
    assert core.status_calls[-1] == (str(project), comfy_client) and not models
    response = browser.post("/api/project/demo/local-manga", json={"action": "start"})
    assert response.status_code == 202 and response.json["status"] == "running"
    assert models == ["saved/project-groq"]
    call = core.start_calls[0]
    assert call[0:2] == ("demo", str(project)) and call[3] is comfy_client
    assert call[4]["start_chapter"] == call[4]["end_chapter"] == 1
    assert ("demo", "local-manga") in server._prompt_jobs
    assert server._selected_backend == "local" and config.USE_CLOUD_MODEL == old_backend and config.GROQ_MODEL == old_model
    assert (project / "state.json").read_bytes() == before and not (project / ".env").exists()
    core.finished()
    assert not server._prompt_jobs


def test_requested_groq_and_chapter_range_are_local_only(client):
    browser, core, server, _, models = client
    response = browser.post("/api/project/demo/local-manga", json={"settings": {
        "groq_model": "openai/gpt-oss-20b", "start_chapter": 2, "end_chapter": 4, "steps": 8}})
    assert response.status_code == 202 and models == ["openai/gpt-oss-20b"]
    assert core.start_calls[0][4]["width"] == 1024 and core.start_calls[0][4]["steps"] == 8
    assert core.start_calls[0][4]["start_chapter"] == 2 and core.start_calls[0][4]["end_chapter"] == 4
    core.finished()
    assert not server._prompt_jobs


def test_legacy_fixed_panel_preference_is_ignored_without_replacing_scene_pacing(client):
    browser, core, _, _, _ = client
    response = browser.post("/api/project/demo/local-manga", json={"action": "start", "settings": {"panels_per_page": "legacy preference"}})
    assert response.status_code == 202
    assert "panels_per_page" not in core.start_calls[0][4]
    core.finished()


def test_pause_preserves_gallery_and_continue_uses_saved_settings_without_starting_fresh(client):
    browser, core, server, project, models = client
    core.state.update(status="running", can_continue=True, cursor={"chapter": 2, "scene": 3, "page": 7})
    core.state["pages"] = [{"number": 7, "chapter": 2, "scene": 3, "status": "ready", "image_url": "/saved.png"}]
    saved_settings = deepcopy(core.state["settings"])
    server._prompt_jobs.add(("demo", "local-manga"))
    response = browser.post("/api/project/demo/local-manga", json={"action": "pause"})
    assert response.status_code == 200 and response.json["status"] == "stopping"
    assert response.json["pages"] == core.state["pages"] and response.json["settings"] == saved_settings
    assert response.json["cursor"]["page"] == 7 and core.pause_calls == [(str(project), comfy_client)]
    server._prompt_jobs.clear()
    core.state["status"] = "stopped"
    response = browser.post("/api/project/demo/local-manga", json={"action": "continue"})
    assert response.status_code == 202 and response.json["pages"] == core.state["pages"]
    assert response.json["settings"] == saved_settings and not core.start_calls
    assert core.continue_calls[0][0:2] == ("demo", str(project)) and models == [saved_settings["groq_model"]]
    core.finished()
    assert not server._prompt_jobs


def test_remake_image_and_scene_have_separate_scopes_and_keep_existing_images(client):
    browser, core, server, project, models = client
    core.state["pages"] = [{"number": 4, "chapter": 2, "scene": 1, "status": "ready", "image_url": "/previous.png", "versions": [{"id": 1}]}]
    previous = deepcopy(core.state["pages"])
    response = browser.post("/api/project/demo/local-manga", json={"action": "remake", "scope": "page", "page": 4})
    assert response.status_code == 202 and response.json["pages"] == previous
    assert core.remake_calls[-1][3] == {"scope": "page", "page": 4, "chapter": None, "scene": None}
    assert not models and not core.start_calls
    core.finished()
    response = browser.post("/api/project/demo/local-manga", json={"action": "remake", "scope": "scene", "chapter": 2, "scene": 1})
    assert response.status_code == 202 and response.json["pages"] == previous
    assert core.remake_calls[-1][3] == {"scope": "scene", "page": None, "chapter": 2, "scene": 1}
    assert models == [core.state["settings"]["groq_model"]]
    core.finished()
    core.failure = ValueError("Remake could not start; previous image is kept.")
    response = browser.post("/api/project/demo/local-manga", json={"action": "remake", "scope": "page", "page": 4})
    assert response.status_code == 400 and core.state["pages"] == previous and not server._prompt_jobs


@pytest.mark.parametrize("payload", [
    {"action": []}, {"action": "continue", "settings": {"steps": 8}}, {"action": "pause", "settings": {}},
    {"action": "remake"}, {"action": "remake", "scope": "all"},
    {"action": "remake", "scope": "page", "page": True}, {"action": "remake", "scope": "page", "page": 0},
    {"action": "remake", "scope": "page", "page": 1, "scene": 2},
    {"action": "remake", "scope": "scene", "chapter": 1, "scene": False},
    {"action": "remake", "scope": "scene", "chapter": 1},
])
def test_invalid_lifecycle_requests_never_schedule_work(client, payload):
    browser, core, server, _, models = client
    assert browser.post("/api/project/demo/local-manga", json=payload).status_code == 400
    assert not models and not core.start_calls and not core.continue_calls and not core.remake_calls
    assert not core.pause_calls and not server._prompt_jobs


def test_other_project_work_blocks_mutating_lifecycle_and_edit_actions(client):
    browser, core, server, _, models = client
    server.busy.add("demo")
    for payload in ({"action": "continue"}, {"action": "pause"}, {"action": "stop"},
                    {"action": "remake", "scope": "page", "page": 1}):
        assert browser.post("/api/project/demo/local-manga", json=payload).status_code == 409
    response = browser.patch("/api/project/demo/local-manga/pages/1", json={"revision": 1, "script": {"panels": [{"description": "A quiet room."}]}})
    assert response.status_code == 409
    assert not models and not core.continue_calls and not core.remake_calls and not core.edit_calls
    assert not core.pause_calls and not core.stop_calls and not server._prompt_jobs


def test_pausing_an_idle_run_reserves_and_releases_the_project_on_failure(client):
    browser, core, server, _, models = client
    def cannot_pause(directory, client=None):
        assert ("demo", "local-manga") in server._prompt_jobs
        raise ValueError("This page is still being saved; wait, then pause again.")
    core.pause = cannot_pause
    response = browser.post("/api/project/demo/local-manga", json={"action": "pause"})
    assert response.status_code == 400 and "wait" in response.json["error"]
    assert not server._prompt_jobs and not models


def test_edit_revision_conflict_keeps_saved_image_and_exports_the_current_script(client):
    browser, core, server, project, models = client
    core.state["pages"] = [{"number": 1, "chapter": 1, "scene": 1, "status": "ready", "image_url": "/saved.png", "revision": 2}]
    script = {"page_turn_hook": "The room goes quiet.", "panels": [{"description": "Maya closes the letter."}]}
    response = browser.patch("/api/project/demo/local-manga/pages/1", json={"revision": 2, "script": script})
    assert response.status_code == 200
    page = response.json["pages"][0]
    assert page["revision"] == 3 and page["script"] == script and page["dirty"] and page["image_url"] == "/saved.png"
    assert core.edit_calls == [(str(project), 1, {"revision": 2, "script": script}, comfy_client)]
    response = browser.patch("/api/project/demo/local-manga/pages/1", json={"revision": 2, "script": {"panels": [{"description": "A stale competing edit."}]}})
    assert response.status_code == 409 and "Refresh" in response.json["error"]
    assert core.state["pages"][0]["script"] == script and not server._prompt_jobs and not models
    exported = browser.get("/api/project/demo/local-manga/export").json
    assert exported["pages"][0]["script"] == script and exported["pages"][0]["revision"] == 3
    assert b"Maya closes the letter" in browser.get("/api/project/demo/local-manga/export?format=text").data


@pytest.mark.parametrize("data", [
    [], {}, {"revision": True, "script": {"panels": [{}]}}, {"revision": 0, "script": {"panels": [{}]}},
    {"revision": "1", "script": {"panels": [{}]}}, {"revision": 1, "script": {"panels": []}},
    {"revision": 1, "script": {"panels": ["bad"]}}, {"revision": 1, "script": {"panels": [{}], "wardrobe": {}}},
    {"revision": 1, "script": {"panels": [{}], "page_turn_hook": False}},
    {"revision": 1, "script": {"panels": [{}]}, "chapter": 5},
])
def test_invalid_edits_never_reach_core_or_change_work_state(client, data):
    browser, core, server, _, models = client
    assert browser.patch("/api/project/demo/local-manga/pages/1", json=data).status_code == 400
    assert not core.edit_calls and not server._prompt_jobs and not models


def test_edit_missing_page_and_errors_release_project_lock(client):
    browser, core, server, _, _ = client
    body = {"revision": 1, "script": {"panels": [{}]}}
    assert browser.patch("/api/project/demo/local-manga/pages/1", json=body).status_code == 404
    assert browser.patch("/api/project/demo/local-manga/pages/0", json=body).status_code == 400
    assert browser.patch("/api/project/missing/local-manga/pages/1", json=body).status_code == 404
    core.failure = RuntimeError("edit failed unexpectedly")
    with pytest.raises(RuntimeError, match="edit failed unexpectedly"):
        browser.patch("/api/project/demo/local-manga/pages/1", json=body)
    assert not server._prompt_jobs


def test_project_busy_lock_stop_and_finished_callback(client):
    browser, core, server, project, models = client
    server.busy.add("demo")
    assert browser.post("/api/project/demo/local-manga", json={}).status_code == 409
    assert not models and not core.start_calls
    server.busy.clear()
    assert browser.post("/api/project/demo/local-manga", json={}).status_code == 202
    assert browser.post("/api/project/demo/local-manga", json={}).status_code == 409
    stopped = browser.post("/api/project/demo/local-manga", json={"action": "stop"}).json
    assert stopped["status"] == "stopping" and stopped["settings"] == core.state["settings"] and stopped["comfy"]["models_ready"]
    assert core.stop_calls == [str(project)] and ("demo", "local-manga") in server._prompt_jobs
    core.finished()
    assert not server._prompt_jobs


@pytest.mark.parametrize("payload", [[], {"action": "unknown"}, {"settings": []}, {"settings": {"disable_safety": True}},
                                      {"settings": {"comfy_url": "http://other-service"}}, {"disable_filters": True},
                                      {"settings": {"groq_model": "bad model;command"}}, {"settings": {"groq_model": None}},
                                      {"settings": {"start_chapter": True}}, {"settings": {"start_chapter": 5, "end_chapter": 1}}])
def test_invalid_or_unsupported_controls_never_dispatch_or_hold_project_lock(client, payload):
    browser, core, server, _, models = client
    response = browser.post("/api/project/demo/local-manga", json=payload)
    assert response.status_code == 400
    assert not models and not core.start_calls and not server._prompt_jobs


@pytest.mark.parametrize("failure,status", [(ValueError("Invalid range"), 400), (comfy_client.ComfyError("Qwen models missing"), 503), (RuntimeError("unexpected"), None)])
def test_start_errors_release_shared_project_lock(client, failure, status):
    browser, core, server, _, models = client
    core.failure = failure
    if status:
        assert browser.post("/api/project/demo/local-manga", json={}).status_code == status
    else:
        with pytest.raises(RuntimeError, match="unexpected"):
            browser.post("/api/project/demo/local-manga", json={})
    assert not server._prompt_jobs and not models


def test_project_path_normalization_missing_and_symlink_boundaries(client, tmp_path):
    browser, _, _, project, _ = client
    assert browser.get("/api/project/DEMO/local-manga").status_code == 200
    assert browser.get("/api/project/missing/local-manga").status_code == 404
    outside = tmp_path / "outside"
    outside.mkdir()
    (project.parent / "escape").symlink_to(outside, target_is_directory=True)
    assert browser.get("/api/project/escape/local-manga").status_code == 404
    assert browser.get("/api/project/%2e%2e%2fescape/local-manga").status_code == 404


def test_saved_image_preview_download_and_no_arbitrary_file_serving(client, tmp_path):
    browser, core, _, project, models = client
    image = project / "local_manga/renders/page_0001.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 12), "blue").save(image)
    core.path = str(image)
    assert browser.get("/api/project/demo/local-manga/images/1").data.startswith(b"\x89PNG")
    response = browser.get("/api/project/demo/local-manga/images/1?download=1")
    assert response.mimetype == "image/png" and "local_manga_page_0001.png" in response.headers["Content-Disposition"]
    assert not models
    assert browser.get("/api/project/demo/local-manga/images/0").status_code == 400
    assert browser.get("/api/project/missing/local-manga/images/1").status_code == 404
    core.path = str(project / "state.json")
    assert browser.get("/api/project/demo/local-manga/images/1").status_code == 404
    outside = tmp_path / "private.png"
    Image.new("RGB", (8, 12), "red").save(outside)
    core.path = str(outside)
    assert browser.get("/api/project/demo/local-manga/images/1").status_code == 404
    linked = image.parent / "linked.png"
    linked.symlink_to(outside)
    core.path = str(linked)
    assert browser.get("/api/project/demo/local-manga/images/1").status_code == 404
    linked_folder = image.parent / "linked"
    linked_folder.symlink_to(tmp_path, target_is_directory=True)
    core.path = str(linked_folder / "private.png")
    assert browser.get("/api/project/demo/local-manga/images/1").status_code == 404


def test_previous_image_versions_use_explicit_ids_and_the_same_file_boundaries(client, tmp_path):
    browser, core, _, project, models = client
    folder = project / "local_manga/renders"
    folder.mkdir(parents=True)
    current = folder / "current.png"
    previous = folder / "previous.png"
    Image.new("RGB", (8, 12), "navy").save(current)
    Image.new("RGB", (8, 12), "green").save(previous)
    core.path = str(current)
    core.version_paths[1] = str(previous)
    response = browser.get("/api/project/demo/local-manga/images/1?version=1&download=1")
    assert response.status_code == 200 and response.data == previous.read_bytes()
    assert "local_manga_page_0001_v1.png" in response.headers["Content-Disposition"]
    assert core.image_calls[-1] == (str(project), 1, 1)
    assert browser.get("/api/project/demo/local-manga/images/1?version=2").status_code == 404
    for query in ("version=0", "version=-1", "version=bad", "version=1.0", "version=", "version=1&version=2"):
        assert browser.get("/api/project/demo/local-manga/images/1?" + query).status_code == 400
    outside = tmp_path / "outside.png"
    Image.new("RGB", (8, 12), "red").save(outside)
    core.version_paths[2] = str(outside)
    assert browser.get("/api/project/demo/local-manga/images/1?version=2").status_code == 404
    linked = folder / "previous-link.png"
    linked.symlink_to(outside)
    core.version_paths[2] = str(linked)
    assert browser.get("/api/project/demo/local-manga/images/1?version=2").status_code == 404
    assert not models


def test_partial_storyboard_export_text_and_json_are_read_only(client):
    browser, core, _, _, models = client
    base = "/api/project/demo/local-manga/export"
    assert browser.get(base).status_code == 404
    core.state["pages"] = [{"number": 1, "chapter": 1, "scene": 1, "status": "queued", "prompt": "Ordinary manga panels at the station."}]
    before = deepcopy(core.state)
    response = browser.get(base)
    assert response.json["pages"] == core.state["pages"] and "demo_local_manga.json" in response.headers["Content-Disposition"]
    text = browser.get(base + "?format=text")
    assert text.mimetype == "text/plain" and b"Page 1 / Chapter 1 / Scene 1" in text.data
    assert b"Ordinary manga panels" in text.data
    assert browser.get(base + "?format=zip").status_code == 400
    assert browser.get("/api/project/missing/local-manga/export").status_code == 404
    assert core.state == before and not models
