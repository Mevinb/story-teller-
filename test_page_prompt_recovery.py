"""Startup text recovery uses saved intent and never dispatches paid images."""
import json
from pathlib import Path
import threading

import pytest

from pipeline import story_pages
from test_story_pages import Model, project, wait_for


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("STORY_AUTO_RESUME", "false")
    import app as server
    monkeypatch.setattr(server.config, "PROJECTS_DIR", str(tmp_path))
    for key in ("_active_pipelines", "_active_combines", "_manual_sessions"):
        monkeypatch.setattr(server, key, {})
    monkeypatch.setattr(server, "_maintenance_projects", set())
    monkeypatch.setattr(server, "_prompt_jobs", set())
    monkeypatch.setattr(server, "PipelineOrchestrator", lambda *args, **kwargs: pytest.fail("Saved Groq selection must not initialize the local story writer"))
    return server


def interrupted(root, status="running", **extra):
    root.mkdir()
    directory = project(root)
    folder = root / "story_pages"
    folder.mkdir()
    value = {"status": status, "settings": {**story_pages.DEFAULTS, "model_backend": "groq", "groq_model": "existing/test-model"},
             "scenes": [], "phase": "waiting_for_provider", "retry_at": 9999999999, **extra}
    (folder / "run.json").write_text(json.dumps(value))
    return directory


def test_recovery_resumes_once_with_saved_groq_model_and_never_resumes_images(server, tmp_path, monkeypatch):
    directory = interrupted(tmp_path / "demo")
    image_run = Path(directory) / "story_pages/images/run.json"
    image_run.parent.mkdir()
    image_run.write_text('{"status":"running","current_page":1}')
    image_before = image_run.read_bytes()
    source_before = (Path(directory) / "state.json").read_bytes()
    entered, release = threading.Event(), threading.Event()
    model = Model(gate=release, entered=entered)
    models = []
    def make_model(*, model):
        models.append(model)
        return generated
    generated = model
    monkeypatch.setattr(server, "GroqModel", make_model)
    assert server._recover_page_prompt_jobs() == 1
    try:
        assert entered.wait(3)
        assert server._recover_page_prompt_jobs() == 0
        assert models == ["existing/test-model"] and len(model.calls) == 1
        assert ("demo", "page-prompts") in server._prompt_jobs
    finally:
        release.set()
    assert wait_for(directory)["status"] == "ready"
    assert server._recover_page_prompt_jobs() == 0
    assert ("demo", "page-prompts") not in server._prompt_jobs
    assert image_run.read_bytes() == image_before
    assert (Path(directory) / "state.json").read_bytes() == source_before


@pytest.mark.parametrize("status", ["stopped", "stopping", "failed", "ready", "idle"])
def test_explicit_stop_failure_and_finished_states_are_never_auto_resumed(server, tmp_path, monkeypatch, status):
    directory = interrupted(tmp_path / "demo", status)
    path = Path(directory) / "story_pages/run.json"
    before = path.read_bytes()
    monkeypatch.setattr(server, "GroqModel", lambda **kwargs: pytest.fail("Paused text work must remain paused"))
    assert server._recover_page_prompt_jobs() == 0
    assert path.read_bytes() == before and not server._prompt_jobs


def test_busy_project_is_skipped_until_available_without_rewriting_its_intent(server, tmp_path, monkeypatch):
    directory = interrupted(tmp_path / "demo")
    path = Path(directory) / "story_pages/run.json"
    before = path.read_bytes()
    server._prompt_jobs.add(("demo", "page-images"))
    model = Model()
    monkeypatch.setattr(server, "GroqModel", lambda **kwargs: model)
    assert server._recover_page_prompt_jobs() == 0
    assert not model.calls and path.read_bytes() == before
    server._prompt_jobs.clear()
    assert server._recover_page_prompt_jobs() == 1
    assert wait_for(directory)["status"] == "ready"


def test_missing_invalid_and_deleted_projects_do_not_starve_valid_recovery(server, tmp_path, monkeypatch):
    missing_state = Path(interrupted(tmp_path / "a_missing"))
    (missing_state / "state.json").unlink()
    invalid_state = Path(interrupted(tmp_path / "b_invalid"))
    (invalid_state / "state.json").write_text("not JSON")
    bad_run = Path(interrupted(tmp_path / "c_bad_run"))
    (bad_run / "story_pages/run.json").write_text("not JSON")
    directory = interrupted(tmp_path / "z_valid")
    model = Model()
    monkeypatch.setattr(server, "GroqModel", lambda **kwargs: model)
    assert server._recover_page_prompt_jobs() == 1
    assert wait_for(directory)["status"] == "ready" and len(model.calls) == 3


def test_explicit_stop_of_orphaned_intent_is_persisted_before_startup_recovery(server, tmp_path, monkeypatch):
    directory = interrupted(tmp_path / "demo")
    data = story_pages.stop(directory)
    raw = json.loads((Path(directory) / "story_pages/run.json").read_text())
    assert raw["status"] == data["status"] == "stopped" and data["phase"] == "stopped" and not data["retry_at"]
    monkeypatch.setattr(server, "GroqModel", lambda **kwargs: pytest.fail("An explicit stop must cancel recovery"))
    assert server._recover_page_prompt_jobs() == 0


def test_stop_racing_recovery_is_rechecked_under_the_text_worker_lock(server, tmp_path, monkeypatch):
    directory = interrupted(tmp_path / "demo")
    launch = server.routes_story_pages.start_page_prompts
    def stop_before_launch(*args, **kwargs):
        story_pages.stop(directory)
        return launch(*args, **kwargs)
    monkeypatch.setattr(server.routes_story_pages, "start_page_prompts", stop_before_launch)
    monkeypatch.setattr(server, "GroqModel", lambda **kwargs: pytest.fail("No model call may follow the stop"))
    assert server._recover_page_prompt_jobs() == 0 and not server._prompt_jobs
    assert story_pages.status(directory)["status"] == "stopped"


def test_startup_recovery_is_opt_in_and_page_pass_precedes_bad_prose_jobs(server, monkeypatch):
    targets = []
    class Thread:
        def __init__(self, *, target, **kwargs):
            targets.append(target)
        def start(self):
            pass
    monkeypatch.setattr(server.threading, "Thread", Thread)
    server.create_app()
    assert targets == []
    monkeypatch.setenv("STORY_AUTO_RESUME", "true")
    server.create_app()
    assert len(targets) == 1
    events = []
    monkeypatch.setattr(server, "_recover_page_prompt_jobs", lambda: events.append("pages"))
    from pipeline import job_store
    class Store:
        def recoverable(self):
            return [{"project": "deleted", "request": "invalid JSON"},
                    {"project": "valid", "request": json.dumps({"pacing": "normal", "chapter_count": 1, "pipeline_kwargs": {}})}]
    monkeypatch.setattr(job_store, "JobStore", Store)
    monkeypatch.setattr(server, "launch_durable_job", lambda *args, **kwargs: events.append(args[0]))
    class EndPass(BaseException):
        pass
    monkeypatch.setattr(server.time, "sleep", lambda seconds: (_ for _ in ()).throw(EndPass()))
    with pytest.raises(EndPass):
        targets[0]()
    assert events == ["pages", "valid"]
