"""Automatic local renderer startup, with no real service or provider calls."""
from pathlib import Path
import threading
from types import SimpleNamespace

from flask import Flask
import pytest

import config
from pipeline import comfy_client
from pipeline import local_manga as local
from test_local_manga import FakeComfy, FakeModel, make_project, options, wait_finished
from web import routes_local_manga


class OfflineComfy(FakeComfy):
    ComfyError = comfy_client.ComfyError

    def __init__(self, *, online=False, startup_gate=None, failure=None, missing_models=False):
        super().__init__()
        self.online = online
        self.startup_gate = startup_gate
        self.failure = failure
        self.missing_models = missing_models
        self.starting = threading.Event()
        self.starts = []
        self.start_kwargs = []

    def can_start_local(self):
        return True

    def reachable(self):
        return self.online

    def options(self):
        if not self.online:
            raise OSError("The local renderer is offline")
        installed = super().options()
        if self.missing_models:
            installed["unets"] = []
        return installed

    def start_local(self, log_path, **kwargs):
        self.starts.append(log_path)
        self.start_kwargs.append(kwargs)
        self.starting.set()
        if self.startup_gate is not None:
            assert self.startup_gate.wait(5), "The request must return before renderer startup finishes"
        if self.failure is not None:
            raise self.failure
        self.online = True
        return True


def no_model():
    raise AssertionError("Renderer startup must not generate or replace the saved storyboard")


def test_status_offers_autostart_without_launching_and_refreshes_after_recovery(tmp_path):
    root = make_project(tmp_path / "status")
    client = OfflineComfy()
    offline = local.status(root, client)
    assert not offline["comfy"]["reachable"] and offline["comfy"]["can_start"]
    assert not client.starts and not client.workflows
    client.online = True
    online = local.status(root, client)
    assert online["comfy"]["reachable"] and online["comfy"]["models_ready"]
    assert not online["comfy"]["error"] and not client.starts


def test_invalid_comfy_url_returns_structured_status_without_probing_or_starting(tmp_path, monkeypatch):
    root = make_project(tmp_path / "invalid-url")
    launcher = tmp_path / "comfyui"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(config, "COMFYUI_LAUNCHER", str(launcher))
    monkeypatch.setattr(config, "COMFYUI_URL", "file:///tmp/comfyui")
    monkeypatch.setattr(comfy_client, "_request", lambda *args, **kwargs: pytest.fail("Invalid URLs must not be probed"))
    monkeypatch.setattr(comfy_client, "start_local", lambda *args, **kwargs: pytest.fail("Status must never start ComfyUI"))
    status = local.status(root, comfy_client)
    assert status["status"] == "idle"
    assert not status["comfy"]["reachable"] and not status["comfy"]["models_ready"]
    assert not status["comfy"]["can_start"]
    assert status["comfy"]["url"] == "file:///tmp/comfyui"
    assert "COMFYUI_URL must be an http:// or https:// address" in status["comfy"]["error"]


def test_generate_starts_renderer_in_background_before_planning(tmp_path):
    root = make_project(tmp_path / "generate")
    original = (root / "state.json").read_bytes()
    release = threading.Event()
    client = OfflineComfy(startup_gate=release)
    model = FakeModel()
    finished = threading.Event()
    try:
        state = local.start("generate", root, lambda: model, client, options(), finished=finished.set)
        assert client.starting.wait(2)
        assert state["status"] == "running" and state["phase"] == "starting"
        assert "Starting" in state["message"]
        assert not model.calls and not client.workflows and not finished.is_set()
        with pytest.raises(ValueError, match="already running"):
            local.start("generate", root, lambda: model, client, options())
    finally:
        release.set()
        wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "ready" and result["pages_done"] == 1
    assert len(client.starts) == len(client.workflows) == len(model.calls) == 1
    assert Path(client.starts[0]).name == "comfyui.log" and finished.is_set()
    assert client.start_kwargs == [{"launch_args": ("--enable-dynamic-vram",)}]
    assert (root / "state.json").read_bytes() == original


def test_startup_failure_releases_worker_and_continue_retries_without_losing_settings(tmp_path):
    root = make_project(tmp_path / "retry")
    client = OfflineComfy(failure=comfy_client.ComfyError("The ComfyUI launcher exited with code 1"))
    model = FakeModel()
    finished = threading.Event()
    local.start("retry", root, lambda: model, client, options(), finished=finished.set)
    wait_finished(root)
    failed = local.status(root, client)
    assert failed["status"] == "failed" and "launcher exited" in failed["error"]
    assert failed["can_continue"] and finished.is_set()
    assert not model.calls and not client.workflows
    saved_settings = failed["settings"]
    client.failure = None
    local.continue_run("retry", root, lambda: model, client)
    wait_finished(root)
    final = local.status(root, client)
    assert final["status"] == "ready" and final["settings"] == saved_settings
    assert len(client.starts) == 2 and len(model.calls) == len(client.workflows) == 1


def test_pause_during_startup_prevents_planning_and_continue_autostarts_again(tmp_path):
    root = make_project(tmp_path / "pause")
    release = threading.Event()
    client = OfflineComfy(startup_gate=release)
    model = FakeModel()
    try:
        local.start("pause", root, lambda: model, client, options())
        assert client.starting.wait(2)
        assert local.pause(root, client)["status"] == "stopping"
    finally:
        release.set()
        wait_finished(root)
    paused = local.status(root, client)
    assert paused["status"] == "stopped" and paused["can_continue"]
    assert not model.calls and not client.workflows
    # A different client also models an app restart, without cached health data.
    restarted = OfflineComfy()
    local.continue_run("pause", root, lambda: model, restarted)
    wait_finished(root)
    assert local.status(root, restarted)["status"] == "ready"
    assert len(restarted.starts) == len(restarted.workflows) == len(model.calls) == 1


def test_image_remake_autostarts_and_keeps_previous_image_during_startup(tmp_path):
    root = make_project(tmp_path / "remake")
    online = OfflineComfy(online=True)
    local.start("remake", root, FakeModel, online, options())
    wait_finished(root)
    assert not online.starts
    page = local.status(root, online)["pages"][0]
    image = Path(local.image_path(root, page["number"]))
    original = image.read_bytes()
    release = threading.Event()
    offline = OfflineComfy(startup_gate=release)
    try:
        state = local.remake("remake", root, no_model, offline, scope="page", page=page["number"])
        assert offline.starting.wait(2)
        assert state["status"] == "running" and state["phase"] == "starting"
        assert state["pages"][0]["image_url"] and image.read_bytes() == original
        assert not offline.workflows
    finally:
        release.set()
        wait_finished(root)
    remade = local.status(root, offline)
    assert remade["status"] == "ready" and len(remade["pages"][0]["versions"]) == 2
    assert len(offline.starts) == len(offline.workflows) == 1
    assert image.read_bytes() == original


def test_models_are_checked_after_startup_before_spending_a_planner_call(tmp_path):
    root = make_project(tmp_path / "missing")
    client = OfflineComfy(missing_models=True)
    model = FakeModel()
    local.start("missing", root, lambda: model, client, options())
    wait_finished(root)
    result = local.status(root, client)
    assert result["status"] == "failed" and "missing" in result["error"].lower()
    assert len(client.starts) == 1 and not model.calls and not client.workflows


def test_generate_route_accepts_offline_request_and_holds_project_until_background_start_finishes(tmp_path, monkeypatch):
    root = make_project(tmp_path / "projects/demo")
    monkeypatch.setattr(config, "PROJECTS_DIR", str(root.parent))
    release = threading.Event()
    renderer = OfflineComfy(startup_gate=release)
    monkeypatch.setattr(routes_local_manga, "comfy_client", renderer)
    model = FakeModel()
    created_models = []

    def factory(**kwargs):
        created_models.append(kwargs["model"])
        return model

    server = SimpleNamespace(_generation_lock=threading.Lock(), _prompt_jobs=set(), GroqModel=factory)
    server._project_busy = lambda name: any(key[0] == name for key in server._prompt_jobs)
    app = Flask(__name__)
    app.testing = True
    routes_local_manga.register(app, server)
    browser = app.test_client()
    base = "/api/project/demo/local-manga"
    assert browser.get(base).json["comfy"]["can_start"]
    assert not renderer.starts and not created_models
    try:
        response = browser.post(base, json={"action": "start", "settings": options()})
        assert response.status_code == 202 and response.json["phase"] == "starting"
        assert renderer.starting.wait(2)
        assert ("demo", "local-manga") in server._prompt_jobs
        assert browser.get(base).json["status"] == "running"
        assert browser.post(base, json={"action": "start"}).status_code == 409
        assert len(renderer.starts) == 1 and not created_models and not renderer.workflows
    finally:
        release.set()
        wait_finished(root)
    assert browser.get(base).json["status"] == "ready"
    assert not server._prompt_jobs and created_models == ["test-model"]
    assert len(renderer.starts) == len(renderer.workflows) == 1
