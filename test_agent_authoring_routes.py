"""The MCP authoring HTTP API uses project claims and never selects an LLM."""
import threading
from types import SimpleNamespace

from flask import Flask
import pytest

import config
from web import routes_agent_authoring


BASE = "/api/authoring/projects"
SCENES = [{
    "text": "Mira unlocked the observatory door. Beyond it, the brass telescope pointed at an empty patch of sky.",
    "summary": "Mira opens the observatory.",
    "location": "Observatory",
    "characters": ["Mira"],
}]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path / "projects"))
    server = SimpleNamespace(_generation_lock=threading.Lock(), busy=set(), claims=[], releases=[])

    def claim(name):
        with server._generation_lock:
            if name in server.busy:
                return False
            server.busy.add(name)
            server.claims.append(name)
            return True

    def release(name):
        with server._generation_lock:
            server.busy.discard(name)
            server.releases.append(name)

    server._claim_maintenance = claim
    server._release_maintenance = release
    server._storage_pipeline = lambda *a, **kw: pytest.fail("External authoring must not initialize a pipeline")
    server.PipelineOrchestrator = lambda *a, **kw: pytest.fail("External authoring must not initialize models")
    app = Flask(__name__)
    app.testing = True
    routes_agent_authoring.register(app, server)
    return app.test_client(), server, tmp_path / "projects"


def create(browser):
    response = browser.post(BASE, json={
        "title": "Test Story", "genre": "mystery", "premise": "Mira finds a missing star.",
        "characters": {"Mira": {"description": "An astronomer."}},
    })
    assert response.status_code == 201, response.json
    return response.json


def draft(browser, version):
    response = browser.put(BASE + "/test_story/draft", json={
        "title": "The Observatory", "scenes": SCENES,
        "summary": "Mira enters the observatory and finds the telescope aimed at empty sky.",
        "expected_version": version,
    })
    assert response.status_code == 200, response.json
    return response.json["draft"]


def test_full_external_authoring_flow_uses_real_storage_without_models(client):
    browser, server, root = client
    health = browser.get("/api/authoring").json
    assert health["service"] == "story-teller-authoring" and health["model_mode"] == "host_agent"
    project = create(browser)
    version = project["state_version"]
    assert browser.get(BASE).json["projects"][0]["project"] == "test_story"
    context = browser.get(BASE + "/test_story/context").json
    assert context["next_chapter"] == 1 and context["state_version"] == version
    assert browser.get(BASE + "/test_story/draft").json["draft"] is None
    saved = draft(browser, version)
    assert browser.get(BASE + "/test_story/draft").json["draft"] == saved
    committed = browser.post(BASE + "/test_story/commit", json={
        "expected_version": version, "draft_revision": saved["revision"], "request_id": "test-commit-001",
    })
    assert committed.status_code == 200, committed.json
    assert committed.json["chapter"] == 1
    state = browser.get(BASE + "/test_story").json["state"]
    assert state["metadata"]["current_chapter"] == 1
    assert state["metadata"]["total_scenes_written"] == 1
    chapters = browser.get(BASE + "/test_story/chapters").json["chapters"]
    assert len(chapters) == 1 and chapters[0]["chapter"] == 1
    text = browser.get(BASE + "/test_story/chapters/1").json["text"]
    assert text.startswith("# Chapter 1: The Observatory\n\n") and SCENES[0]["text"] in text
    exported = browser.get(BASE + "/test_story/export").json["markdown"]
    assert SCENES[0]["text"] in exported
    assert (root / "test_story" / "logs" / "chapter_001_scenes.json").is_file()
    assert server.claims == server.releases == ["test_story", "test_story"]
    assert not server.busy


def test_conflict_releases_claim_and_does_not_overwrite_memory(client):
    browser, server, _ = client
    project = create(browser)
    version = project["state_version"]
    updated = browser.patch(BASE + "/test_story/memory", json={
        "expected_version": version, "updates": {"world": {"locations": {"Observatory": "A brass dome."}}},
    })
    assert updated.status_code == 200, updated.json
    assert updated.json["state_version"] > version
    stale = browser.patch(BASE + "/test_story/memory", json={
        "expected_version": version, "updates": {"world": {"locations": {"Observatory": "Wrong."}}},
    })
    assert stale.status_code == 409 and stale.json["code"] == "conflict"
    assert browser.get(BASE + "/test_story").json["state"]["world"]["locations"]["Observatory"] == "A brass dome."
    assert not server.busy and server.claims == server.releases


def test_busy_project_blocks_every_mutation(client):
    browser, server, _ = client
    version = create(browser)["state_version"]
    server.busy.add("test_story")
    for method, suffix, payload in [
        ("put", "/draft", {"title": "One", "scenes": SCENES, "summary": "One", "expected_version": version}),
        ("post", "/commit", {"expected_version": version, "draft_revision": "r", "request_id": "c"}),
        ("patch", "/memory", {"expected_version": version, "updates": {}}),
    ]:
        response = getattr(browser, method)(BASE + "/test_story" + suffix, json=payload)
        assert response.status_code == 409 and response.json["code"] == "conflict"
    assert server.busy == {"test_story"} and server.claims == server.releases == []
    assert browser.get(BASE + "/test_story/draft").json["draft"] is None


@pytest.mark.parametrize("method,suffix,payload", [
    ("post", "", []),
    ("post", "", {"title": "Missing fields"}),
    ("post", "", {"title": "One", "genre": "mystery", "premise": "Two", "model": "external"}),
    ("put", "/test_story/draft", {"title": "Missing fields"}),
    ("post", "/test_story/commit", {"expected_version": 1}),
    ("patch", "/test_story/memory", {"expected_version": 1}),
    ("patch", "/test_story/memory", {"expected_version": 1, "updates": {}, "extra": 1}),
])
def test_invalid_payloads_never_claim_a_project(client, method, suffix, payload):
    browser, server, _ = client
    response = getattr(browser, method)(BASE + suffix, json=payload)
    assert response.status_code == 400 and response.json["code"] == "invalid_request"
    assert server.claims == [] and not server.busy


def test_missing_projects_invalid_identifiers_and_duplicate_creation(client):
    browser, server, _ = client
    assert browser.get(BASE + "/missing").status_code == 404
    assert browser.get(BASE + "/../context").status_code == 400
    assert browser.patch(BASE + "/../memory", json={"expected_version": 1, "updates": {}}).status_code == 400
    create(browser)
    duplicate = browser.post(BASE, json={"title": "Test Story", "genre": "mystery", "premise": "A different story."})
    assert duplicate.status_code == 409 and duplicate.json["code"] == "conflict"
    assert server.claims == []


def test_invalid_context_numbers_are_json_errors(client):
    browser, _, _ = client
    create(browser)
    response = browser.get(BASE + "/test_story/context?recent_chapters=many")
    assert response.status_code == 400 and response.json["code"] == "invalid_request"


def test_unexpected_failure_still_releases_project(client, monkeypatch):
    browser, server, _ = client
    version = create(browser)["state_version"]

    def fail(*args, **kwargs):
        raise RuntimeError("Storage interrupted")

    monkeypatch.setattr(routes_agent_authoring.AuthoringService, "save_draft", fail)
    with pytest.raises(RuntimeError, match="Storage interrupted"):
        draft(browser, version)
    assert not server.busy and server.claims == server.releases == ["test_story"]


def test_oversized_requests_return_413_without_claiming(client):
    browser, server, _ = client
    response = browser.post(BASE, json={"title": "x" * (4 * 1024 * 1024), "genre": "mystery", "premise": "One"})
    assert response.status_code == 413 and response.json["code"] == "request_too_large"
    assert server.claims == []
