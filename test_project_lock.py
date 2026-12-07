"""Direct MCP operations and studio claims share project leases across processes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import pytest

from pipeline.project_lock import (
    ProjectBusy, ProjectClaimDict, ProjectClaimSet, project_busy, project_guard,
)


def probe(root, project="demo"):
    code = """import sys
from pipeline.project_lock import ProjectBusy, project_guard
try:
    with project_guard(sys.argv[1], sys.argv[2]):
        print('free')
except ProjectBusy:
    print('busy')
"""
    completed = subprocess.run([sys.executable, "-c", code, str(root), project],
                               cwd=Path(__file__).parent, capture_output=True, text=True,
                               timeout=5, check=True)
    return completed.stdout.strip()


def test_guard_excludes_other_processes_and_releases_after_exception(tmp_path):
    assert not project_busy(tmp_path, "demo")
    with pytest.raises(RuntimeError, match="interrupt"):
        with project_guard(tmp_path, "demo"):
            with project_guard(tmp_path, "demo"):
                assert project_busy(tmp_path, "demo")
                assert probe(tmp_path) == "busy"
                assert probe(tmp_path, "another") == "free"
            raise RuntimeError("interrupt")
    assert probe(tmp_path) == "free"


def test_os_releases_lease_after_owner_process_exits(tmp_path):
    code = """import sys, time
from pipeline.project_lock import project_guard
with project_guard(sys.argv[1], 'demo'):
    print('held', flush=True)
    time.sleep(30)
"""
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)],
                               cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "held"
        with pytest.raises(ProjectBusy):
            with project_guard(tmp_path, "demo"):
                pytest.fail("The subprocess still owns the project")
    finally:
        process.terminate()
        process.wait(timeout=5)
    assert probe(tmp_path) == "free"


def test_web_create_reports_conflict_while_another_process_owns_the_slug(tmp_path, monkeypatch):
    monkeypatch.setenv("STORY_AUTO_RESUME", "false")
    monkeypatch.setenv("STORY_ACTIVITY_DB", str(tmp_path / "activity.sqlite3"))
    import app
    import config
    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path / "projects"))
    code = """import sys, time
from pipeline.project_lock import project_guard
with project_guard(sys.argv[1], 'demo'):
    print('held', flush=True)
    time.sleep(30)
"""
    process = subprocess.Popen([sys.executable, "-c", code, config.PROJECTS_DIR],
                               cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "held"
        client = app.create_app().test_client()
        assert client.post("/api/project/create", json={"title": "Demo"}).status_code == 409
        assert client.post("/api/authoring/projects", json={
            "title": "Demo", "genre": "mystery", "premise": "A missing key.",
        }).status_code == 409
        assert not (Path(config.PROJECTS_DIR) / "demo").exists()
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_studio_claim_overlays_keep_lease_until_every_claim_is_released(tmp_path):
    sessions = ProjectClaimDict(lambda: tmp_path)
    active = ProjectClaimDict(lambda: tmp_path)
    prompts = ProjectClaimSet(lambda: tmp_path, project_key=lambda item: item[0])
    try:
        sessions["demo"] = None
        sessions["demo"] = {"session": "ready"}
        active["demo"] = "writing scene"
        prompts.add(("demo", "images"))
        prompts.add(("demo", "images"))
        assert probe(tmp_path) == "busy"
        active.pop("demo")
        prompts.clear()
        assert probe(tmp_path) == "busy"
        with pytest.raises(ProjectBusy):
            with project_guard(tmp_path, "demo"):
                pass
        assert sessions.pop("demo")["session"] == "ready"
        assert sessions.pop("missing", 9) == 9
        with pytest.raises(KeyError):
            sessions.pop("missing")
        assert probe(tmp_path) == "free"
    finally:
        sessions.clear()
        active.clear()
        prompts.clear()


def test_claim_collection_update_delete_and_set_operations_release_leases(tmp_path):
    entries = ProjectClaimDict(lambda: tmp_path)
    claims = ProjectClaimSet(lambda: tmp_path)
    try:
        entries.update(demo=1, other=2)
        assert entries.setdefault("demo", 3) == 1
        assert entries.setdefault("third", 3) == 3
        del entries["demo"]
        assert probe(tmp_path) == "free"
        assert entries.popitem() == ("third", 3)
        entries.clear()
        claims.update(["demo", "other"])
        claims &= {"demo"}
        assert probe(tmp_path, "other") == "free"
        claims ^= {"demo", "third"}
        assert claims == {"third"}
        claims -= {"third"}
        assert not claims
        assert probe(tmp_path) == "free"
    finally:
        entries.clear()
        claims.clear()


def test_claim_tracks_original_storage_root_when_configuration_changes(tmp_path):
    chosen = [tmp_path / "first"]
    entries = ProjectClaimDict(lambda: chosen[0])
    entries["demo"] = True
    chosen[0] = tmp_path / "second"
    entries.clear()
    assert probe(tmp_path / "first") == "free"


def test_web_mutations_conflict_with_a_standalone_project_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("STORY_AUTO_RESUME", "false")
    monkeypatch.setenv("STORY_ACTIVITY_DB", str(tmp_path / "activity.sqlite3"))
    import app
    import config

    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path / "projects"))
    client = app.create_app().test_client()
    with project_guard(config.PROJECTS_DIR, "demo"):
        assert app._project_busy("demo")
        assert not app._claim_maintenance("demo")
        result = client.post("/api/project/create", json={"title": "Demo"})
        # This guard belongs to the same test thread, so creation can reenter.
        assert result.status_code == 200
    app._manual_sessions["demo"] = None
    try:
        assert probe(config.PROJECTS_DIR) == "busy"
        assert client.patch("/api/authoring/projects/demo/memory", json={
            "updates": {"world": {"rules": ["No tides"]}}, "expected_version": 1,
        }).status_code == 409
    finally:
        app._manual_sessions.pop("demo", None)
    assert probe(config.PROJECTS_DIR) == "free"


def test_lock_files_are_not_followed_through_symlinks(tmp_path):
    lock_dir = tmp_path / ".storyteller-locks"
    lock_dir.mkdir()
    external = tmp_path / "outside"
    external.write_text("original")
    (lock_dir / "demo.lock").symlink_to(external)
    with pytest.raises(OSError):
        with project_guard(tmp_path, "demo"):
            pass
    assert external.read_text() == "original"


def test_state_manager_mutation_in_another_process_respects_direct_guard(tmp_path):
    from memory.state_manager import StateManager
    directory = tmp_path / "demo"
    manager = StateManager(str(directory))
    manager.initialize("Demo", "mystery", "A key disappears.")
    code = """import sys
from memory.state_manager import StateManager
from pipeline.project_lock import ProjectBusy
try:
    StateManager(sys.argv[1]).update_character('Mira', {'description': 'An investigator.'})
    print('updated')
except ProjectBusy:
    print('busy')
"""

    def mutate():
        return subprocess.run([sys.executable, "-c", code, str(directory)],
                              cwd=Path(__file__).parent, capture_output=True, text=True,
                              timeout=5, check=True).stdout.strip()

    with project_guard(tmp_path, "demo"):
        assert mutate() == "busy"
        assert manager.get_character("Mira") is None
    assert mutate() == "updated"
    assert manager.load()["characters"]["Mira"]["description"] == "An investigator."


def test_state_storage_borrows_a_studio_claim_and_keeps_nested_reads_reentrant(tmp_path):
    from memory.state_manager import StateManager
    directory = tmp_path / "demo"
    manager = StateManager(str(directory))
    manager.initialize("Demo", "mystery", "A key disappears.")
    claims = ProjectClaimDict(lambda: tmp_path)
    claims["demo"] = "generation"

    def update_from_worker():
        worker = StateManager(str(directory))

        def mutation(state):
            assert worker.get_metadata()["title"] == "Demo"
            state["metadata"]["setting"] = "Lighthouse"

        return worker.mutate_state("worker", {}, mutation)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(update_from_worker).result(timeout=5)["metadata"]["setting"] == "Lighthouse"
        assert probe(tmp_path) == "busy"
    finally:
        claims.clear()
    assert probe(tmp_path) == "free"


def test_state_storage_does_not_borrow_another_threads_direct_guard(tmp_path):
    from memory.state_manager import StateManager
    directory = tmp_path / "demo"
    manager = StateManager(str(directory))
    manager.initialize("Demo", "mystery", "A key disappears.")
    with project_guard(tmp_path, "demo"), ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(ProjectBusy):
            executor.submit(manager.update_character, "Mira", {"description": "Investigator"}).result(timeout=5)
    assert manager.load()["characters"] == {}


def test_state_manager_supports_noncanonical_directories_and_changed_roots(tmp_path):
    from memory.state_manager import StateManager
    first = StateManager(str(tmp_path / "First Story with spaces"))
    second = StateManager(str(tmp_path / "other root" / "second"))
    first.initialize("First", "mystery", "A key.")
    second.initialize("Second", "adventure", "A journey.")
    first.update_character("Mira", {"description": "Investigator"})
    second.update_character("Nico", {"description": "Explorer"})
    assert first.load()["metadata"]["title"] == "First"
    assert second.load()["metadata"]["title"] == "Second"
    assert second.get_character("Mira") is None
