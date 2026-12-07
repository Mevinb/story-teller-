"""Exercise external-agent authoring persistence and conflict handling."""
import hashlib
import json

import pytest

from pipeline.agent_authoring import AuthoringConflict, AuthoringService
from memory.state_manager import StateManager


@pytest.fixture
def authoring(tmp_path):
    service = AuthoringService(tmp_path / "projects")
    created = service.create_project("The Rain", "mystery", "Find the lost bell.",
                                     characters={"Maya": {"description": "A careful investigator."}})
    return service, created["project"], created["state_version"]


def draft(service, project, version, **kwargs):
    return service.save_draft(project, "The Station", [
        {"text": "Maya followed the rain to the station.", "summary": "Maya reaches the station.",
         "location": "Station", "characters": ["Maya"]},
        {"text": "A bell sounded beneath the tracks.", "summary": "A bell rings.", "characters": []},
    ], "Maya hears the lost bell at the station.", version, **kwargs)["draft"]


def test_commit_is_visible_to_existing_storage_and_idempotent(authoring):
    service, project, version = authoring
    pending = draft(service, project, version)
    assert service.list_chapters(project)["chapters"] == []
    receipt = service.commit_draft(project, version, pending["revision"], "attempt-1")
    state = service.get_project(project)["state"]
    assert state["metadata"]["current_chapter"] == 1
    assert state["metadata"]["total_scenes_written"] == 2
    assert state["metadata"]["state_version"] == version + 1
    assert state["metadata"]["word_count"] == 13
    assert state["plot"]["chapter_summaries"][0]["summary"] == pending["summary"]
    assert state["characters"]["Maya"]["description"] == "A careful investigator."
    chapter = service.read_chapter(project, 1)["text"]
    assert chapter.startswith("# Chapter 1: The Station\n\n")
    assert "\n\n* * *\n\n" in chapter
    outline = json.loads((service.root / project / "logs/chapter_001_scenes.json").read_text())
    assert outline["source_hash"] == hashlib.sha256(chapter.encode()).hexdigest()
    assert outline["scenes"][0]["characters"] == ["Maya"]
    assert service.get_draft(project)["draft"] is None
    assert service.commit_draft(project, version, pending["revision"], "attempt-1") == receipt
    assert len(service.list_chapters(project)["chapters"]) == 1
    with pytest.raises(AuthoringConflict, match="different commit"):
        service.commit_draft(project, version, "another-revision", "attempt-1")
    assert "bell sounded" in service.export_story(project)["markdown"]


def test_stale_state_and_draft_revision_do_not_overwrite(authoring):
    service, project, version = authoring
    pending = draft(service, project, version)
    with pytest.raises(AuthoringConflict, match="Draft changed"):
        draft(service, project, version)
    changed = service.update_memory(project, {"world": {"locations": {"Station": "A quiet railway station."}}}, version)
    with pytest.raises(AuthoringConflict, match="State changed"):
        service.commit_draft(project, version, pending["revision"], "stale")
    with pytest.raises(AuthoringConflict, match="older story state"):
        service.commit_draft(project, changed["state_version"], pending["revision"], "stale")
    replacement = draft(service, project, changed["state_version"], draft_revision=pending["revision"])
    assert replacement["revision"] != pending["revision"]
    service.commit_draft(project, changed["state_version"], replacement["revision"], "fresh")


def test_failed_commit_restores_state_history_draft_and_chapters(authoring, monkeypatch):
    service, project, version = authoring
    pending = draft(service, project, version)
    directory = service.root / project
    before = {name: (directory / name).read_bytes() for name in ("state.json", "state_history.jsonl", "mcp/draft.json")}
    original = StateManager.mutate_state

    def fail_after_state(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise OSError("simulated persistence failure after state write")

    monkeypatch.setattr(StateManager, "mutate_state", fail_after_state)
    with pytest.raises(OSError, match="simulated"):
        service.commit_draft(project, version, pending["revision"], "retry-me")
    assert all((directory / name).read_bytes() == data for name, data in before.items())
    assert not (directory / "chapters/chapter_001.md").exists()
    assert not (directory / "logs/chapter_001_scenes.json").exists()
    monkeypatch.setattr(StateManager, "mutate_state", original)
    assert service.commit_draft(project, version, pending["revision"], "retry-me")["chapter"] == 1


def test_existing_wip_and_existing_project_are_preserved(authoring):
    service, project, version = authoring
    with pytest.raises(FileExistsError):
        service.create_project("The Rain", "fiction", "Replacement")
    pending = draft(service, project, version)
    wip = service.root / project / "chapters/.wip_chapter_001.json"
    wip.write_text('{"do_not_overwrite": true}')
    with pytest.raises(AuthoringConflict, match="WIP"):
        service.commit_draft(project, version, pending["revision"], "busy")
    assert json.loads(wip.read_text())["do_not_overwrite"]
    assert service.get_project(project)["state_version"] == version


def test_path_and_symlink_rejection(authoring, tmp_path):
    service, project, version = authoring
    for name in ("../outside", "../../etc", "The Rain", "", "/absolute"):
        with pytest.raises(ValueError):
            service.get_project(name)
    outside = tmp_path / "outside"
    outside.mkdir()
    (service.root / project / "mcp").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinks"):
        draft(service, project, version)
    assert list(outside.iterdir()) == []


def test_memory_updates_are_validated_and_do_not_change_managed_counters(authoring):
    service, project, version = authoring
    for updates in ({"metadata": {"current_chapter": 20}}, {"entities": {}},
                    {"characters": {"Maya": {"state": []}}}, {"plot": {"chapter_summaries": []}}):
        with pytest.raises(ValueError):
            service.update_memory(project, updates, version)
    changed = service.update_memory(project, {
        "characters": {"Maya": {"state": {"location": "Station"}, "knowledge": ["The bell is underground."]}},
        "world": {"rules": ["The bell rings only in rain."]},
        "plot": {"major_events": ["Maya arrives."], "unresolved_threads": ["Who rings the bell?"]},
    }, version)
    state = changed["state"]
    assert state["metadata"]["current_chapter"] == 0
    assert state["characters"]["Maya"]["state"]["location"] == "Station"
    assert state["world"]["rules"] == ["The bell rings only in rain."]
    assert state["plot"]["major_events"][0]["event"] == "Maya arrives."
    resolved = service.update_memory(project, {"plot": {"resolved_threads": ["Who rings the bell?"]}}, changed["state_version"])
    assert resolved["state"]["plot"]["unresolved_threads"] == []


def test_context_reads_committed_chapters_without_model_calls(authoring):
    service, project, version = authoring
    pending = draft(service, project, version)
    service.commit_draft(project, version, pending["revision"], "context")
    context = service.get_context(project, "bell", recent_chapters=1, max_chars=1000)
    assert context["next_chapter"] == 2
    assert context["matches"][0]["chapter"] == 1
    assert "bell" in context["context"]
    assert len(context["context"]) <= 1000
    assert len(json.dumps(context, ensure_ascii=False)) <= 1000
    assert context["recent_chapters"][0]["chapter"] == 1


def test_context_budget_keeps_latest_ending_without_duplicate_full_prose(authoring):
    service, project, version = authoring
    pending = service.save_draft(project, "Long chapter", [
        {"text": "The rain falls. " * 5000 + "LAST CONTINUITY ANCHOR", "summary": "A long rain."}
    ], "A long rain.", version)["draft"]
    service.commit_draft(project, version, pending["revision"], "long")
    result = service.get_context(project, max_chars=2000)
    assert "LAST CONTINUITY ANCHOR" in result["context"]
    assert result["truncated"]
    assert "state" not in result
    assert "text" not in result["recent_chapters"][0]
    assert len(json.dumps(result, ensure_ascii=False)) <= 2000


def test_chapters_are_sorted_numerically(authoring):
    service, project, version = authoring
    directory = service.root / project
    manager = StateManager(str(directory))
    manager.mutate_state("fixture", {}, lambda state: state["metadata"].update(current_chapter=1000))
    for number in (999, 1000):
        (directory / f"chapters/chapter_{number:03d}.md").write_text(f"# Chapter {number}\n\nA bell rings.")
    assert [item["chapter"] for item in service.list_chapters(project)["chapters"]] == [999, 1000]


@pytest.mark.parametrize("change", ["reset", "prune", "edit", "remove"])
def test_receipt_retry_checks_current_chapter_boundary_and_content(authoring, change):
    service, project, version = authoring
    pending = draft(service, project, version)
    receipt = service.commit_draft(project, version, pending["revision"], "historical")
    directory = service.root / project
    chapter_path = directory / "chapters/chapter_001.md"
    manager = StateManager(str(directory))
    assert receipt["source_hash"] == hashlib.sha256(chapter_path.read_bytes()).hexdigest()
    if change == "reset":
        manager.reset_generated()
    elif change == "prune":
        manager.prune_after_chapter(0, 0)
    elif change == "edit":
        chapter_path.write_text("# Chapter 1: Changed\n\nThis is a different chapter.")
    else:
        chapter_path.unlink()
    with pytest.raises(AuthoringConflict, match="previously committed chapter"):
        service.commit_draft(project, version, pending["revision"], "historical")


def test_receipt_retry_derives_path_from_validated_chapter_number(authoring):
    service, project, version = authoring
    pending = draft(service, project, version)
    receipt = service.commit_draft(project, version, pending["revision"], "path")
    manager = StateManager(str(service.root / project))
    receipt_key = hashlib.sha256(b"path").hexdigest()

    def change_stored_path(state):
        state["agent_authoring"]["receipts"][receipt_key]["file"] = "/untrusted/old/location.md"

    manager.mutate_state("fixture", {}, change_stored_path)
    assert service.commit_draft(project, version, pending["revision"], "path")["file"] == receipt["file"]


def test_context_prioritizes_canonical_identity_and_permanent_continuity(authoring):
    service, project, version = authoring
    manager = StateManager(str(service.root / project))

    def continuity(state):
        state["metadata"]["premise"] = "Very long premise detail. " * 5000
        state["metadata"]["premise_step_completed"] = 4
        state["metadata"]["narrative_phase"] = "aftermath"
        state["characters"]["Maya"].update(gender="female", pronouns="she/her", status="dead", aliases=["The Bellkeeper"])
        state["plot"]["legend_memory"].append({"truth": "Maya died beneath the station."})
        state["transitions"].append({"location": "Underground platform", "time": "night", "last_action": "The bell fell silent."})
        StateManager._sync_character_entities_in_state(state)

    manager.mutate_state("fixture", {}, continuity)
    result = service.get_context(project, max_chars=4000)
    context = result["context"]
    for value in ("female", "she/her", '"status":"dead"', "The Bellkeeper", "entities", '"canonical_name":"Maya"', "legend_memory",
                  "Maya died beneath the station.", "transitions", "Underground platform", '"premise_step_completed":4', "aftermath"):
        assert value in context
    assert context.index("she/her") < context.index("Very long premise")
    assert len(json.dumps(result, ensure_ascii=False)) <= 4000
    assert result["truncated"]
