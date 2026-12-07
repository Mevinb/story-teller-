"""Whole-source coverage and durable, visible cached-prefix resumption."""
import fcntl
import json
import os
import threading

import pytest

from pipeline import story_pages
from test_story_pages import Model, adapted, project, wait_for


def test_discovery_matches_reader_txt_fallback_and_deduplicates_numeric_ids(tmp_path):
    directory = project(tmp_path)
    chapters = tmp_path / "chapters"
    (chapters / "chapter_001.txt").write_text("This legacy duplicate must not be adapted.")
    (chapters / "chapter_1.md").write_text("This noncanonical duplicate must not be adapted.")
    (chapters / "chapter_003.txt").write_text("# Chapter 3: Arrival\n\nThey arrive by train.")
    (chapters / "chapter_000.md").write_text("No chapter zero.")
    (chapters / "chapter_notes.md").write_text("No numbered chapter.")
    values = story_pages._chapters(directory)
    assert [number for number, _ in values] == [1, 2, 3]
    assert "They meet at the station" in values[0][1]
    assert values[2][1].startswith("# Chapter 3: Arrival")
    model = Model()
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and len(model.calls) == 4
    assert [row["number"] for row in data["chapter_coverage"]] == [1, 2, 3]
    assert all(row["status"] == "complete" for row in data["chapter_coverage"])


def test_idle_manifest_lists_every_pending_and_empty_chapter_without_creating_exports(tmp_path):
    directory = project(tmp_path)
    (tmp_path / "chapters/chapter_003.md").write_text("# Chapter 3: Empty\n\n")
    data = story_pages.payload(directory)
    assert data["status"] == "idle" and data["chapters"] == 3 and data["chapters_done"] == 0
    assert [(row["number"], row["status"], row["scenes_total"], row["scenes_done"], row["pages"])
            for row in data["chapter_coverage"]] == [(1, "pending", 2, 0, 0), (2, "pending", 1, 0, 0), (3, "empty", 0, 0, 0)]
    assert data["chapter_coverage"][2]["title"] == "Chapter 3: Empty"
    assert data["empty_chapters"] == [3] and data["scenes_total"] == 3
    assert not (tmp_path / "story_pages").exists()


def test_resume_keeps_saved_prefix_pages_and_counts_visible_without_duplicate_appends(tmp_path, monkeypatch):
    directory = project(tmp_path)
    entered, release = threading.Event(), threading.Event()
    story_pages.start(directory, lambda: Model(gate=release, entered=entered))
    try:
        assert entered.wait(3)
        story_pages.stop(directory)
    finally:
        release.set()
    first = wait_for(directory)
    assert first["scenes_done"] == 1 and first["status"] == "stopped"
    path = tmp_path / "story_pages/pages/page_0001.txt"
    before = path.read_bytes(), path.stat().st_mtime_ns
    entered, release = threading.Event(), threading.Event()
    model = Model(gate=release, entered=entered)
    persist = story_pages._persist_prompts
    observed = []
    def tracked(root, data):
        assert path.is_file()
        observed.append((data["scenes_done"], len(data["pages"])))
        persist(root, data)
        assert path.is_file()
    monkeypatch.setattr(story_pages, "_persist_prompts", tracked)
    started = story_pages.start(directory, lambda: model)
    try:
        assert started["scenes_done"] >= 1
        assert entered.wait(3)
        partial = story_pages.payload(directory)
        assert partial["scenes_done"] == 1 and len(partial["pages"]) == 1
        assert partial["chapter"] == 1 and partial["scene"] == 2
        assert partial["chapter_coverage"][1]["status"] == "pending"
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before
        assert "grey raincoat" in model.calls[0]["prompt"]
    finally:
        release.set()
    finished = wait_for(directory)
    assert finished["status"] == "ready" and finished["scenes_done"] == 3
    assert finished["chapters_done"] == 2 and len(model.calls) == 2
    assert all(saved >= 1 and pages >= 1 for saved, pages in observed)
    raw = story_pages.status(directory)
    assert [(scene["chapter"], scene["index"]) for scene in raw["scenes"]] == [(1, 0), (1, 1), (2, 0)]


def test_matching_valid_run_prefix_survives_missing_cache_files(tmp_path):
    directory = project(tmp_path)
    story_pages.start(directory, Model)
    complete = wait_for(directory)
    for path in (tmp_path / "story_pages/scenes").glob("*.json"):
        path.unlink()
    started = story_pages.start(directory, lambda: pytest.fail("The matching saved run should not need model requests"))
    assert started["scenes_done"] == 3
    assert wait_for(directory)["pages"] == complete["pages"]


def test_new_chapter_during_generation_is_pending_and_never_claims_whole_story_complete(tmp_path):
    directory = project(tmp_path)
    entered, release = threading.Event(), threading.Event()
    model = Model(gate=release, entered=entered)
    story_pages.start(directory, lambda: model)
    try:
        assert entered.wait(3)
        (tmp_path / "chapters/chapter_003.txt").write_text("# Chapter 3\n\nThey reach the inn.")
    finally:
        release.set()
    partial = wait_for(directory)
    assert partial["status"] == "stopped" and partial["phase"] == "source_changed" and partial["stale"]
    assert partial["chapters"] == 3 and partial["scenes_total"] == 4 and partial["scenes_done"] == 3
    assert partial["chapter_coverage"][-1] == {"number": 3, "title": "Chapter 3", "status": "pending", "scenes_done": 0, "scenes_total": 1, "pages": 0}
    assert all(row["status"] == "stale" for row in partial["chapter_coverage"][:-1])
    assert "Chapter 3: pending" in story_pages.export_text(partial)
    resumed = Model()
    started = story_pages.start(directory, lambda: resumed)
    assert started["scenes_done"] >= 3
    final = wait_for(directory)
    assert final["status"] == "ready" and final["chapters_done"] == 3 and len(resumed.calls) == 1


def test_legacy_ready_state_with_missing_scene_reports_incomplete(tmp_path):
    directory = project(tmp_path)
    cast = story_pages.manga.read_cast(directory)
    scene = story_pages._validate(adapted(), cast)
    state = {"status": "ready", "settings": story_pages.settings(),
             "source_hash": story_pages._source(story_pages._chapters(directory), cast, story_pages.settings()),
             "scenes": [{"chapter": 1, "index": 0, **scene}]}
    data = story_pages._payload(directory, state)
    assert data["status"] == "stopped" and data["phase"] == "incomplete"
    assert data["scenes_done"] == 1 and data["scenes_total"] == 3
    assert data["chapter_coverage"][0]["status"] == "in_progress" and data["chapter_coverage"][1]["status"] == "pending"


def test_worker_file_lock_prevents_duplicate_process_ownership_and_releases_after_finish(tmp_path):
    directory = project(tmp_path)
    folder = tmp_path / "story_pages"
    folder.mkdir()
    descriptor = os.open(folder / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(ValueError, match="another worker"):
            story_pages.start(directory, lambda: pytest.fail("A second process must not generate"))
        assert directory not in story_pages._RUNNING and not (folder / "run.json").exists()
    finally:
        os.close(descriptor)
    story_pages.start(directory, Model)
    assert wait_for(directory)["status"] == "ready"
    descriptor = os.open(folder / "worker.lock", os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


def test_txt_source_changes_mark_existing_output_stale(tmp_path):
    directory = project(tmp_path)
    chapter = tmp_path / "chapters/chapter_002.md"
    chapter.rename(chapter.with_suffix(".txt"))
    story_pages.start(directory, Model)
    assert wait_for(directory)["status"] == "ready"
    chapter.with_suffix(".txt").write_text("# Chapter 2\n\nThe station is closed.")
    result = story_pages.payload(directory)
    assert result["stale"] and result["status"] == "stopped"
    assert all(row["status"] == "stale" for row in result["chapter_coverage"])


def test_manifest_does_not_copy_unsuitable_source_title_into_export(tmp_path):
    directory = project(tmp_path)
    (tmp_path / "chapters/chapter_003.md").write_text("# Explicit sex scene\n\nThey wait by the window.")
    result = story_pages.payload(directory)
    assert result["chapter_coverage"][-1]["title"] == "Chapter 3"
    assert "Explicit sex scene" not in json.dumps(result)
