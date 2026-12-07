import hashlib
import json

from pipeline import story_pages
from test_story_pages import Model, wait_for


def scene(name):
    return {"wardrobe": {}, "pages": [{"page_turn_hook": "", "panels": [{
        "size": "large", "shot": "closeup", "angle": "eye_level", "setting": "station",
        "lighting": "daylight", "description": f"A close view of {name}'s thoughtful face.",
        "beat": "ordinary", "focus": "faces", "characters": [{"name": name, "visible_region": "face", "expression": "thoughtful"}],
        "extras": "", "dialogue": []}]}],
        "visual_plan": {"purpose": "A quiet decision is considered.", "treatment": "Use the source-supported facial reaction."},
        "adaptation": {"approach": "direct", "note": "The named speaker is kept distinct."},
        "scene_context": {"transition": "new_scene", "location": "station", "time": "daytime", "reason": "Establish the named people."},
        "continuity": f"{name} waits at the station."}


def project(tmp_path, text="John waits at the station while you listen."):
    (tmp_path / "chapters").mkdir()
    (tmp_path / "chapters" / "chapter_001.md").write_text("# Chapter 1\n\n" + text)
    (tmp_path / "state.json").write_text(json.dumps({"characters": {"Asin": {"role": "main"}, "John": {}, "Rajan": {}}}))
    folder = tmp_path / "story_pages"
    folder.mkdir()
    (folder / "identity_map.json").write_text(json.dumps({"narration": {"pronoun": "you", "character": "Asin"}}))
    return str(tmp_path)


def test_wrong_global_cast_member_is_rewritten_using_source_identity_context(tmp_path):
    directory = project(tmp_path)
    model = Model(scene("Rajan"), scene("John"))
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and len(model.calls) == 2
    assert "John" in data["pages"][0]["prompt"] and "Rajan" not in data["pages"][0]["prompt"]
    assert "SOURCE IDENTITY BINDINGS" in model.calls[0]["prompt"]
    assert "Correct the character identities" in model.calls[1]["prompt"]


def test_source_invalid_named_cache_and_saved_prefix_are_not_reused(tmp_path):
    directory = project(tmp_path)
    chapters = story_pages._chapters(directory)
    cast = story_pages._page_cast(directory, chapters)
    options = story_pages.settings()
    text = story_pages._scenes(chapters[0][1])[0]
    key = story_pages._hash([story_pages.VERSION, 1, 0, text, cast, options, {}])
    bad = scene("Rajan")
    story_pages.manga._write_json(story_pages._path(directory, "scenes", key + ".json"), bad)
    story_pages.manga._write_json(story_pages._path(directory, "run.json"), {
        "status": "stopped", "settings": options, "source_hash": story_pages._source(chapters, cast, options),
        "scenes": [dict(bad, chapter=1, index=0)], "scenes_done": 1})
    model = Model(scene("John"))
    story_pages.start(directory, lambda: model)
    data = wait_for(directory)
    assert data["status"] == "ready" and len(model.calls) == 1
    assert "Rajan" not in data["pages"][0]["prompt"]


def test_reviewed_child_stage_survives_payload_and_saved_copyable_prompt(tmp_path):
    text = "You hold Sara, a young child, in a quiet room."
    directory = project(tmp_path, text)
    state = json.loads((tmp_path / "state.json").read_text())
    state["characters"]["Sara"] = {}
    (tmp_path / "state.json").write_text(json.dumps(state))
    (tmp_path / "story_pages" / "identity_map.json").write_text(json.dumps({
        "narration": {"pronoun": "you", "character": "Asin"}, "scenes": {"1:1": {
            "present": ["Asin", "Sara"], "mentioned": [], "character_stages": {"Sara": "young_child"},
            "source_sha256": hashlib.sha256(text.encode()).hexdigest()}}}))
    story_pages.start(directory, lambda: Model(scene("Sara")))
    data = wait_for(directory)
    assert data["status"] == "ready"
    assert data["pages"][0]["character_stages"] == {"Sara": "young_child"}
    assert "very young child" in data["pages"][0]["prompt"]
    assert "exact age not specified" in (tmp_path / "story_pages" / "pages" / "page_0001.txt").read_text()
