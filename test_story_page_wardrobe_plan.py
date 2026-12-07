import copy
import hashlib
import json

import pytest

from pipeline import story_page_wardrobe as wardrobe
from pipeline.story_page_context import build_page_context


SOURCE = "Asin continues the same visit."


def scene(outfit="Navy trousers"):
    return {"wardrobe": {"Asin": outfit}, "continuity": "The visit continues.",
            "pages": [{"panels": [{"description": "Asin waits quietly.", "extras": "", "focus": "interaction", "shot": "medium",
                "characters": [{"name": "Asin", "visible_region": "full", "outfit": outfit, "coverage": "", "expression": "Calm", "pose": "Standing", "action": "Waiting"}],
                "dialogue": [{"speaker": "Asin", "type": "speech", "text": "Keep this lettering."}]}]}]}


def save_plan(root, row):
    folder = root / "story_pages"
    folder.mkdir(exist_ok=True)
    path = folder / "wardrobe_plan.json"
    path.write_text(json.dumps({"version": 1, "scope": {"first_page": 125}, "scenes": {"11:1": row}}))
    return path


def source_rule(**fields):
    return {"source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(), "page_start": 125,
            "episode": "visit", "outfits": {"Asin": "Black skirt"}, "carry_previous": True,
            "prompt_note": "Keep the reviewed skirt during this visit.", **fields}


def reviewed_rule(original, corrected):
    return source_rule(structure_sha256=wardrobe._digest(wardrobe._structure(original)),
        patches=wardrobe._patch_diff(original, corrected), page_policies=[{"episode": "visit", "outfits": {"Asin": "Black skirt"}, "carry_previous": True}])


def test_reviewed_patches_are_idempotent_for_stored_and_validated_scene_shapes(tmp_path):
    original = scene()
    corrected = scene("Black skirt")
    save_plan(tmp_path, reviewed_rule(original, corrected))
    before = copy.deepcopy(original)
    value, policies = wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE, 125)
    assert value == corrected and original == before and policies[0]["page"] == 125
    stored = dict(value, chapter=11, index=0)
    replayed, replay_policies = wardrobe.apply_scene(tmp_path, stored, 11, 1, SOURCE, 125)
    assert replayed == stored and replay_policies == policies


def test_review_guard_never_overwrites_user_edits_or_new_panel_structure(tmp_path):
    original = scene()
    corrected = scene("Black skirt")
    corrected["pages"][0]["panels"][0]["description"] = "Asin waits in the reviewed skirt."
    save_plan(tmp_path, reviewed_rule(original, corrected))
    edited = copy.deepcopy(original)
    edited["pages"][0]["panels"][0]["description"] = "My edited description."
    assert wardrobe.apply_scene(tmp_path, edited, 11, 1, SOURCE, 125) == (edited, [])
    added = copy.deepcopy(original)
    added["pages"][0]["panels"].append(copy.deepcopy(added["pages"][0]["panels"][0]))
    assert wardrobe.apply_scene(tmp_path, added, 11, 1, SOURCE, 125) == (added, [])


def test_lettering_edits_are_preserved_when_clothing_guards_still_match(tmp_path):
    original = scene()
    save_plan(tmp_path, reviewed_rule(original, scene("Black skirt")))
    original["pages"][0]["panels"][0]["dialogue"][0]["text"] = "User revised this line."
    value, _ = wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE, 125)
    assert value["pages"][0]["panels"][0]["dialogue"] == original["pages"][0]["panels"][0]["dialogue"]


def test_source_hash_mismatch_does_not_fall_back_to_previous_locks(tmp_path):
    save_plan(tmp_path, source_rule())
    previous = {"context": {"ending_context": {"wardrobe_episode": "old", "locked_outfits": {"Asin": "Old dress"}}}}
    original = scene()
    assert wardrobe.scene_policy(tmp_path, 11, 1, SOURCE + " Changed.", 125) == {}
    assert wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE + " Changed.", 125, previous_page=previous) == (original, [])
    assert wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE, 124) == (original, [])


def test_plan_read_cache_is_copy_safe_and_refreshes_after_file_change(tmp_path):
    assert wardrobe.read_plan(tmp_path) == {} and wardrobe.cache_signature(tmp_path) is None
    path = save_plan(tmp_path, source_rule())
    first = wardrobe.cache_signature(tmp_path)
    value = wardrobe.read_plan(tmp_path)
    value["scenes"].clear()
    assert wardrobe.scene_policy(tmp_path, 11, 1, SOURCE, 125)
    save_plan(tmp_path, source_rule(outfits={"Asin": "White top"}))
    assert wardrobe.cache_signature(tmp_path) != first
    outside = tmp_path.parent / (tmp_path.name + "-outside.json")
    outside.write_text(path.read_text())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="local project"):
        wardrobe.read_plan(tmp_path)


def test_dynamic_lock_reconciles_wearing_text_but_preserves_held_props_and_photos(tmp_path):
    save_plan(tmp_path, source_rule())
    original = scene()
    original["pages"][0]["panels"][0]["description"] = "Asin is wearing navy trousers. She looks toward the door."
    value, _ = wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE, 125)
    assert value["pages"][0]["panels"][0]["description"] == "Asin is wearing Black skirt. She looks toward the door."
    prop = scene()
    prop["pages"][0]["panels"][0]["description"] = "Asin holds a folded jacket."
    value, _ = wardrobe.apply_scene(tmp_path, prop, 11, 1, SOURCE, 125)
    assert value["pages"][0]["panels"][0]["description"] == "Asin holds a folded jacket."
    photo = scene("White blouse")
    photo["pages"][0]["panels"][0].update(focus="detail", description="A phone screen displays a historical profile photo of Asin in a white blouse.")
    value, _ = wardrobe.apply_scene(tmp_path, photo, 11, 1, SOURCE, 125)
    assert value == photo


def test_unsafe_wardrobe_prose_requests_rewrite_instead_of_silent_mismatch(tmp_path):
    save_plan(tmp_path, source_rule())
    original = scene()
    original["pages"][0]["panels"][0]["characters"][0]["action"] = "Adjusting navy trousers"
    with pytest.raises(ValueError, match="Wardrobe continuity"):
        wardrobe.apply_scene(tmp_path, original, 11, 1, SOURCE, 125)


def test_empty_or_partial_private_lock_uses_narrow_frames_without_new_covering(tmp_path):
    for row in (source_rule(outfits={"Asin": ""}, resets=["Asin"]), source_rule(require_narrow=["Asin"])):
        save_plan(tmp_path, row)
        value, policies = wardrobe.apply_scene(tmp_path, scene(), 11, 1, SOURCE, 125)
        panel = value["pages"][0]["panels"][0]
        assert panel["characters"][0]["visible_region"] == "face"
        assert panel["characters"][0]["outfit"] == panel["characters"][0]["coverage"] == ""
        assert "blanket" not in panel["description"]
        assert panel["dialogue"][0]["text"] == "Keep this lettering."
        page = dict(value["pages"][0], number=125, chapter=11, scene=1, wardrobe=value["wardrobe"])
        context = build_page_context(page, wardrobe_policy=policies[0])
        assert context["panels"][0]["characters"][0]["outfit"] == ""


def test_first_audit_builder_resolves_design_once_and_clears_fake_coverage(tmp_path):
    original = scene("Casual clothes")
    original["pages"][0]["panels"][0]["characters"][0]["coverage"] = "Upper body visible through window"
    original["pages"][0]["panels"][0]["visible_region"] = "full"
    prefix = {"chapter": 1, "index": 0, "pages": [{"panels": []} for _ in range(135)]}
    raw = {"scenes": [prefix, dict(original, chapter=12, index=1)]}
    first = {"episodes": [{"id": "clean_morning_travel", "reason": "Source changes into clean clothes.", "outfits": {"Asin": "Clean casual clothes"}}],
      "scene_sources": [{"chapter": 12, "scene": 2, "source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(), "initial_episode": "clean_morning_travel"}],
      "page_plan": [{"number": 136, "panels": [{"panel": 1, "episode": "clean_morning_travel", "known_outfits_metadata": {"Asin": "Clean casual clothes"}, "character_targets": [{"name": "Asin", "visible_region": "full", "outfit": "Clean casual clothes", "coverage": "Upper body visible through window"}]}]}]}
    plan = wardrobe.build_reviewed_plan(first, {}, raw)
    (tmp_path / "story_pages").mkdir()
    (tmp_path / "story_pages/wardrobe_plan.json").write_text(json.dumps(plan))
    value, policies = wardrobe.apply_scene(tmp_path, original, 12, 2, SOURCE, 136)
    actor = value["pages"][0]["panels"][0]["characters"][0]
    assert actor["coverage"] == "" and actor["outfit"] == "Plain light-grey cotton top and dark full-length trousers"
    assert policies[0]["changes"][0]["verified"] is True
    assert raw["scenes"][0] == prefix and plan["summary"]["pages"] == 1
