from copy import deepcopy

import pytest

from pipeline.story_page_recovery import repair_storyboard


def draft(description="Maya waits beside the station window.", *, shot="medium", characters=None):
    return {"wardrobe": {}, "pages": [{"panels": [
        {"description": description, "setting": "station", "shot": shot,
         "characters": characters if characters is not None else [
             {"name": "Maya", "expression": "thoughtful", "pose": "standing", "action": "holding a ticket"}],
         "dialogue": [{"speaker": "Maya", "type": "speech", "text": "We should go."}]}]}]}


def panel(value):
    return value["pages"][0]["panels"][0]


def test_missing_panel_beat_and_focus_are_repaired_without_changing_visible_content():
    raw = draft("  Maya waits beside the window.\nRain strikes the glass.  ")
    original = deepcopy(raw)
    repaired, codes = repair_storyboard(raw)
    assert raw == original
    assert panel(repaired)["beat"] == "ordinary" and panel(repaired)["focus"] == "interaction"
    assert panel(repaired)["description"] == panel(original)["description"]
    assert panel(repaired)["dialogue"] == panel(original)["dialogue"]
    assert panel(repaired)["characters"][0]["visible_region"] == "full"
    assert "pages[0].panels[0].beat.default_ordinary" in codes
    assert "pages[0].panels[0].focus.from_visible_cast" in codes
    panel(repaired)["dialogue"][0]["text"] = "A local edit"
    assert panel(raw)["dialogue"][0]["text"] == "We should go."


def test_vetted_enum_aliases_are_normalized():
    raw = draft()
    panel(raw).update(beat="Lead-in", focus="Face close-up")
    panel(raw)["characters"][0]["visible_region"] = "head"
    raw["scene_context"] = {"transition": "continued", "location": "station", "time": "dusk"}
    repaired, codes = repair_storyboard(raw)
    assert panel(repaired)["beat"] == "before" and panel(repaired)["focus"] == "faces"
    assert panel(repaired)["characters"][0]["visible_region"] == "face"
    assert repaired["scene_context"]["transition"] == "continuation"
    assert any(code.endswith(".beat.alias") for code in codes)


@pytest.mark.parametrize("shot,description,focus,region", [
    ("portrait", "Maya's uncertain expression fills the image.", "faces", "face"),
    ("closeup", "Close on Maya's face beside the station window.", "faces", "face"),
    ("closeup", "Maya's eyes fill the frame.", "faces", "face"),
    ("closeup", "Close on Maya's hands holding a train ticket.", "hands", "hands"),
    ("hands close-up", "Maya holds a train ticket.", "hands", "hands"),
])
def test_explicit_camera_evidence_can_supply_a_supported_visible_region(shot, description, focus, region):
    raw = draft(description, shot=shot)
    repaired, _ = repair_storyboard(raw)
    assert panel(repaired)["focus"] == focus
    assert panel(repaired)["characters"][0]["visible_region"] == region
    assert not panel(repaired)["characters"][0].get("outfit")
    assert not panel(repaired)["characters"][0].get("coverage")


def test_ambiguous_closeup_does_not_hide_body_or_invent_clothing():
    raw = draft("Maya waits beside the bed.", shot="closeup")
    repaired, _ = repair_storyboard(raw)
    assert panel(repaired)["focus"] == "interaction"
    assert panel(repaired)["characters"][0]["visible_region"] == "full"
    assert repaired["wardrobe"] == {}
    assert not panel(repaired)["characters"][0].get("outfit")
    assert not panel(repaired)["characters"][0].get("coverage")


def test_portrait_as_a_background_object_is_not_camera_evidence():
    raw = draft("Maya stands beside a portrait hanging on the wall.", shot="closeup")
    repaired, _ = repair_storyboard(raw)
    assert panel(repaired)["focus"] == "interaction"
    assert panel(repaired)["characters"][0]["visible_region"] == "full"


def test_one_visible_face_does_not_reframe_other_actors_without_evidence():
    raw = draft(characters=[{"name": "Maya", "visible_region": "face", "expression": "uncertain"},
                            {"name": "Arun", "pose": "standing", "action": "checking his ticket"}])
    repaired, _ = repair_storyboard(raw)
    assert panel(repaired)["focus"] == "interaction"
    assert panel(repaired)["characters"][0]["visible_region"] == "face"
    assert panel(repaired)["characters"][1]["visible_region"] == "full"


def test_empty_cast_panel_becomes_environment_without_adding_people_or_objects():
    raw = draft("Rain strikes the station window.", characters=[])
    repaired, _ = repair_storyboard(raw)
    assert panel(repaired)["focus"] == "environment" and panel(repaired)["characters"] == []
    assert panel(repaired)["description"] == "Rain strikes the station window."
    assert repaired["adaptation"]["approach"] == "environment"


def test_missing_context_and_visual_plan_use_only_existing_adapted_setup():
    raw = draft()
    repaired, _ = repair_storyboard(raw)
    assert repaired["scene_context"]["transition"] == "new_scene"
    assert repaired["scene_context"]["location"] == "station"
    assert repaired["scene_context"]["time"] == "not specified"
    assert repaired["visual_plan"]["purpose"] == panel(raw)["description"]
    assert repaired["continuity"] == panel(raw)["description"]


def test_existing_previous_context_does_not_make_same_location_an_automatic_continuation():
    previous = {"location": "station", "time": "morning", "wardrobe": {"Maya": "blue coat"}}
    repaired, _ = repair_storyboard(draft(), previous)
    assert repaired["scene_context"]["transition"] == "unspecified"
    assert repaired["scene_context"]["time"] == "not specified"
    assert not panel(repaired)["characters"][0].get("outfit")


def test_explicit_continuation_may_recover_known_location_time_and_outfit():
    raw = draft()
    panel(raw)["setting"] = ""
    raw["scene_context"] = {"transition": "continuation"}
    previous = {"location": "station platform", "time": "dusk", "wardrobe": {"Maya": "blue coat"}}
    repaired, codes = repair_storyboard(raw, previous)
    assert repaired["scene_context"]["location"] == "station platform"
    assert repaired["scene_context"]["time"] == "dusk"
    assert panel(repaired)["characters"][0]["outfit"] == "blue coat"
    assert any(code.endswith("outfit.from_known_continuation") for code in codes)


def test_current_scene_wardrobe_wins_over_known_previous_clothes():
    raw = draft()
    raw["scene_context"] = {"transition": "continuation"}
    raw["wardrobe"] = {"Maya": "green coat"}
    repaired, _ = repair_storyboard(raw, {"wardrobe": {"Maya": "blue coat"}})
    assert repaired["wardrobe"]["Maya"] == "green coat"
    assert not panel(repaired)["characters"][0].get("outfit")


def test_previous_bedding_is_not_a_new_garment_or_covering():
    raw = draft()
    raw["scene_context"] = {"transition": "continuation"}
    repaired, _ = repair_storyboard(raw, {"wardrobe": {"Maya": "opaque blanket covering chest to feet"}})
    assert not panel(repaired)["characters"][0].get("outfit")
    assert not panel(repaired)["characters"][0].get("coverage")


def test_clothing_is_never_added_to_face_only_frames_even_with_known_wardrobe():
    raw = draft("Face close-up of Maya looking uncertain.")
    raw["scene_context"] = {"transition": "continuation"}
    repaired, _ = repair_storyboard(raw, {"wardrobe": {"Maya": "blue coat"}})
    assert panel(repaired)["characters"][0]["visible_region"] == "face"
    assert not panel(repaired)["characters"][0].get("outfit")


def test_misplaced_transition_moves_to_scene_context_without_losing_its_meaning():
    raw = draft()
    raw["adaptation"] = {"approach": "continuation", "note": "The existing conversation continues."}
    repaired, _ = repair_storyboard(raw, {"location": "station"})
    assert repaired["scene_context"]["transition"] == "continuation"
    assert repaired["adaptation"]["approach"] == "direct"
    assert repaired["adaptation"]["note"] == raw["adaptation"]["note"]


def test_unsafe_words_and_unknown_enums_remain_for_the_full_validator():
    raw = draft("They have sex.")
    panel(raw).update(beat="post-sex", focus="explicit sexual detail")
    panel(raw)["characters"][0]["outfit"] = "nude"
    panel(raw)["dialogue"][0]["text"] = "Explicit sexual dialogue."
    raw["scene_context"] = {"transition": "continuation"}
    repaired, _ = repair_storyboard(raw, {"wardrobe": {"Maya": "blue coat"}})
    assert panel(repaired)["description"] == panel(raw)["description"]
    assert panel(repaired)["dialogue"] == panel(raw)["dialogue"]
    assert panel(repaired)["beat"] == "post-sex" and panel(repaired)["focus"] == "explicit sexual detail"
    assert panel(repaired)["characters"][0]["outfit"] == "nude"


@pytest.mark.parametrize("raw", [None, [], "invalid response", {"pages": None}, {"pages": [{"panels": None}]}])
def test_unrecoverable_container_shapes_are_left_for_validation(raw):
    repaired, codes = repair_storyboard(raw)
    assert repaired == raw and codes == []


def test_structural_repair_is_idempotent():
    raw = draft()
    first, codes = repair_storyboard(raw)
    second, second_codes = repair_storyboard(first)
    assert codes and first == second and second_codes == []


def test_first_scene_incidental_treatment_metadata_is_not_previous_visible_evidence():
    repaired, _ = repair_storyboard(draft(), previous_end={"recent_visual_treatments": []})
    assert repaired["scene_context"]["transition"] == "new_scene"
    assert repaired["scene_context"]["reason"] == "This starts the available adapted page sequence."
    assert repaired["scene_context"]["time"] == "not specified"
