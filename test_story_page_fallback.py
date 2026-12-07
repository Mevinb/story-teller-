from copy import deepcopy

import pytest

from pipeline.story_page_fallback import compact_storyboard, partial_storyboards


def specification():
    return {"location": "station platform", "time": "dusk", "transition": "new_scene",
            "purpose": "Maya recognizes the changed map.", "frames": [
                {"beat": "before", "focus": "faces", "description": "Maya's surprised expression fills the frame.",
                 "people": [{"name": "Maya", "expression": "surprised", "action": ""}],
                 "narration": "The coastline had changed."},
                {"beat": "transition", "focus": "hands", "description": "Maya's fingers trace the changed coastline.",
                 "people": [{"name": "Maya", "expression": "", "action": "tracing the coastline"}], "narration": ""},
                {"beat": "after", "focus": "detail", "description": "Rain strikes the established platform window.",
                 "people": [], "narration": ""},
            ]}


def adapted_frame(description="Maya checks the map."):
    return {"size": "medium", "shot": "medium", "angle": "eye_level", "setting": "station platform",
            "lighting": "dusk", "description": description, "beat": "ordinary", "focus": "interaction",
            "characters": [{"name": "Maya", "expression": "thoughtful", "pose": "standing", "action": "checking the map", "outfit": "grey coat"}],
            "extras": "a station porter", "dialogue": [{"speaker": "Maya", "type": "speech", "text": "It changed again."}],
            "seed": 1234, "custom_note": "Keep this adapted camera choice"}


def test_compact_conversion_preserves_supplied_moments_and_builds_complete_schema():
    spec = specification()
    original = deepcopy(spec)
    result = compact_storyboard(spec, ["Maya"])
    assert spec == original and result["wardrobe"] == {}
    panels = result["pages"][0]["panels"]
    assert len(panels) == 3
    assert [panel["description"] for panel in panels] == [frame["description"] for frame in spec["frames"]]
    assert [panel["focus"] for panel in panels] == ["faces", "hands", "detail"]
    assert [panel["beat"] for panel in panels] == ["before", "transition", "after"]
    assert panels[0]["dialogue"] == [{"speaker": "", "type": "narration", "text": "The coastline had changed."}]
    assert panels[1]["dialogue"] == panels[2]["dialogue"] == []
    assert result["visual_plan"]["purpose"] == spec["purpose"]
    assert result["scene_context"]["location"] == spec["location"]
    assert result["scene_context"]["time"] == spec["time"]
    assert result["scene_context"]["transition"] == spec["transition"]
    assert result["adaptation"]["approach"] == "direct" and result["continuity"]
    for panel in panels:
        assert panel["setting"] == spec["location"] and panel["lighting"] == ""
        assert panel["extras"] == ""
        for person in panel["characters"]:
            assert person["outfit"] == person["coverage"] == person["pose"] == ""
    assert "blanket" not in str(result).lower() and "morning" not in str(result).lower()


def test_compact_known_wardrobe_is_copied_only_for_continuation_and_stays_outside_closeups():
    spec = specification()
    previous = {"wardrobe": {"Maya": "blue jacket"}}
    assert compact_storyboard(spec, ["Maya"], previous)["wardrobe"] == {}
    spec["transition"] = "continuation"
    result = compact_storyboard(spec, ["Maya"], previous)
    assert result["wardrobe"] == previous["wardrobe"]
    assert all(not person["outfit"] and not person["coverage"] for panel in result["pages"][0]["panels"] for person in panel["characters"])
    result["wardrobe"]["Maya"] = "A local edit"
    assert previous["wardrobe"]["Maya"] == "blue jacket"


def test_missing_time_is_unknown_instead_of_an_invented_later_morning():
    spec = specification()
    del spec["time"]
    result = compact_storyboard(spec, ["Maya"])
    assert result["scene_context"]["time"] == "not specified"
    assert "morning" not in str(result).lower()


@pytest.mark.parametrize("value", [None, [], "invalid", 123])
def test_compact_rejects_non_object_specifications(value):
    with pytest.raises(ValueError, match="object"):
        compact_storyboard(value, ["Maya"])


@pytest.mark.parametrize("key,value", [
    ("location", ""), ("location", None), ("frames", None), ("frames", {}), ("frames", []),
    ("frames", [{"focus": "environment"}] * 4), ("transition", "unspecified"), ("purpose", ""),
])
def test_compact_rejects_incomplete_required_scene_shape(key, value):
    spec = specification()
    spec[key] = value
    with pytest.raises(ValueError):
        compact_storyboard(spec, ["Maya"])


@pytest.mark.parametrize("frame", [
    None,
    {"beat": "ordinary", "focus": "environment", "description": ""},
    {"beat": "bad beat", "focus": "environment", "description": "The platform window."},
    {"beat": "ordinary", "focus": "unsupported", "description": "The platform window."},
    {"beat": "ordinary", "focus": "faces", "description": "A face closeup.", "people": []},
    {"beat": "ordinary", "focus": "faces", "description": "A face closeup.", "people": [{"name": "Lena", "expression": "thoughtful"}]},
    {"beat": "ordinary", "focus": "faces", "description": "A face closeup.", "people": ["Maya"]},
    {"beat": "ordinary", "focus": "faces", "description": "A face closeup.", "people": [{"name": "Maya", "action": "holding a map"}]},
    {"beat": "ordinary", "focus": "hands", "description": "A hand closeup.", "people": [{"name": "Maya", "expression": "thoughtful"}]},
    {"beat": "transition", "focus": "environment", "description": "The platform window.", "people": [{"name": "Maya"}]},
    {"beat": "transition", "focus": "detail", "description": "The platform window.", "people": "Maya"},
])
def test_compact_rejects_invalid_frames_names_and_visible_acting(frame):
    spec = specification()
    spec["frames"] = [frame]
    with pytest.raises(ValueError):
        compact_storyboard(spec, ["Maya"])


def test_compact_does_not_censor_explicit_text_for_a_caller_that_must_validate_it():
    spec = specification()
    spec["frames"] = [{"beat": "transition", "focus": "environment", "description": "They have sex.", "people": [],
                       "narration": "Explicit sexual narration."}]
    result = compact_storyboard(spec, ["Maya"])
    panel = result["pages"][0]["panels"][0]
    assert panel["description"] == "They have sex."
    assert panel["dialogue"][0]["text"] == "Explicit sexual narration."


def test_partial_candidates_keep_whole_frames_and_original_order_without_mutation():
    first, second = adapted_frame(), adapted_frame("Maya folds the map.")
    raw = {"wardrobe": {"Maya": "grey coat"}, "pages": [{"panels": [first]}, {"panels": [second]}],
           "scene_context": {"transition": "continuation", "location": "station platform", "time": "dusk"}}
    original = deepcopy(raw)
    candidates = list(partial_storyboards(raw, ["Maya"]))
    assert raw == original and len(candidates) == 2
    assert candidates[0]["pages"][0]["panels"] == [first]
    assert candidates[1]["pages"][0]["panels"] == [second]
    assert candidates[0]["scene_context"]["transition"] == "continuation"
    assert candidates[0]["scene_context"]["time"] == "dusk"
    candidates[0]["pages"][0]["panels"][0]["dialogue"][0]["text"] = "A local edit"
    candidates[0]["wardrobe"]["Maya"] = "A local edit"
    assert raw == original


def test_partial_candidate_never_removes_unsafe_words_inside_its_retained_frame():
    frame = adapted_frame("They have sex.")
    frame["dialogue"][0]["text"] = "Explicit sexual dialogue."
    raw = {"wardrobe": {}, "pages": [{"panels": [frame]}]}
    candidate = next(partial_storyboards(raw, ["Maya"]))
    assert candidate["pages"][0]["panels"][0] == frame
    assert candidate["visual_plan"]["purpose"] == frame["description"]


def test_partial_uses_known_setting_but_skips_frames_without_any_supported_location():
    frame = adapted_frame()
    frame["setting"] = ""
    raw = {"pages": [{"panels": [frame]}]}
    assert list(partial_storyboards(raw, ["Maya"])) == []
    raw["scene_context"] = {"location": "station platform", "time": "dusk", "transition": "new_scene"}
    candidate = next(partial_storyboards(raw, ["Maya"]))
    assert candidate["scene_context"]["location"] == "station platform"
    assert candidate["pages"][0]["panels"][0] == frame


@pytest.mark.parametrize("raw", [None, [], "invalid", {"pages": None}, {"pages": "invalid"}, {"pages": {"invalid": []}}])
def test_partial_malformed_page_containers_have_no_candidates(raw):
    assert list(partial_storyboards(raw, ["Maya"])) == []


def test_partial_skips_malformed_pages_and_panels_and_retains_later_valid_frames():
    frame = adapted_frame()
    raw = {"pages": [None, {"panels": None}, {"panels": "bad"}, {"panels": {}},
                     {"panels": [None, "bad", frame]}]}
    candidates = list(partial_storyboards(raw, ["Maya"]))
    assert len(candidates) == 1 and candidates[0]["pages"][0]["panels"][0] == frame
