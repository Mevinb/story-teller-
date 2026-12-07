from copy import deepcopy

import pytest

from pipeline.story_page_wardrobe_future import normalize_future_plan, future_page_policies

SHA = "a" * 64


def source_event(start, kind="source_change", *, outfits=None, actors=None, clear=False):
    return {"kind": kind, "source_ref": {"scene": "20:4", "source_sha256": SHA, "start": start, "end": start + 5},
            "source_verified": True, "outfits": outfits or {}, "actors": actors or [],
            "require_narrow": bool(actors), "clear_outfit": clear}


def raw(**changes):
    return {"20:4": {"source_sha256": SHA, "source_length": 100, "episode_action": "continue",
                      "explicit_outfits": {"Asin": "blue cotton shirt and grey trousers"}, "events": [], **changes}}


def panels(*outfits, face_first=False):
    return {"wardrobe": {}, "pages": [{"panels": [
        {"focus": "faces" if face_first and i == 0 else "interaction", "characters": [{"name": "Asin", "outfit": outfit,
         "visible_region": "face" if face_first and i == 0 else "full"}]} for i, outfit in enumerate(outfits)]}]}


def state_after(policy, panel):
    value = dict(policy["outfits"])
    value.update({name: "" for name in policy["resets"]})
    for change in policy["changes"]:
        if change["panel"] <= panel:
            value[change["name"]] = change["outfit"]
    return value


def test_normalize_keeps_entry_and_exit_separate_and_drops_raw_prose():
    source = raw(events=[source_event(70, "garment_removal", actors=["Asin"], clear=True)],
                 raw_source="PRIVATE EXPLICIT SOURCE", notes=["Carry the source outfit.", "naked body details"])
    before = deepcopy(source)
    normalized = normalize_future_plan(source)["20:4"]
    assert normalized["outfits"] == {"Asin": "blue cotton shirt and grey trousers"}
    assert normalized["resets"] == [] and normalized["ending_resets"] == ["Asin"] and not normalized["ending_outfits"]
    assert "raw_source" not in normalized and "naked" not in normalized["prompt_note"]
    assert normalized["events"][0]["source_ref"] == {"scene": "20:4", "source_sha256": SHA, "start": 70, "end": 75}
    assert source == before


def test_removal_and_redressing_are_not_all_applied_to_the_first_panel():
    row = normalize_future_plan(raw(events=[source_event(60, "garment_removal", actors=["Asin"], clear=True),
        source_event(90, "source_redressing", outfits={"Asin": "same blue cotton shirt and grey trousers"})]))["20:4"]
    result = panels("wrong red dress", "wrong green dress", "wrong pink dress", "wrong black dress")
    before = deepcopy(result)
    policy = future_page_policies(row, result, 300)[0]
    assert state_after(policy, 1)["Asin"] == "blue cotton shirt and grey trousers"
    assert state_after(policy, 2)["Asin"] == "blue cotton shirt and grey trousers"
    assert state_after(policy, 3)["Asin"] == ""
    assert state_after(policy, 4)["Asin"] == "blue cotton shirt and grey trousers"
    assert policy["narrow_panels"] == {"3": ["Asin"]}
    assert all(change["page"] == 300 and change["source"] == SHA for change in policy["changes"])
    assert result == before


def test_unknown_new_day_uses_first_body_visible_choice_once_without_hidden_outfit_claim():
    row = normalize_future_plan(raw(episode_action="reset", explicit_outfits={}, first_look_actors=["Asin"]))["20:4"]
    result = panels("hidden red dress", "plain green shirt and trousers", "random pink dress", face_first=True)
    policy = future_page_policies(row, result, 301)[0]
    assert "Asin" not in state_after(policy, 1)
    assert state_after(policy, 2)["Asin"] == "plain green shirt and trousers"
    assert state_after(policy, 3)["Asin"] == "plain green shirt and trousers"
    assert policy["wardrobe_history"]["Asin"] == "plain green shirt and trousers"


def test_source_cleared_actor_never_chooses_new_clothes_from_model_guesses():
    row = normalize_future_plan(raw(explicit_outfits={}, garment_removal={"Asin": {"clear_outfit": True,
        "source_ref": {"scene": "20:3", "source_sha256": "b" * 64}}}))["20:4"]
    policy = future_page_policies(row, panels("pink dress", "blue suit"), 302)[0]
    assert state_after(policy, 1)["Asin"] == state_after(policy, 2)["Asin"] == ""


def test_previous_locked_episode_and_restored_first_look_are_reused():
    row = normalize_future_plan(raw(explicit_outfits={}, events=[source_event(40, "source_redressing", outfits={"Asin": "same prior survival clothes"})]))["20:4"]
    previous = {"context": {"ending_context": {"wardrobe_episode": "survival", "locked_outfits": {"Asin": ""},
                                               "wardrobe_history": {"Asin": "grey shirt and brown shorts"}}}}
    policy = future_page_policies(row, panels("wrong pink dress", "wrong green dress", "wrong navy suit"), 303, previous)[0]
    assert policy["episode"] == "survival"
    assert state_after(policy, 1)["Asin"] == ""
    assert state_after(policy, 2)["Asin"] == "grey shirt and brown shorts"
    assert state_after(policy, 3)["Asin"] == "grey shirt and brown shorts"


def test_conditional_costumes_and_unverified_or_wrong_source_events_do_not_apply():
    speculative = source_event(20, outfits={"Asin": "red dress"}); speculative["conditional"] = True
    unverified = source_event(30, outfits={"Asin": "yellow suit"}); unverified["source_verified"] = False
    wrong_source = source_event(40, outfits={"Asin": "black gown"}); wrong_source["source_ref"]["source_sha256"] = "b" * 64
    row = normalize_future_plan(raw(conditional_branch=True, events=[speculative, unverified, wrong_source]))["20:4"]
    assert len(row["events"]) == 1 and row["events"][0]["conditional"]
    assert "Hypothetical" in row["prompt_note"]
    policy = future_page_policies(row, panels("wrong dress", "wrong dress"), 304)[0]
    assert state_after(policy, 2)["Asin"] == "blue cotton shirt and grey trousers"


def test_current_coverage_is_scoped_to_its_source_panel_and_not_a_wearable():
    coverage = source_event(70, "visible_coverage")
    coverage["visible_coverage"] = {"Asin": "existing towel around shoulders"}
    row = normalize_future_plan(raw(events=[coverage]))["20:4"]
    policy = future_page_policies(row, panels("a", "b", "c", "d"), 305)[0]
    assert not policy["coverage"] and policy["coverage_panels"] == {"3": {"Asin": "existing towel around shoulders"}}
    assert state_after(policy, 4)["Asin"] == "blue cotton shirt and grey trousers"


def test_reported_source_inconsistency_does_not_block_or_invent_transition():
    row = normalize_future_plan(raw(source_conflict={"note": "Observe linen, then the later white kandura; do not invent a dressing action."}))["20:4"]
    assert row["report_note"].startswith("Observe linen")
    assert future_page_policies(row, panels("wrong red shirt"), 306)


@pytest.mark.parametrize("value", [None, [], {"bad": {}}, {"20:4": {"source_sha256": "wrong"}}])
def test_malformed_review_is_rejected_without_side_effects(value):
    with pytest.raises(ValueError):
        normalize_future_plan(value)
