"""Source-reviewed wardrobe locks, independent of model outfit suggestions."""
from copy import deepcopy

import pytest

from pipeline.story_page_context import build_page_context, render_context
from test_story_page_context import character, first_character, page


def policy(**overrides):
    return {"episode": "verified-episode", "outfits": {"Maya": "olive work dress"},
            "carry_previous": True, **overrides}


def text(context):
    return "\n".join(render_context(context))


def test_lock_overrides_guessed_panel_and_scene_clothes_without_mutating_input():
    current = page(wardrobe={"Maya": "blue skirt"}, characters=[character(outfit="red sweater")])
    current["panels"][0]["characters"][0]["age"] = "21"
    before = deepcopy(current)
    context = build_page_context(current, wardrobe_policy=policy())
    actor = first_character(context)
    assert actor["outfit"] == "olive work dress" and actor["outfit_source"] == "wardrobe_lock" and actor["wardrobe_locked"]
    assert context["ending_context"]["wardrobe"] == {"Maya": "olive work dress"}
    assert context["ending_context"]["locked_outfits"] == {"Maya": "olive work dress"}
    assert context["ending_context"]["wardrobe_episode"] == "verified-episode"
    assert "olive work dress" in text(context) and "red sweater" not in text(context) and "blue skirt" not in text(context)
    assert current == before


def test_same_episode_preserves_authorized_change_against_later_scene_defaults():
    first = page(wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="guessed blue suit")])
    approved = policy(changes=[{"panel": 1, "name": "Maya", "outfit": "plain ivory blouse and charcoal skirt",
                                "verified": True, "source": "chapter 7, scene 2"}])
    first["context"] = build_page_context(first, wardrobe_policy=approved)
    assert first_character(first["context"])["outfit_source"] == "source_change"
    second = page(number=2, scene=2, wardrobe={"Maya": "yellow blouse"}, characters=[character(outfit="pink sari")])
    context = build_page_context(second, first, {"transition": "continuation"}, wardrobe_policy=policy())
    assert first_character(context)["outfit"] == "plain ivory blouse and charcoal skirt"
    assert context["ending_context"]["locked_outfits"]["Maya"] == "plain ivory blouse and charcoal skirt"
    assert "pink sari" not in text(context) and "yellow blouse" not in text(context)


def test_location_only_scene_change_preserves_policy_clothes_and_correct_transition():
    previous = page(location="office", wardrobe={"Maya": "grey raincoat"})
    previous["context"] = build_page_context(previous, wardrobe_policy=policy())
    current = page(number=2, chapter=2, scene=4, location="lobby", wardrobe={"Maya": "green sari"}, characters=[character(outfit="navy business suit")])
    context = build_page_context(current, previous, {"transition": "new_scene", "location": "lobby"}, wardrobe_policy=policy())
    assert context["transition"] == "new_scene" and context["location"] == "lobby"
    assert "office to lobby" in context["continuity_label"]
    assert first_character(context)["outfit"] == "olive work dress"
    assert "navy business suit" not in text(context) and "green sari" not in text(context)


@pytest.mark.parametrize("focus", ["faces", "hands"])
def test_closeups_keep_locked_knowledge_without_describing_hidden_clothes(focus):
    current = page(characters=[character(outfit="red sweater")])
    current["panels"][0].update(focus=focus)
    current["panels"][0]["characters"][0].update(expression="thoughtful", action="folding the paper", coverage="opaque blanket")
    current["context"] = build_page_context(current, wardrobe_policy=policy())
    actor = first_character(current["context"])
    assert actor["outfit"] == actor["coverage"] == "" and not actor["wardrobe_visible"]
    assert current["context"]["ending_context"]["locked_outfits"] == {"Maya": "olive work dress"}
    assert "Clothing/coverage" not in text(current["context"]) and "olive" not in text(current["context"])
    wider = build_page_context(page(number=2, wardrobe={"Maya": "new guessed garment"}), current, wardrobe_policy=policy())
    assert first_character(wider)["outfit"] == "olive work dress"


def test_environment_or_missing_actor_keeps_locked_state_without_inventing_visible_people():
    cutaway = page(characters=[])
    cutaway["context"] = build_page_context(cutaway, wardrobe_policy=policy())
    assert not cutaway["context"]["panels"][0]["characters"]
    assert "Clothing/coverage" not in text(cutaway["context"])
    later = build_page_context(page(number=2, wardrobe={}), cutaway, wardrobe_policy=policy())
    assert first_character(later)["outfit"] == "olive work dress"


def test_verified_panel_change_applies_at_exact_panel_then_persists_through_closeup():
    current = page(characters=[character(outfit="blue suit")])
    current["panels"] += [deepcopy(current["panels"][0]), deepcopy(current["panels"][0])]
    current["panels"][1].update(focus="faces")
    current["panels"][1]["characters"][0]["expression"] = "calm"
    approved = policy(changes=[{"panel": 2, "page": 1, "name": "Maya", "outfit": "linen blouse and brown skirt",
                                "verified": True, "source": "chapter 8, scene 3"}])
    context = build_page_context(current, wardrobe_policy=approved)
    assert first_character(context, panel=0)["outfit"] == "olive work dress"
    assert first_character(context, panel=1)["outfit"] == ""
    assert first_character(context, panel=2)["outfit"] == "linen blouse and brown skirt"
    assert first_character(context, panel=2)["outfit_source"] == "source_change"
    assert context["ending_context"]["locked_outfits"]["Maya"] == "linen blouse and brown skirt"


@pytest.mark.parametrize("change", [
    {"verified": False, "source": "chapter 1"}, {"source": "chapter 1"}, {"verified": True, "source": ""},
    {"verified": True, "source": "chapter 1", "panel": 0}, {"verified": True, "source": "chapter 1", "panel": 2},
    {"verified": True, "source": "chapter 1", "page": 2}, {"verified": True, "source": "chapter 1", "panel": True},
    {"verified": True, "source": "chapter 1", "outfit": None},
])
def test_model_suggestions_and_unverified_or_mis_scoped_patches_cannot_change_locked_garments(change):
    patch = {"panel": 1, "name": "Maya", "outfit": "red sweater", **change}
    current = page(characters=[character(outfit="red sweater")])
    context = build_page_context(current, wardrobe_policy=policy(changes=[patch]))
    assert first_character(context)["outfit"] == "olive work dress"
    assert context["ending_context"]["locked_outfits"]["Maya"] == "olive work dress"


def test_verified_empty_outfit_remains_empty_without_falling_back_to_old_clothes():
    current = page(characters=[character(outfit="red sweater")])
    current["panels"][0]["focus"] = "faces"
    approved = policy(changes=[{"panel": 1, "name": "Maya", "outfit": "", "verified": True,
                                "source": "chapter 8, scene 4: wardrobe state cleared"}])
    current["context"] = build_page_context(current, wardrobe_policy=approved)
    assert current["context"]["ending_context"]["wardrobe"]["Maya"] == ""
    assert current["context"]["ending_context"]["locked_outfits"]["Maya"] == ""
    later = build_page_context(page(number=2, wardrobe={"Maya": "yellow shirt"}), current, wardrobe_policy=policy())
    assert first_character(later)["outfit"] == first_character(later)["coverage"] == ""
    assert "olive work dress" not in text(later) and "yellow shirt" not in text(later)


def test_reset_retains_explicit_empty_known_state_and_new_episode_uses_its_baseline():
    previous = page()
    previous["context"] = build_page_context(previous, wardrobe_policy=policy())
    reset = page(number=2, wardrobe={"Maya": "guessed green dress"})
    reset["context"] = build_page_context(reset, previous, wardrobe_policy=policy(resets=["Maya"]))
    assert reset["context"]["ending_context"]["wardrobe"] == {"Maya": ""}
    still_clear = build_page_context(page(number=3), reset, wardrobe_policy=policy())
    assert first_character(still_clear)["outfit"] == ""
    new = build_page_context(page(number=4), reset, wardrobe_policy=policy(episode="next-verified-episode", outfits={"Maya": "cream cotton dress"}))
    assert first_character(new)["outfit"] == "cream cotton dress"
    assert new["ending_context"]["wardrobe_episode"] == "next-verified-episode"


def test_explicit_no_carry_resets_prior_verified_change_to_current_canonical_baseline():
    previous = page()
    previous["context"] = build_page_context(previous, wardrobe_policy=policy(changes=[{
        "panel": 1, "name": "Maya", "outfit": "white blouse", "verified": True, "source": "chapter 3"}]))
    current = build_page_context(page(number=2), previous, wardrobe_policy=policy(carry_previous=False))
    assert first_character(current)["outfit"] == "olive work dress"


def test_bedding_is_current_coverage_and_never_a_locked_wearable_or_automatic_later_cover():
    previous = page(description="Maya rests under an opaque blanket.", characters=[character(pose="resting", action="watching the rain")])
    previous["context"] = build_page_context(previous, wardrobe_policy=policy())
    actor = first_character(previous["context"])
    assert actor["outfit"] == "" and actor["coverage"] == "opaque blanket provides body coverage"
    assert previous["context"]["ending_context"]["wardrobe"]["Maya"] == "olive work dress"
    door = page(number=2, description="Maya stands at the door.")
    current = build_page_context(door, previous, wardrobe_policy=policy())
    assert first_character(current)["outfit"] == "olive work dress" and first_character(current)["coverage"] == ""
    assert "blanket" not in text(current)
    invalid_wearable = build_page_context(page(), wardrobe_policy=policy(outfits={"Maya": "opaque blanket"}))
    assert first_character(invalid_wearable)["outfit"] == first_character(invalid_wearable)["coverage"] == ""


def test_unlocked_names_and_no_policy_keep_legacy_creative_override_behavior():
    current = page(wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="red sweater"), character("Lena", outfit="blue jacket")])
    legacy = build_page_context(current)
    assert first_character(legacy)["outfit"] == "red sweater"
    assert build_page_context(current, wardrobe_policy=None) == legacy
    assert build_page_context(current, wardrobe_policy={}) == legacy
    locked = build_page_context(current, wardrobe_policy=policy())
    assert first_character(locked)["outfit"] == "olive work dress"
    assert first_character(locked, index=1)["outfit"] == "blue jacket"
    assert "wardrobe_locked" not in first_character(legacy)


def test_policy_fields_embedded_in_model_page_cannot_authorize_a_change():
    current = page(characters=[character(outfit="red sweater")])
    current["wardrobe_policy"] = policy(outfits={"Maya": "red sweater"})
    context = build_page_context(current, wardrobe_policy=policy())
    assert first_character(context)["outfit"] == "olive work dress"
    assert first_character(build_page_context(current))["outfit"] == "red sweater"
