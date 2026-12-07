"""Vague clothes become render designs without replacing source/manual garments."""
import copy

import pytest

from pipeline.local_manga_wardrobe import is_generic_outfit, resolve_scene_wardrobe


def scene(*outfits, transition="new_scene", location="College classroom"):
    return {"scene_context": {"transition": transition, "location": location},
            "wardrobe": {"Mira": "unspecified ordinary college attire"},
            "pages": [{"panels": [{"setting": location, "wardrobe_stage": 0,
                "characters": [{"name": "Mira", "outfit": outfit, "visible_region": "full", "coverage": ""}]}]}
                for outfit in outfits]}


def actors(result):
    return [actor for page in result["pages"] for panel in page["panels"] for actor in panel["characters"]]


@pytest.mark.parametrize("value", ["", None, "ordinary college attire", "unspecified ordinary clothes",
                                  "casual clothes", "same clothes as before", "fully clothed"])
def test_abstract_outfit_descriptions_are_detected(value):
    assert is_generic_outfit(value)


@pytest.mark.parametrize("value", ["red dress", "school uniform", "blue long-sleeved shirt",
                                  "dark jeans", "navy sari", "white tunic and trousers"])
def test_actual_source_garments_are_not_reclassified_as_generic(value):
    assert not is_generic_outfit(value)


def test_generic_college_clothes_get_one_concrete_scene_design_without_mutating_inputs():
    original = scene("ordinary college attire", "casual clothes", "")
    before = copy.deepcopy(original)
    resolved = resolve_scene_wardrobe(original)
    choices = [actor["outfit"] for actor in actors(resolved)]
    assert len(set(choices)) == 1
    assert "long-sleeved crew-neck top" in choices[0] and "trousers" in choices[0]
    assert "covering the torso" in choices[0]
    assert not is_generic_outfit(choices[0])
    assert resolved["wardrobe"]["Mira"] == choices[0]
    assert resolve_scene_wardrobe(original) == resolved and original == before


def test_existing_scene_garments_and_visible_source_changes_remain_exact():
    original = scene("casual clothes", "White cotton shirt", "casual clothes")
    original["wardrobe"]["Mira"] = "Blue coat and dark trousers"
    resolved = resolve_scene_wardrobe(original)
    assert [actor["outfit"] for actor in actors(resolved)] == [
        "Blue coat and dark trousers", "White cotton shirt", "White cotton shirt"]


def test_continuation_carries_concrete_previous_clothes_and_new_scene_can_choose_its_own():
    previous = {"wardrobe": {"Mira": "Mustard cardigan and charcoal jeans"},
                "ending_context": {"wardrobe": {"Mira": "Mustard cardigan and charcoal jeans"}}}
    continued = resolve_scene_wardrobe(scene("ordinary attire", transition="continuation"), previous)
    assert actors(continued)[0]["outfit"] == "Mustard cardigan and charcoal jeans"
    changed = resolve_scene_wardrobe(scene("ordinary attire", location="Office conference room"), previous)
    assert "collared shirt" in actors(changed)[0]["outfit"]
    assert previous["wardrobe"]["Mira"] == "Mustard cardigan and charcoal jeans"


def test_manual_choices_including_intentional_empty_states_are_authoritative():
    prior = {"ending_context": {"manual_outfits": {"Mira": "Olive cardigan and black trousers"}}}
    result = resolve_scene_wardrobe(scene("ordinary attire", transition="continuation"), prior)
    assert actors(result)[0]["outfit"] == "Olive cardigan and black trousers"
    prior["ending_context"]["manual_outfits"]["Mira"] = ""
    result = resolve_scene_wardrobe(scene("ordinary attire", transition="continuation"), prior)
    assert actors(result)[0]["outfit"] == "" and "Mira" not in result["wardrobe"]


def test_reviewed_stages_keep_garments_and_empty_states_but_concretize_generic_stage():
    original = scene("ordinary attire", "ordinary attire", "ordinary attire")
    for index, page in enumerate(original["pages"]):
        page["panels"][0]["wardrobe_stage"] = index
    review = {"stages": [{"Mira": "ordinary college attire"}, {"Mira": "Red jacket and jeans"}, {"Mira": ""}]}
    saved_review = copy.deepcopy(review)
    result = resolve_scene_wardrobe(original, wardrobe=review)
    values = [actor["outfit"] for actor in actors(result)]
    assert "crew-neck top" in values[0]
    assert values[1:] == ["Red jacket and jeans", ""]
    assert "Mira" not in result["wardrobe"] and review == saved_review


def test_face_hands_and_source_coverage_do_not_gain_invented_clothes():
    original = scene("", "", "")
    values = actors(original)
    values[0]["visible_region"] = "face"
    values[1]["visible_region"] = "hands"
    values[2]["coverage"] = "Opaque blanket covering shoulders to feet"
    assert resolve_scene_wardrobe(original) == original


def test_generic_source_color_is_kept_in_concrete_render_design():
    original = scene("ordinary blue clothes")
    result = resolve_scene_wardrobe(original)
    assert actors(result)[0]["outfit"].startswith("a blue ")


def test_page_manual_empty_choice_cannot_be_filled_from_generic_scene_default():
    original = scene("ordinary college attire", "")
    original["pages"][1]["context"] = {"ending_context": {"manual_outfits": {"Mira": ""}}}
    result = resolve_scene_wardrobe(original)
    assert not is_generic_outfit(actors(result)[0]["outfit"])
    assert actors(result)[1]["outfit"] == "" and "Mira" not in result["wardrobe"]


def test_continuing_source_empty_lock_prevents_replacement_clothing():
    previous = {"ending_context": {"locked_outfits": {"Mira": ""}}}
    result = resolve_scene_wardrobe(scene("casual clothes", transition="continuation"), previous)
    assert actors(result)[0]["outfit"] == "" and "Mira" not in result["wardrobe"]
