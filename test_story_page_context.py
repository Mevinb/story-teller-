from pipeline.story_page_context import build_page_context, render_context


def character(name="Maya", outfit="", pose="standing", action="studying the map"):
    return {"name": name, "outfit": outfit, "pose": pose, "action": action}


def page(number=1, chapter=1, scene=1, location="island archive", wardrobe=None, characters=None, description="A quiet moment beside the window."):
    return {"number": number, "chapter": chapter, "scene": scene, "wardrobe": wardrobe or {},
            "panels": [{"setting": location, "description": description,
                        "characters": characters if characters is not None else [character()]}]}


def first_character(context, panel=0, index=0):
    return context["panels"][panel]["characters"][index]


def test_new_scene_states_area_time_clothing_and_actions():
    context = build_page_context(page(wardrobe={"Maya": "grey raincoat"}), scene_context={
        "transition": "new_scene", "location": "island archive", "time": "late afternoon", "reason": "The archive visit begins"})
    text = "\n".join(render_context(context))
    assert context["transition"] == "new_scene"
    assert "Starting a new scene" in text
    assert "Area/location: island archive" in text and "Time: late afternoon" in text
    assert "Clothing/coverage: Maya: grey raincoat" in text
    assert "Actions: Maya: standing; studying the map" in text


def test_same_scene_continuation_is_self_contained_and_keeps_final_outfit():
    previous = page(wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="blue jacket")])
    previous["context"] = build_page_context(previous, scene_context={"transition": "new_scene", "time": "afternoon"})
    current = page(number=2, wardrobe={"Maya": "grey raincoat"}, characters=[character(action="folding the map")])
    context = build_page_context(current, previous, {"transition": "new_scene"})
    text = "\n".join(render_context(context))
    assert context["transition"] == "continuation"
    assert "Continuing from previous page 1 within the same scene" in text
    assert "Area/location: island archive" in text and "Time: afternoon" in text
    assert "Maya: blue jacket" in text and "folding the map" in text
    assert "grey raincoat" not in text
    assert context["ending_context"]["wardrobe"]["Maya"] == "blue jacket"


def test_explicitly_continued_scene_can_supply_new_wardrobe():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    current = page(number=2, scene=2, wardrobe={"Maya": "green cardigan"})
    context = build_page_context(current, previous, {"transition": "continuation", "location": "island archive", "time": "afternoon"})
    assert context["transition"] == "continuation"
    assert first_character(context)["outfit"] == "green cardigan"
    assert "previous page 1" in context["continuity_label"]


def test_same_room_alone_does_not_prove_a_continuing_scene():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    context = build_page_context(page(number=2, scene=2), previous, {"transition": "unspecified"})
    assert context["transition"] == "unspecified"
    assert first_character(context)["outfit"] == ""
    assert "uninterrupted action is not established" in context["continuity_label"]


def test_different_known_area_marks_legacy_scene_as_new():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    context = build_page_context(page(number=2, scene=2, location="train platform"), previous)
    assert context["transition"] == "new_scene"
    assert first_character(context)["outfit"] == ""
    assert context["previous_location"] == "island archive"
    assert context["location"] == "train platform"


def test_previous_saved_ending_context_provides_location_time_and_final_clothes():
    previous = page(location="", wardrobe={"Maya": "old coat"})
    previous["context"] = {"ending_context": {"location": "archive reading room", "time": "dusk", "wardrobe": {"Maya": "blue jacket"}}}
    context = build_page_context(page(number=2, location=""), previous)
    assert context["location"] == "archive reading room" and context["time"] == "dusk"
    assert first_character(context)["outfit"] == "blue jacket"


def test_current_panel_outfit_change_overrides_previous_state_and_persists_on_page():
    previous = page(wardrobe={"Maya": "old coat"})
    current = page(number=2, wardrobe={"Maya": "old coat"}, characters=[character(outfit="red sweater")])
    current["panels"].append({"setting": "island archive", "description": "Maya reads the map.", "characters": [character(action="reading the map")]})
    context = build_page_context(current, previous)
    assert first_character(context)["outfit"] == "red sweater"
    assert first_character(context, panel=1)["outfit"] == "red sweater"
    assert context["ending_context"]["wardrobe"]["Maya"] == "red sweater"


def test_blanket_coverage_suppresses_old_clothes_and_becomes_ending_state():
    previous = page(location="inn bedroom", wardrobe={"Maya": "raincoat", "Arun": "shirt and trousers"})
    current = page(number=2, location="inn bedroom", wardrobe=previous["wardrobe"],
                   characters=[character(pose="resting", action="meeting Arun's gaze"), character("Arun", pose="resting", action="meeting Maya's gaze")],
                   description="Both rest beneath an opaque blanket covering both from the upper chest to their feet. Only their faces and hands are visible.")
    context = build_page_context(current, previous)
    text = "\n".join(render_context(context))
    assert all(not entry["outfit"] and entry["coverage"] for entry in context["panels"][0]["characters"])
    assert "opaque blanket covering upper chest to feet" in text
    assert "raincoat" not in text and "shirt and trousers" not in text
    assert "opaque blanket" in context["ending_context"]["wardrobe"]["Maya"]


def test_one_person_under_blanket_does_not_change_another_persons_outfit():
    current = page(location="inn bedroom", wardrobe={"Maya": "raincoat", "Arun": "grey shirt"},
                   characters=[character(pose="resting", action="looking at Arun"), character("Arun", action="standing at the window")],
                   description="Maya rests beneath an opaque blanket. Arun stands at the window.")
    context = build_page_context(current)
    assert first_character(context)["outfit"] == "" and first_character(context)["coverage"]
    assert first_character(context, index=1)["outfit"] == "grey shirt"
    assert first_character(context, index=1)["coverage"] == ""


def test_new_character_has_no_invented_clothing_or_identity():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    context = build_page_context(page(number=2, characters=[character(), character("Lena", pose="sitting", action="pointing to the coast")]), previous)
    assert first_character(context)["outfit"] == "grey raincoat"
    assert first_character(context, index=1)["outfit"] == ""
    text = "\n".join(render_context(context))
    assert "Lena: not specified; do not invent an outfit" in text
    assert "Lena: sitting; pointing to the coast" in text
    assert "hair" not in text and "age" not in first_character(context, index=1)


def test_new_scene_discards_prior_coverage_and_uses_its_own_clothing():
    previous = page(location="inn bedroom", description="Maya rests under an opaque blanket.",
                    characters=[character(pose="resting", action="looking toward the window")])
    previous["context"] = build_page_context(previous)
    current = page(number=2, scene=2, location="inn dining room", wardrobe={"Maya": "blue blouse and trousers"})
    context = build_page_context(current, previous, {"transition": "new_scene", "time": "morning"})
    assert first_character(context)["outfit"] == "blue blouse and trousers"
    assert first_character(context)["coverage"] == ""
    assert "opaque blanket" not in "\n".join(render_context(context))


def test_first_page_and_missing_fields_are_explicitly_unspecified():
    current = page(location="", characters=[{"name": "Maya"}])
    context = build_page_context(current)
    text = "\n".join(render_context(context))
    assert context["transition"] == "unspecified"
    assert "First available page" in text
    assert "Area/location: not specified" in text and "Time: not specified" in text
    assert "Clothing/coverage: Maya: not specified" in text and "Actions: Maya: pose/action not specified" in text


def test_environment_page_states_visible_action_without_clothing_assertions():
    text = "\n".join(render_context(build_page_context(page(characters=[]))))
    assert "Beat/framing: ordinary; environment" in text
    assert "Clothing/coverage" not in text
    assert "Actions: A quiet moment beside the window." in text


def test_same_adapted_scene_area_change_establishes_location_and_preserves_final_costume():
    previous = page(location="station platform", wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="blue jacket")])
    previous["context"] = build_page_context(previous, scene_context={"transition": "new_scene"})
    current = page(number=2, location="inn room", wardrobe={"Maya": "grey raincoat"})
    context = build_page_context(current, previous, {"transition": "continuation"})
    text = "\n".join(render_context(context))
    assert context["transition"] == "new_scene"
    assert "Starting a new scene after previous page 1" in text
    assert "Establish the change from station platform to inn room" in text
    assert first_character(context)["outfit"] == "blue jacket"
    assert "Continuing from" not in text


def test_first_available_page_does_not_assert_metadata_continuation_without_previous_evidence():
    context = build_page_context(page(), scene_context={"transition": "continuation", "location": "island archive"})
    assert context["transition"] == "unspecified"
    assert "Continuing from" not in "\n".join(render_context(context))


def test_explicit_page_transition_overrides_same_scene_inference():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    current = page(number=2)
    current["context"] = {"transition": "new_scene", "time": "the following morning", "location": "island archive"}
    context = build_page_context(current, previous, {"transition": "continuation"})
    assert context["transition"] == "new_scene" and context["time"] == "the following morning"


def test_unnamed_background_people_are_not_described_as_an_empty_environment():
    current = page(characters=[], location="train platform", description="A porter carries a suitcase past the waiting crowd.")
    current["panels"][0]["extras"] = "a porter in a navy uniform and several travelers"
    context = build_page_context(current)
    text = "\n".join(render_context(context))
    assert context["panels"][0]["extras"] == current["panels"][0]["extras"]
    assert "Background figures: a porter in a navy uniform and several travelers" in text
    assert "Actions: A porter carries a suitcase past the waiting crowd." in text
    assert "environment-only" not in text and "nobody" not in text


def test_scene_continuation_metadata_outranks_location_wording_difference():
    previous = page(location="station platform", wardrobe={"Maya": "grey raincoat"})
    current = page(number=2, scene=2, location="station platform near track")
    context = build_page_context(current, previous, {
        "transition": "continuation", "location": "platform beside the bench", "time": "dusk",
        "reason": "The conversation continues beside the same platform bench"})
    text = "\n".join(render_context(context))
    assert context["transition"] == "continuation"
    assert "Continuing from previous page 1 into this scene" in text
    assert "Starting a new scene" not in text
    assert "Area/location: station platform near track" in text
    assert first_character(context)["outfit"] == "grey raincoat"


def test_explicit_page_continuation_overrides_location_change_heuristic():
    previous = page(location="station platform", wardrobe={"Maya": "grey raincoat"})
    current = page(number=2, location="platform beside the bench")
    current["context"] = {"transition": "continuation", "time": "dusk"}
    context = build_page_context(current, previous, {"transition": "new_scene"})
    assert context["transition"] == "continuation"
    assert "Continuing from previous page 1" in context["continuity_label"]
    assert first_character(context)["outfit"] == "grey raincoat"


def test_face_only_uses_expression_without_hidden_outfit_coverage_or_body_pose():
    previous = page(wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="blue jacket")])
    previous["context"] = build_page_context(previous)
    current = page(number=2, wardrobe={"Maya": "grey raincoat"}, description="Maya's relieved expression fills the frame.")
    current["panels"][0].update(beat="after", focus="faces")
    current["panels"][0]["characters"][0].update(expression="relieved", pose="standing", action="holding the map",
                                                coverage="opaque blanket")
    context = build_page_context(current, previous)
    visible = first_character(context)
    text = "\n".join(render_context(context))
    assert visible["visible_region"] == "face" and not visible["wardrobe_visible"]
    assert visible["outfit"] == visible["coverage"] == visible["pose"] == visible["action"] == ""
    assert visible["expression"] == "relieved"
    assert "Visible framing: Maya: face-only" in text and "expression: relieved" in text
    assert "Clothing/coverage" not in text
    assert "jacket" not in text and "raincoat" not in text and "blanket" not in text and "standing" not in text
    assert context["ending_context"]["wardrobe"]["Maya"] == "blue jacket"


def test_hands_only_omits_facial_acting_and_full_body_pose():
    previous = page(wardrobe={"Maya": "grey raincoat"})
    current = page(number=2, wardrobe={"Maya": "grey raincoat"}, description="Maya's fingers close around the train ticket.")
    current["panels"][0].update(beat="transition", focus="hands")
    current["panels"][0]["characters"][0].update(expression="relieved", pose="standing with hands clasped",
                                                action="holding the ticket while looking at Arun")
    context = build_page_context(current, previous)
    visible = first_character(context)
    text = "\n".join(render_context(context))
    assert visible["visible_region"] == "hands" and not visible["wardrobe_visible"]
    assert visible["expression"] == visible["outfit"] == visible["coverage"] == ""
    assert visible["pose"] == "hands clasped" and visible["action"] == "holding the ticket"
    assert "hands-only" in text and "holding the ticket" in text
    assert "standing" not in text and "relieved" not in text and "looking at" not in text
    assert "Clothing/coverage" not in text and "raincoat" not in text


def test_later_wide_shot_recovers_known_outfit_after_face_and_hand_closeups():
    wide = page(wardrobe={"Maya": "grey raincoat"}, characters=[character(outfit="blue jacket")])
    wide["context"] = build_page_context(wide)
    face = page(number=2, wardrobe={"Maya": "grey raincoat"}, characters=[{"name": "Maya", "expression": "thoughtful"}])
    face["panels"][0]["focus"] = "faces"
    face["context"] = build_page_context(face, wide)
    hands = page(number=3, wardrobe={"Maya": "grey raincoat"})
    hands["panels"][0]["focus"] = "hands"
    hands["context"] = build_page_context(hands, face)
    later = page(number=4, wardrobe={"Maya": "grey raincoat"})
    context = build_page_context(later, hands)
    assert face["context"]["ending_context"]["wardrobe"]["Maya"] == "blue jacket"
    assert hands["context"]["ending_context"]["wardrobe"]["Maya"] == "blue jacket"
    assert first_character(context)["outfit"] == "blue jacket"
    assert "Clothing/coverage: Maya: blue jacket" in "\n".join(render_context(context))


def test_panel_treatments_are_mixed_and_only_body_inclusive_frames_describe_clothes():
    current = page(wardrobe={"Maya": "grey raincoat"})
    current["panels"] = [
        {"beat": "before", "focus": "faces", "setting": "island archive", "description": "Maya looks uncertain.",
         "characters": [{"name": "Maya", "expression": "uncertain"}]},
        {"beat": "transition", "focus": "hands", "setting": "island archive", "description": "Maya folds the map.",
         "characters": [{"name": "Maya", "action": "folding the map"}]},
        {"beat": "transition", "focus": "environment", "setting": "island archive", "description": "Rain strikes the archive window.",
         "characters": []},
        {"beat": "after", "focus": "interaction", "setting": "island archive", "description": "Maya places the map down.",
         "characters": [character(action="placing the map down")]},
    ]
    context = build_page_context(current)
    assert [(item["beat"], item["focus"]) for item in context["panels"]] == [
        ("before", "faces"), ("transition", "hands"), ("transition", "environment"), ("after", "interaction")]
    text = "\n".join(render_context(context))
    assert text.count("Clothing/coverage:") == 1
    assert "Panel 4 — Clothing/coverage: Maya: grey raincoat" in text
    assert "opaque" not in text and "blanket" not in text


def test_actual_explicit_body_coverage_is_kept_without_inventing_a_blanket():
    current = page(wardrobe={"Maya": "raincoat"})
    current["panels"][0]["characters"][0].update(visible_region="upper_body", coverage="opaque robe held closed")
    context = build_page_context(current)
    visible = first_character(context)
    text = "\n".join(render_context(context))
    assert visible["wardrobe_visible"] and visible["coverage"] == "opaque robe held closed"
    assert visible["outfit"] == "" and "raincoat" not in text and "blanket" not in text


def test_explicit_actor_region_can_differ_from_the_panel_focus():
    current = page(wardrobe={"Maya": "grey raincoat"})
    current["panels"][0]["focus"] = "faces"
    current["panels"][0]["characters"][0]["visible_region"] = "upper_body"
    context = build_page_context(current)
    assert first_character(context)["wardrobe_visible"]
    assert first_character(context)["outfit"] == "grey raincoat"


def test_legacy_panels_keep_their_existing_visible_clothing_and_blanket_choices():
    clothed = build_page_context(page(wardrobe={"Maya": "grey raincoat"}))
    assert clothed["panels"][0]["beat"] == "ordinary" and clothed["panels"][0]["focus"] == "interaction"
    assert first_character(clothed)["visible_region"] == "full"
    assert first_character(clothed)["outfit"] == "grey raincoat"
    covered = build_page_context(page(description="Maya rests beneath an opaque blanket.", characters=[character(pose="resting", action="watching the rain")]))
    assert first_character(covered)["coverage"] == "opaque blanket provides body coverage"
    assert first_character(covered)["wardrobe_visible"]


def test_covered_crate_and_folded_blanket_do_not_become_person_coverage():
    current = page(location="station", wardrobe={"Maya": "grey coat"},
                   description="Maya stands beside a covered crate and a folded blanket on the bench.")
    context = build_page_context(current)
    visible = first_character(context)
    assert visible["outfit"] == "grey coat" and visible["coverage"] == ""
    assert "blanket provides body coverage" not in "\n".join(render_context(context))


def test_blanket_covering_a_prop_is_not_assigned_to_a_person():
    current = page(wardrobe={"Maya": "grey coat"}, description="Maya waits beside a blanket covering a crate.")
    visible = first_character(build_page_context(current))
    assert visible["coverage"] == "" and visible["outfit"] == "grey coat"


def test_moving_from_bed_to_door_does_not_inherit_blanket_coverage():
    previous = page(location="inn bedroom", wardrobe={}, description="Maya rests under an opaque blanket.",
                    characters=[character(pose="resting", action="looking toward the door")])
    previous["context"] = build_page_context(previous)
    current = page(number=2, location="inn bedroom", wardrobe={}, description="Maya stands beside the door.",
                   characters=[character(pose="standing beside the door", action="reaching for the latch")])
    context = build_page_context(current, previous)
    visible = first_character(context)
    assert context["transition"] == "continuation"
    assert visible["outfit"] == visible["coverage"] == ""
    assert "blanket" not in "\n".join(render_context(context))
    assert "opaque blanket" in context["ending_context"]["wardrobe"]["Maya"]


def test_current_person_bedding_relationship_can_establish_actual_coverage_again():
    previous = page(location="inn bedroom", wardrobe={}, description="Maya rests under an opaque blanket.",
                    characters=[character(pose="resting", action="watching the rain")])
    previous["context"] = build_page_context(previous)
    current = page(number=2, location="inn bedroom", wardrobe={}, description="The opaque blanket covers Maya from the chest to her feet.",
                   characters=[character(pose="resting", action="turning toward the window")])
    visible = first_character(build_page_context(current, previous))
    assert visible["outfit"] == "" and visible["coverage"] == "opaque blanket covering chest to feet"


def test_explicit_non_bedding_coverage_is_current_visible_setup_not_a_later_outfit():
    current = page(location="bathroom", wardrobe={}, description="Maya stands behind the shower screen.")
    current["panels"][0]["characters"][0]["coverage"] = "opaque shower screen"
    context = build_page_context(current)
    assert first_character(context)["coverage"] == "opaque shower screen"
    assert first_character(context)["outfit"] == ""
    assert "Maya" not in context["ending_context"]["wardrobe"]
    current["context"] = context
    later = page(number=2, location="bathroom", wardrobe={}, description="Maya reaches for the door.")
    visible = first_character(build_page_context(later, current))
    assert visible["outfit"] == visible["coverage"] == ""


def test_later_panel_does_not_restore_old_scene_clothes_after_bedding_transition():
    current = page(location="inn bedroom", wardrobe={"Maya": "grey raincoat"}, description="Maya rests under an opaque blanket.",
                   characters=[character(pose="resting", action="looking toward the door")])
    current["panels"].append({"setting": "inn bedroom", "description": "Maya reaches for the latch beside the door.",
                              "characters": [character(pose="standing beside the door", action="reaching for the latch")]})
    context = build_page_context(current)
    assert first_character(context)["coverage"] == "opaque blanket provides body coverage"
    assert first_character(context, panel=1)["outfit"] == first_character(context, panel=1)["coverage"] == ""
