"""Repair storyboard structure without rewriting its visible creative content.

The caller must run full adaptation/content validation on the result. Unknown
nonempty enum values and unsuitable words are deliberately retained for that
validator; this module never censors draft prose to make a scene pass.
"""
from copy import deepcopy
import re

_BEATS = {"ordinary", "before", "transition", "after"}
_FOCUSES = {"interaction", "faces", "hands", "detail", "environment"}
_REGIONS = {"face", "hands", "upper_body", "full"}
_APPROACHES = {"direct", "interior", "exterior", "doorway", "environment", "time_transition", "conversation"}
_ALIASES = {
    "beat": {"normal": "ordinary", "direct": "ordinary", "lead_in": "before", "setup": "before",
             "prelude": "before", "cutaway": "transition", "bridge": "transition", "ellipsis": "transition",
             "implied": "transition", "aftermath": "after", "follow_up": "after"},
    "focus": {"face": "faces", "face_closeup": "faces", "face_close_up": "faces", "portrait": "faces",
              "hand": "hands", "hand_closeup": "hands", "hands_close_up": "hands", "hand_detail": "hands",
              "details": "detail", "insert": "detail", "scenery": "environment", "setting": "environment",
              "environmental": "environment", "character_interaction": "interaction"},
    "visible_region": {"head": "face", "face_only": "face", "headshot": "face", "portrait": "face",
                       "hand": "hands", "hands_only": "hands", "upperbody": "upper_body", "waist_up": "upper_body",
                       "torso": "upper_body", "fullbody": "full", "full_body": "full", "whole_body": "full"},
    "transition": {"continue": "continuation", "continuing": "continuation", "continued": "continuation",
                   "same_scene": "continuation", "new": "new_scene", "newscene": "new_scene", "scene_change": "new_scene"},
}
_EMPTY_APPEARANCE = {"", "none", "n/a", "not specified", "unspecified", "not visible", "outside frame", "out of frame"}
_COVERING = re.compile(r"\b(?:blanket|duvet|bedding|quilt|comforter|sheet|screen|curtain)\b", re.I)
_FACE_CAMERA = re.compile(
    r"\b(?:face|facial|head)\s+(?:close[- ]?up|portrait)|\b(?:tight|head[- ]and[- ]shoulders)\s+portrait\b|"
    r"\b(?:close[- ]?up|close|tight\s+frame)\s+(?:of|on)\s+[^.!?;]{0,70}\b(?:face|eyes|expression)\b|"
    r"\b(?:face|eyes)\s+(?:fill|fills)\s+(?:the\s+)?frame\b|"
    r"\bonly\s+[^.!?;]{0,35}\bface\s+(?:is\s+)?visible\b", re.I)
_HANDS_CAMERA = re.compile(
    r"\bhands?\s+(?:close[- ]?up|detail)|\b(?:close[- ]?up|close|tight\s+frame)\s+(?:of|on)\s+"
    r"[^.!?;]{0,70}\b(?:hands?|fingers?|palms?)\b|\b(?:hands?|fingers?)\s+(?:fill|fills)\s+(?:the\s+)?frame\b|"
    r"\bonly\s+[^.!?;]{0,35}\bhands?\s+(?:are\s+)?visible\b", re.I)


def _text(value):
    return re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else ""


def _key(value):
    return re.sub(r"[-\s]+", "_", _text(value).casefold())


def _enum(value, kind, allowed):
    key = _key(value)
    if key in allowed:
        return key
    return _ALIASES.get(kind, {}).get(key)


def _missing(value):
    return value is None or value == ""


def _framing(panel, characters):
    """An ambiguous 'closeup' alone is not enough to choose face-only framing."""
    regions = [_enum(character.get("visible_region"), "visible_region", _REGIONS) for character in characters]
    if regions and all(region == "face" for region in regions):
        return "faces", "visible_region"
    if regions and all(region == "hands" for region in regions):
        return "hands", "visible_region"
    shot = _key(panel.get("shot"))
    if shot in ("face_closeup", "face_close_up", "headshot", "portrait", "facial_closeup"):
        return "faces", "shot"
    if shot in ("hand_closeup", "hands_closeup", "hand_close_up", "hands_close_up", "hand_detail"):
        return "hands", "shot"
    description = _text(panel.get("description"))
    if _FACE_CAMERA.search(description):
        return "faces", "description"
    if _HANDS_CAMERA.search(description):
        return "hands", "description"
    if shot in ("detail", "detail_shot", "insert"):
        return "detail", "shot"
    return ("interaction" if characters else "environment"), "visible_cast"


def repair_storyboard(raw, previous_end=None):
    """Return ``(deep_copy_with_structural_repairs, repair_code_list)``.

    Values are derived from the adapted draft and optional validated preceding
    end state. No story prose, models, filesystem state or guessed facts are used.
    Unresolved continuity/body-inclusive setup stays invalid for a model rewrite.
    """
    repaired, codes = deepcopy(raw), []
    if not isinstance(repaired, dict):
        return repaired, codes
    previous = previous_end if isinstance(previous_end, dict) else {}
    has_previous = any(_text(previous.get(key)).casefold() not in _EMPTY_APPEARANCE
                       for key in ("location", "time") if _text(previous.get(key)))
    if isinstance(previous.get("wardrobe"), dict):
        has_previous = has_previous or any(_text(value).casefold() not in _EMPTY_APPEARANCE
                                           for value in previous["wardrobe"].values() if _text(value))
    if isinstance(previous.get("characters"), list):
        has_previous = has_previous or any(_text(value.get("name")) if isinstance(value, dict) else _text(value)
                                           for value in previous["characters"])
    pages = repaired.get("pages")
    if not isinstance(pages, list):
        return repaired, codes
    panels = []
    for pi, page in enumerate(pages):
        if isinstance(page, dict) and isinstance(page.get("panels"), list):
            panels.extend((pi, ni, panel) for ni, panel in enumerate(page["panels"]) if isinstance(panel, dict))
    if not panels:
        return repaired, codes

    def set_value(target, key, value, code):
        if target.get(key) != value:
            target[key] = value
            codes.append(code)

    for pi, ni, panel in panels:
        prefix = f"pages[{pi}].panels[{ni}]"
        beat = _enum(panel.get("beat"), "beat", _BEATS)
        if beat:
            set_value(panel, "beat", beat, prefix + ".beat.alias")
        elif _missing(panel.get("beat")):
            set_value(panel, "beat", "ordinary", prefix + ".beat.default_ordinary")
        characters = [value for value in panel.get("characters", []) if isinstance(value, dict)] if isinstance(panel.get("characters"), list) else []
        focus = _enum(panel.get("focus"), "focus", _FOCUSES)
        if focus:
            set_value(panel, "focus", focus, prefix + ".focus.alias")
        elif _missing(panel.get("focus")) or _key(panel.get("focus")) in ("closeup", "close_up"):
            focus, evidence = _framing(panel, characters)
            set_value(panel, "focus", focus, prefix + ".focus.from_" + evidence)
        for ci, character in enumerate(characters):
            region = _enum(character.get("visible_region"), "visible_region", _REGIONS)
            if region:
                set_value(character, "visible_region", region, prefix + f".characters[{ci}].visible_region.alias")
            elif _missing(character.get("visible_region")):
                region = {"faces": "face", "hands": "hands"}.get(panel.get("focus"), "full")
                set_value(character, "visible_region", region, prefix + f".characters[{ci}].visible_region.from_focus")

    context = repaired.get("scene_context")
    if _missing(context):
        context = {}
        repaired["scene_context"] = context
        codes.append("scene_context.created")
    if isinstance(context, dict):
        current = _text(context.get("location"))
        known_location = next((_text(panel.get("setting")) for _, _, panel in panels if _text(panel.get("setting"))), "")
        transition = _enum(context.get("transition"), "transition", {"continuation", "new_scene", "unspecified"})
        if transition:
            set_value(context, "transition", transition, "scene_context.transition.alias")
        elif _missing(context.get("transition")):
            explicit = repaired.get("scene_transition") or repaired.get("transition")
            adaptation = repaired.get("adaptation")
            if not explicit and isinstance(adaptation, dict):
                explicit = adaptation.get("approach") if _enum(adaptation.get("approach"), "transition", {"continuation", "new_scene"}) else None
            transition = _enum(explicit, "transition", {"continuation", "new_scene"})
            transition = transition or ("new_scene" if not has_previous else "unspecified")
            set_value(context, "transition", transition, "scene_context.transition.from_draft" if explicit else "scene_context.transition.initial_or_unspecified")
        transition = context.get("transition")
        if not current:
            location = known_location or (_text(previous.get("location")) if transition == "continuation" else "")
            if location:
                set_value(context, "location", location, "scene_context.location.from_adapted_setup")
        if _missing(context.get("time")):
            time = next((_text(panel.get("time")) for _, _, panel in panels if _text(panel.get("time"))), "")
            time = time or (_text(previous.get("time")) if transition == "continuation" else "")
            set_value(context, "time", time or "not specified", "scene_context.time.from_setup_or_unspecified")
        if _missing(context.get("reason")):
            reason = "The adapted draft marks this as a continuation." if transition == "continuation" else "This starts the available adapted page sequence." if transition == "new_scene" and not has_previous else "The relation to the preceding scene is not established in the adapted draft."
            set_value(context, "reason", reason, "scene_context.reason.from_transition")

    draft_descriptions = [_text(panel.get("description")) for _, _, panel in panels if _text(panel.get("description"))]
    plan = repaired.get("visual_plan")
    if _missing(plan):
        plan = {}
        repaired["visual_plan"] = plan
        codes.append("visual_plan.created")
    if isinstance(plan, dict):
        if _missing(plan.get("purpose")) and draft_descriptions:
            set_value(plan, "purpose", draft_descriptions[0], "visual_plan.purpose.from_adapted_description")
        if _missing(plan.get("treatment")):
            set_value(plan, "treatment", "Use the existing adapted panels in their supplied order.", "visual_plan.treatment.existing_panel_order")
    adaptation = repaired.get("adaptation")
    if _missing(adaptation):
        adaptation = {}
        repaired["adaptation"] = adaptation
        codes.append("adaptation.created")
    if isinstance(adaptation, dict):
        approach = _key(adaptation.get("approach"))
        if approach in _APPROACHES:
            set_value(adaptation, "approach", approach, "adaptation.approach.alias")
        elif _missing(adaptation.get("approach")) or _enum(approach, "transition", {"continuation", "new_scene"}):
            value = "environment" if all(panel.get("focus") == "environment" for _, _, panel in panels) else "direct"
            set_value(adaptation, "approach", value, "adaptation.approach.from_existing_panels")
        if _missing(adaptation.get("note")):
            set_value(adaptation, "note", "Retain the existing adapted visible moments.", "adaptation.note.existing_moments")
    if _missing(repaired.get("continuity")) and draft_descriptions:
        set_value(repaired, "continuity", draft_descriptions[-1], "continuity.from_last_adapted_description")

    if isinstance(context, dict) and context.get("transition") == "continuation":
        previous_wardrobe = previous.get("wardrobe") if isinstance(previous.get("wardrobe"), dict) else {}
        scene_wardrobe = repaired.get("wardrobe") if isinstance(repaired.get("wardrobe"), dict) else {}
        for pi, ni, panel in panels:
            for ci, character in enumerate(panel.get("characters", [])) if isinstance(panel.get("characters"), list) else []:
                if not isinstance(character, dict) or character.get("visible_region") not in ("upper_body", "full"):
                    continue
                if _text(character.get("outfit")).casefold() not in _EMPTY_APPEARANCE or _text(character.get("coverage")):
                    continue
                if _text(scene_wardrobe.get(character.get("name"))):
                    continue
                outfit = _text(previous_wardrobe.get(character.get("name")))
                if outfit and outfit.casefold() not in _EMPTY_APPEARANCE and not _COVERING.search(outfit):
                    set_value(character, "outfit", outfit, f"pages[{pi}].panels[{ni}].characters[{ci}].outfit.from_known_continuation")
    return repaired, codes
