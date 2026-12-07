"""Deterministic, self-contained continuity headers from adapted page data only.

No source prose, cast identity inference or authoritative state writes are used.
An unchanged room alone never establishes that two scenes are continuous.
"""
import re

_TRANSITIONS = ("continuation", "new_scene", "unspecified")
_BEATS = ("ordinary", "before", "transition", "after")
_FOCUSES = ("interaction", "faces", "hands", "detail", "environment")
_REGIONS = ("face", "hands", "upper_body", "full")
_BEDDING = re.compile(r"\b(?:(opaque|thick|heavy)\s+)?(blanket|duvet|quilt|comforter|sheet|bedding)s?\b", re.I)
_COLLECTIVE = re.compile(r"\b(?:both|the\s+pair|the\s+couple|two\s+(?:adults|people|figures))\b", re.I)
_RANGE = re.compile(
    r"\b(?:from|covering|covers)\s+(?:both\s+)?(?:the(?:ir)?|her|his)?\s*"
    r"(upper\s+chest|chest|shoulders|waist|hips|knees)\s+(?:down\s+)?(?:to|through)\s+"
    r"(?:the(?:ir)?|her|his)?\s*(feet|legs|knees|waist)\b", re.I)


def _text(value, limit=300):
    return re.sub(r"\s+", " ", value).strip()[:limit] if isinstance(value, str) else ""


def _same(a, b):
    return bool(a and b and re.sub(r"[\W_]+", " ", a.casefold()).strip()
                == re.sub(r"[\W_]+", " ", b.casefold()).strip())


def _metadata(value):
    return value if isinstance(value, dict) else {}


def _panels(page):
    return [panel for panel in (page or {}).get("panels", []) if isinstance(panel, dict)]


def _focus(panel):
    value = panel.get("focus")
    return value if value in _FOCUSES else "interaction" if panel.get("characters") else "environment"


def _visible_region(panel, character):
    value = character.get("visible_region")
    return value if value in _REGIONS else {"faces": "face", "hands": "hands"}.get(_focus(panel), "full")


def _hand_detail(value):
    """Drop facial/full-body acting from a hands-only view without inventing a gesture."""
    value = _text(value)
    pieces = re.split(r"\s+(?:while|whilst)\s+", value, flags=re.I)
    visible = []
    for piece in pieces:
        piece = re.sub(r"^(?:standing|sitting|lying|reclining|kneeling)\s+(?:with\s+)?(?=(?:hands|fingers|palms|thumbs|wrists)\b)", "", piece, flags=re.I)
        if re.match(r"^(?:standing|sitting|lying|reclining|kneeling|walking|running|looking|gazing|smiling|frowning|watching)\b", piece, re.I):
            continue
        if piece:
            visible.append(piece)
    return "; ".join(visible)


def _location(page, context, *, ending=False):
    known = [_text(panel.get("setting")) for panel in _panels(page) if _text(panel.get("setting"))]
    if known:
        return known[-1] if ending else known[0]
    return _text(context.get("location"))


def _coverage(text, names=()):
    bedding = _BEDDING.search(text)
    if not bedding:
        return ""
    before, after = text[:bedding.start()], text[bedding.end():]
    # A covered crate beside a folded blanket is not a covered person. Match
    # a direct relationship to bedding, rather than co-occurring keywords.
    before_linked = re.search(
        r"\b(?:under|beneath|underneath|wrapped(?:\s+up)?\s+(?:in|with)|"
        r"covered(?:\s+up)?\s+(?:by|with)|tucked(?:\s+in)?\s+(?:under|beneath))\s+"
        r"(?:(?:an?|the|their|his|her)\s+)?"
        r"(?:(?!(?:and|or|while|beside|near|next|crate|cart|box|table|bench|chair)\b)[\w-]+\s+){0,4}$",
        before, re.I)
    body = r"(?:upper\s+chest|chests?|torsos?|hips|legs|feet|shoulders|bodies|body)"
    targets = r"(?:both|them|him|her|(?:the(?:ir)?|his|her|our)\s+" + body + r"|" + body + r"|(?:the\s+)?(?:pair|couple|people|adults))"
    named = "|".join(re.escape(name) for name in names if name)
    if named:
        targets = "(?:" + targets + "|" + named + ")"
    after_linked = re.match(
        r"^\s+(?:(?:is|was)\s+)?(?:covers?|covering)\s+(?:" + targets +
        r"|from\s+(?:(?:the(?:ir)?|her|his)\s+)?" + body + r")\b", after, re.I)
    drawn_up = re.match(
        r"^\s+(?:(?:is|was)\s+)?(?:drawn|pulled|tucked)\s+up\s+(?:to|around|over)\s+"
        r"(?:(?:the(?:ir)?|her|his)\s+)?" + body + r"\b", after, re.I)
    canonical = re.match(r"^\s+provides body coverage\b", after, re.I)
    if not (before_linked or after_linked or drawn_up or canonical):
        return ""
    noun = " ".join(value.lower() for value in bedding.groups() if value)
    extent = _RANGE.search(text)
    if extent:
        return f"{noun} covering {extent[1].lower()} to {extent[2].lower()}"
    return f"{noun} provides body coverage"


def _panel_coverage(panel, character):
    explicit = _text(character.get("coverage"))
    if explicit:
        return explicit
    own = " ".join(_text(character.get(key)) for key in ("outfit", "coverage", "pose", "action"))
    if _coverage(own, (character.get("name", ""),)):
        return _coverage(own, (character.get("name", ""),))
    names = [_text(char.get("name")) for char in panel.get("characters", []) if isinstance(char, dict)]
    description = _text(panel.get("description"), 1200)
    clauses = re.split(r"(?<=[.!?;])\s+|\s+(?:while|whereas)\s+", description, flags=re.I)
    for clause in clauses:
        coverage = _coverage(clause, names)
        if not coverage:
            continue
        mentioned = [name for name in names if name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", clause, re.I)]
        if character.get("name") in mentioned or _COLLECTIVE.search(clause) or (not mentioned and len(names) == 1):
            return coverage
    return ""


def _known_wardrobe(page, context):
    """Last visible overrides win; bedding removes any earlier scene clothing."""
    ending = _metadata(context.get("ending_context"))
    wardrobe = {}
    for candidate in (context.get("wardrobe"), context.get("ending_wardrobe"), ending.get("wardrobe"), (page or {}).get("wardrobe")):
        if isinstance(candidate, dict):
            wardrobe.update({name: _text(outfit) for name, outfit in candidate.items() if isinstance(name, str) and _text(outfit)})
    for panel in _panels(page):
        for character in panel.get("characters", []):
            if not isinstance(character, dict) or not _text(character.get("name")):
                continue
            name = character["name"]
            if _visible_region(panel, character) in ("face", "hands"):
                continue
            outfit = _text(character.get("outfit"))
            coverage = _panel_coverage(panel, character)
            if outfit:
                wardrobe[name] = outfit
            elif coverage and _coverage(coverage):
                wardrobe[name] = coverage
    saved_ending = _metadata(_metadata((page or {}).get("context")).get("ending_context"))
    if isinstance(saved_ending.get("wardrobe"), dict):
        wardrobe.update({name: _text(value) for name, value in saved_ending["wardrobe"].items() if _text(value)})
    return wardrobe


def _garment(value):
    """Coverage is not a wearable garment in source-verified wardrobe state."""
    value = _text(value)
    return "" if _BEDDING.search(value) else value


def _wardrobe_rule(policy, page):
    """Accept an external, pre-reviewed rule; model page fields cannot unlock it."""
    if not isinstance(policy, dict) or not policy:
        return None
    outfits = policy.get("outfits")
    outfits = {name: _garment(value) for name, value in outfits.items()
               if isinstance(name, str) and _text(name) and isinstance(value, str)} if isinstance(outfits, dict) else {}
    resets = policy.get("resets")
    resets = [name for name in resets if isinstance(name, str) and _text(name)] if isinstance(resets, list) else []
    changes = {}
    for change in policy.get("changes", []) if isinstance(policy.get("changes"), list) else []:
        if not isinstance(change, dict) or change.get("verified") is not True or not _text(change.get("source")):
            continue
        panel, name = change.get("panel"), change.get("name")
        if type(panel) is not int or panel < 1 or panel > len(_panels(page)) or not isinstance(name, str) or not _text(name):
            continue
        if "page" in change and (type(change["page"]) is not int or change["page"] != page.get("number")):
            continue
        if not isinstance(change.get("outfit"), str):
            continue
        changes.setdefault(panel, []).append((name, _garment(change["outfit"])))
    return {"episode": _text(policy.get("episode"), 160), "outfits": outfits, "resets": resets,
            "carry_previous": policy.get("carry_previous", True) is True, "changes": changes}


def build_page_context(page, previous_page=None, scene_context=None, previous_scene_context=None, wardrobe_policy=None):
    """Return JSON-safe context for one page; metadata is already cleaned by the caller.

    ``previous_page`` is the immediately preceding adapted page. A metadata
    transition applies at a scene boundary; later pages in that same scene are
    page continuations. Same-scene pages retain the previous ending outfit;
    a continuing new scene may specify a new scene outfit. Current panel
    overrides win in legacy calls. An external ``wardrobe_policy`` instead
    locks canonical garments until a verified panel change, explicit reset or
    new wardrobe episode. The policy never changes scene/identity facts and
    never makes hidden clothing visible in a closeup.
    """
    scene_context = _metadata(scene_context)
    previous_scene_context = _metadata(previous_scene_context)
    page_context = _metadata(page.get("scene_context")) or _metadata(page.get("context"))
    effective_context = dict(scene_context)
    effective_context.update({key: value for key, value in page_context.items()
                              if key in ("location", "time", "reason") and _text(value)})
    previous = previous_page if isinstance(previous_page, dict) else None
    previous_ending = _metadata(_metadata((previous or {}).get("context")).get("ending_context"))
    previous_ending = previous_ending or _metadata(previous_scene_context.get("ending_context"))
    previous_location = _location(previous, previous_ending or previous_scene_context, ending=True)
    location = _location(page, effective_context)
    current_time = _text(effective_context.get("time"))
    previous_time = _text(previous_ending.get("time") or previous_scene_context.get("time"))
    explicit = scene_context.get("transition", "unspecified")
    explicit = explicit if explicit in _TRANSITIONS else "unspecified"
    same_scene = bool(previous and page.get("chapter") is not None and page.get("scene") is not None
                      and page.get("chapter") == previous.get("chapter") and page.get("scene") == previous.get("scene"))
    page_transition = page_context.get("transition", "unspecified")
    changed_area = bool(previous and location and previous_location and not _same(location, previous_location))
    if not previous:
        transition = "new_scene" if page_transition == "new_scene" or explicit == "new_scene" else "unspecified"
    elif page_transition in ("continuation", "new_scene"):
        transition = page_transition
    elif not same_scene and explicit in ("continuation", "new_scene"):
        transition = explicit
    elif changed_area:
        transition = "new_scene"
    elif same_scene:
        transition = "continuation"
    else:
        transition = "unspecified"
    prior_number = previous.get("number") if previous else None
    prior_marker = f"previous page {prior_number}" if prior_number is not None else "previous scene/page"
    if transition == "continuation":
        continuity_label = f"Continuing from {prior_marker}" + (" within the same scene." if same_scene else " into this scene.")
    elif transition == "new_scene":
        continuity_label = "Starting a new scene" + (f" after {prior_marker}." if previous else ".")
        if changed_area:
            continuity_label += f" Establish the change from {previous_location} to {location}."
    else:
        continuity_label = (f"Continuity from {prior_marker} is unspecified; uninterrupted action is not established."
                            if previous else "First available page; continuity with any earlier scene is unspecified.")
    if transition == "continuation":
        location = location or previous_location
        current_time = current_time or previous_time
    rule = _wardrobe_rule(wardrobe_policy, page)
    carry_previous = bool(rule and rule["carry_previous"])
    inherited = _known_wardrobe(previous, previous_scene_context) if transition == "continuation" or same_scene or carry_previous else {}
    if rule and not carry_previous:
        inherited = {}
    wardrobe = _metadata(page.get("wardrobe"))
    panel_contexts = []
    scene_wardrobe = {name: _text(value) for name, value in wardrobe.items() if _text(value)}
    known_wardrobe = {**scene_wardrobe, **inherited} if same_scene else {**inherited, **scene_wardrobe}
    locked_outfits = {}
    changed_outfits = set()
    if rule:
        known_wardrobe = {name: _garment(value) for name, value in known_wardrobe.items()}
        locked_outfits.update(rule["outfits"])
        previous_locked = _metadata(previous_ending.get("locked_outfits"))
        if carry_previous and rule["episode"] and rule["episode"] == previous_ending.get("wardrobe_episode"):
            locked_outfits.update({name: _garment(value) for name, value in previous_locked.items()
                                   if isinstance(name, str) and isinstance(value, str)})
        locked_outfits.update({name: "" for name in rule["resets"]})
        known_wardrobe.update(locked_outfits)
    page_overrides = {}
    last_location = location
    for index, panel in enumerate(_panels(page), 1):
        if rule:
            for name, value in rule["changes"].get(index, []):
                locked_outfits[name] = value
                known_wardrobe[name] = value
                changed_outfits.add(name)
        focus = _focus(panel)
        beat = panel.get("beat") if panel.get("beat") in _BEATS else "ordinary"
        panel_location = _text(panel.get("setting")) or last_location
        last_location = panel_location or last_location
        characters = []
        for character in panel.get("characters", []):
            if not isinstance(character, dict) or not _text(character.get("name")):
                continue
            name = _text(character["name"])
            region = _visible_region(panel, character)
            wardrobe_visible = region in ("upper_body", "full")
            explicit_outfit = _text(character.get("outfit")) if wardrobe_visible else ""
            coverage = _panel_coverage(panel, character) if wardrobe_visible else ""
            prior_outfit = _text(inherited.get(name))
            scene_outfit = _text(wardrobe.get(name))
            fallback = (prior_outfit or scene_outfit) if same_scene else (scene_outfit or prior_outfit)
            carried = page_overrides[name] if name in page_overrides else fallback
            outfit = (explicit_outfit or ("" if coverage else carried)) if wardrobe_visible else ""
            outfit_source = "outside_frame" if not wardrobe_visible else "panel" if explicit_outfit or name in page_overrides else "bedding" if coverage else "previous" if outfit == prior_outfit and outfit else "scene" if outfit else "unspecified"
            locked = rule is not None and name in locked_outfits
            if locked:
                # A guessed panel costume cannot authorize a wardrobe change.
                # Current visible coverage can hide known garments; it cannot
                # replace them in the continuing wardrobe state.
                explicit_outfit = ""
                outfit = locked_outfits[name] if wardrobe_visible and not coverage else ""
                outfit_source = ("outside_frame" if not wardrobe_visible else "coverage" if coverage else
                                 "source_change" if name in changed_outfits else "wardrobe_lock")
            # Previous bedding is continuity knowledge, not automatic coverage
            # for a newly selected body-inclusive composition. Current coverage
            # needs an explicit field or a current person-bedding relationship.
            if not coverage and not explicit_outfit and _coverage(outfit):
                outfit, outfit_source = "", "unspecified"
            expression = _text(character.get("expression")) if region != "hands" else ""
            pose = "" if region == "face" else _hand_detail(character.get("pose")) if region == "hands" else _text(character.get("pose"))
            action = "" if region == "face" else _hand_detail(character.get("action")) if region == "hands" else _text(character.get("action"))
            current = {"name": name, "outfit": outfit, "coverage": coverage, "outfit_source": outfit_source,
                       "visible_region": region, "wardrobe_visible": wardrobe_visible, "expression": expression,
                       "pose": pose, "action": action}
            if locked:
                current["wardrobe_locked"] = True
            characters.append(current)
            if locked:
                known_wardrobe[name] = locked_outfits[name]
            elif coverage or outfit:
                # Real garments remain wardrobe knowledge. A camera obstruction
                # such as a shower screen must never become a wearable outfit.
                if explicit_outfit or outfit:
                    known_wardrobe[name] = explicit_outfit or outfit
                elif not rule and _coverage(coverage):
                    known_wardrobe[name] = coverage
            if explicit_outfit:
                page_overrides[name] = explicit_outfit
            elif coverage:
                # Do not restore an old garment or reuse covering by default in
                # a subsequent panel; its own composition must establish it.
                page_overrides[name] = ""
        panel_contexts.append({"number": index, "location": panel_location, "time": current_time, "characters": characters,
                               "beat": beat, "focus": focus, "extras": _text(panel.get("extras")), "description": _text(panel.get("description"), 400)})
    ending = {"location": last_location, "time": current_time, "wardrobe": known_wardrobe,
              "characters": panel_contexts[-1]["characters"] if panel_contexts else []}
    if rule:
        ending.update(wardrobe_episode=rule["episode"], locked_outfits=dict(locked_outfits))
        history = wardrobe_policy.get("wardrobe_history")
        if isinstance(history, dict):
            ending["wardrobe_history"] = {name: _garment(value) for name, value in history.items()
                                          if isinstance(name, str) and isinstance(value, str) and _garment(value)}
    return {"transition": transition, "continuity_label": continuity_label, "previous_page_number": prior_number,
            "previous_location": previous_location, "location": location, "time": current_time,
            "reason": _text(effective_context.get("reason")), "panels": panel_contexts, "ending_context": ending}


def render_context(context):
    """Return concise lines for ``prompt_lines.extend(render_context(context))``."""
    lines = ["Scene continuity: " + context["continuity_label"],
             "Area/location: " + (context.get("location") or "not specified in the adapted scene") + ".",
             "Time: " + (context.get("time") or "not specified in the adapted scene") + "."]
    if context.get("previous_location"):
        lines.append("Previous page/scene area: " + context["previous_location"] + ".")
    if context.get("reason"):
        lines.append("Transition context: " + context["reason"] + ".")
    for panel in context.get("panels", []):
        prefix = f"Panel {panel['number']}"
        lines.append(f"{prefix} — Beat/framing: {panel.get('beat', 'ordinary')}; {panel.get('focus', 'interaction')}.")
        if panel.get("location"):
            lines.append(f"{prefix} area/location: {panel['location']}.")
        characters = panel["characters"]
        extras = panel.get("extras", "")
        if not characters:
            if extras:
                lines.append(f"{prefix} — Background figures: {extras}.")
            action = panel.get("description") or "no separate character actions are specified in the adapted panel"
            lines.append(f"{prefix} — Actions: {action}")
            continue
        clothing, actions, framing = [], [], []
        for character in characters:
            region = character.get("visible_region", "full")
            if not character.get("wardrobe_visible", True):
                framing.append(f"{character['name']}: {'face-only' if region == 'face' else 'hands-only'}")
            else:
                visible = "; ".join(value for value in (character["outfit"], character["coverage"]) if value)
                clothing.append(f"{character['name']}: {visible or 'not specified; do not invent an outfit'}")
            acting = (["expression: " + character["expression"]] if character.get("expression") else [])
            acting += [value for value in (character["pose"], character["action"]) if value]
            motion = "; ".join(acting)
            missing = "facial expression not specified" if region == "face" else "hand action/pose not specified" if region == "hands" else "pose/action not specified in the adapted panel"
            actions.append(f"{character['name']}: {motion or missing}")
        if framing:
            lines.append(f"{prefix} — Visible framing: " + " | ".join(framing) + ".")
        if clothing:
            lines.append(f"{prefix} — Clothing/coverage: " + " | ".join(clothing) + ".")
        lines.append(f"{prefix} — Actions: " + " | ".join(actions) + ".")
        if extras:
            lines.append(f"{prefix} — Background figures: {extras}. Other clothing and actions follow the adapted panel description.")
    return lines
