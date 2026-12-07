"""Concrete clothing choices for Local manga's render plans, never story facts.

Identity photographs are deliberately not inspected here. When the scene planner
has only named an abstract dress code, give the renderer actual garments rather
than leaving it to copy the clothes in an identity reference.
"""
import copy
import hashlib
import re


_GARMENT = re.compile(
    r"\b(?:shirts?|t[ -]?shirts?|tops?|sweaters?|sweatshirts?|hoodies?|cardigans?|"
    r"blouses?|trousers|pants|jeans|shorts|skirts?|dresses|dress|gowns?|suits?|"
    r"jackets?|coats?|blazers?|uniforms?|saris?|sarees?|kurtas?|kurtis?|"
    r"tunics?|overalls?|dungarees|robes?|pajamas|pyjamas|onesies|kanduras?|"
    r"camisoles?|vests?|aprons?|bikinis?|swimsuits?|swimwear|boots?|shoes|"
    r"sandals?|scarves|scarf|hijabs?|abayas?|lehenga|sherwani)\b", re.I)
_GENERIC = re.compile(
    r"\b(?:unspecified|ordinary|everyday|normal|appropriate|suitable|typical|"
    r"generic|casual|formal|college|school|student|office|work|clothes|clothing|"
    r"attire|outfit|dress code|same as before|same clothes|not specified|unknown|"
    r"clothed|dressed|casualwear|schoolwear|professional|sporty|regular)\b", re.I)
_COLORS = re.compile(
    r"\b(?:navy|blue|green|teal|olive|grey|gray|charcoal|brown|beige|cream|"
    r"white|black|red|burgundy|maroon|purple|pink|yellow|orange)\b", re.I)
_COLLEGE = re.compile(r"\b(?:college|campus|classroom|university|lecture|school|library)\b", re.I)
_FORMAL = re.compile(r"\b(?:formal|office|meeting|ceremony|wedding|reception|conference)\b", re.I)
_HOME = re.compile(r"\b(?:home|bedroom|living room|kitchen|apartment|lounge)\b", re.I)
_COLD = re.compile(r"\b(?:snow|snowy|winter|freezing|cold outdoors)\b", re.I)
_PALETTE = ("muted blue", "forest green", "burgundy", "slate grey", "muted teal", "ochre")


def is_generic_outfit(value):
    """Whether a description supplies no actual wearable garment to draw.

    An explicit garment such as a school uniform or a blue dress is a real
    source/design constraint, even when some of its details remain unspecified.
    """
    if not isinstance(value, str) or not value.strip():
        return True
    return not _GARMENT.search(value) and bool(_GENERIC.search(value))


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _prior(previous):
    previous = _mapping(previous)
    ending = _mapping(previous.get("ending_context"))
    values = {}
    for value in (previous.get("wardrobe"), ending.get("wardrobe"), ending.get("locked_outfits")):
        values.update(_mapping(value))
    manual = {name: "" for name, value in _mapping(ending.get("locked_outfits")).items() if not value}
    manual.update(_mapping(previous.get("manual_outfits")))
    manual.update(_mapping(ending.get("manual_outfits")))
    return values, manual


def _choice(name, context, generic):
    """A neutral costume design, with no age, gender, role or identity inference."""
    context = context + " " + (generic or "")
    # A source-provided color can still constrain otherwise unspecified attire.
    supplied_color = _COLORS.search(generic or "")
    color = supplied_color.group().lower() if supplied_color else _PALETTE[
        int(hashlib.sha256(name.casefold().encode("utf-8")).hexdigest()[:8], 16) % len(_PALETTE)]
    if _COLD.search(context):
        return f"a {color} zip-front jacket over a long-sleeved cream crew-neck top and dark charcoal trousers"
    if _FORMAL.search(context):
        return f"a {color} long-sleeved collared shirt, buttoned to the collarbone, and dark charcoal trousers"
    if _HOME.search(context) and not _COLLEGE.search(context):
        return f"a {color} long-sleeved cotton crew-neck top and dark grey lounge trousers"
    return f"a {color} long-sleeved crew-neck top covering the torso and dark charcoal trousers"


def resolve_scene_wardrobe(result, previous=None, wardrobe=None):
    """Deep-copy a scene plan and concretize only its vague visible clothing.

    ``previous`` uses Local manga's ``wardrobe`` / ``ending_context`` continuity
    shape. It is carried only for an explicitly continuous scene. ``wardrobe``
    accepts reviewed ``stages`` indexed by each panel's ``wardrobe_stage``, and
    optional ``manual_outfits``. Existing concrete actor outfits are preserved.

    The result belongs only in Local manga's scene/storyboard cache; this helper
    has no filesystem access and must never be used to update canonical cast data.
    """
    scene = copy.deepcopy(result)
    scene_wardrobe = scene.setdefault("wardrobe", {})
    if not isinstance(scene_wardrobe, dict):
        return scene
    generic_defaults = {name for name, value in scene_wardrobe.items() if is_generic_outfit(value)}
    review = _mapping(wardrobe)
    context = _mapping(scene.get("scene_context"))
    continuing = context.get("transition") == "continuation"
    prior, prior_manual = _prior(previous) if continuing else ({}, {})
    current = {name: value for name, value in prior.items() if not is_generic_outfit(value)}
    current.update({name: value for name, value in scene_wardrobe.items() if not is_generic_outfit(value)})
    manual = dict(prior_manual, **_mapping(review.get("manual_outfits")))
    manual.update(_mapping(scene.get("manual_outfits")))
    stages = review.get("stages") if isinstance(review.get("stages"), list) else []
    blocked = set()
    stage_designs = {}

    for page in scene.get("pages", []):
        page_manual = dict(manual, **_mapping(_mapping(_mapping(page.get("context")).get("ending_context")).get("manual_outfits")))
        for panel in page.get("panels", []):
            stage = panel.get("wardrobe_stage", 0)
            locks = _mapping(stages[stage]) if type(stage) is int and 0 <= stage < len(stages) else {}
            setting = " ".join(str(value) for value in (context.get("location", ""), panel.get("setting", "")))
            for actor in panel.get("characters", []):
                name = actor.get("name")
                if not isinstance(name, str) or not name:
                    continue
                region = actor.get("visible_region", {"faces": "face", "hands": "hands"}.get(panel.get("focus"), "full"))
                if region in ("face", "hands") or actor.get("coverage"):
                    continue
                outfit = actor.get("outfit", "")
                if not is_generic_outfit(outfit):
                    current[name] = outfit
                    continue
                # The presence of a key matters: an explicitly empty manual or
                # reviewed state must never be replaced by invented clothes.
                selected = page_manual.get(name) if name in page_manual else locks.get(name) if name in locks else current.get(name)
                authoritative = name in page_manual or name in locks
                if authoritative and not selected:
                    actor["outfit"] = ""
                    blocked.add(name)
                    continue
                if is_generic_outfit(selected):
                    if name in locks and name not in page_manual:
                        marker = stage, name
                        selected = stage_designs.setdefault(marker, _choice(name, setting, selected or outfit or scene_wardrobe.get(name, "")))
                    else:
                        selected = _choice(name, setting, selected or outfit or scene_wardrobe.get(name, ""))
                actor["outfit"] = selected
                current[name] = selected
                if is_generic_outfit(scene_wardrobe.get(name)):
                    scene_wardrobe[name] = selected

    # Generic scene defaults must not fill an explicitly empty body state via
    # the renderer's actor-outfit-or-scene-wardrobe fallback.
    for name in blocked:
        if name in generic_defaults or is_generic_outfit(scene_wardrobe.get(name)):
            scene_wardrobe.pop(name, None)
    return scene
