"""Read-only, source-hashed wardrobe rules and guarded reviewed corrections.

Scene numbers are one-based. Plans live in story_pages/wardrobe_plan.json.
Only the caller persists plans/results; this module never writes project data.
"""
import copy
import hashlib
import json
from pathlib import Path
import re

_CACHE = {}
_MIN_PAGE = 125
_REGIONS = ("face", "hands", "upper_body", "full")
_PANEL_FIELDS = ("description", "extras", "focus", "shot", "angle")
_CHAR_FIELDS = ("outfit", "coverage", "visible_region", "pose", "action", "expression")
_COVER = re.compile(r"\b(?:blanket|duvet|sheet|towel|robe|screen)\b", re.I)
_PLACEHOLDER = re.compile(r"^(?:full(?: body)?(?: visible)?|upper[ _-]body(?: visible)?|shoulders? up|face(?: only)?|hands?(?: only)?|hands? and forearms?(?: only)?)$", re.I)
_PHOTO = re.compile(r"\b(?:profile (?:photo|picture)|photo(?:graph)?|phone screen|screen (?:shows|displays)|mannequins?)\b", re.I)
_PROP = re.compile(r"\b(?:hold(?:s|ing)?|held|carr(?:y|ies|ying)|fold(?:s|ing|ed)?|plac(?:e|es|ing)|discard(?:s|ed|ing)?|pile|on the floor|back seat)\b", re.I)
_GARMENTS = re.compile(r"\b(?:trousers|pants|jeans|skirt|lehenga|dress|gown|jacket|blazer|shirt|top|bra|pajamas|pyjamas|loungewear|uniform|onesie|sari|saree|coat|camisole|kandura|bikini|apron|shorts|scarf|boots)\b", re.I)
_BOUNDARY = re.compile(r"(?:^|[.!?]\s+)(?:The next (?:morning|day)|Next (?:morning|day)|(?:One|Two|Three|Six|\d+) (?:days?|weeks?|months?|years?) later|You (?:changed into|put on|got dressed|started undressing|took off))\b", re.I)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _content(result):
    return {key: value for key, value in result.items() if key not in ("chapter", "index", "wardrobe_policy", "page_policies")}


def _structure(result):
    return [[{"names": [char.get("name") for char in panel.get("characters", [])],
              "speakers": [(line.get("speaker"), line.get("type")) for line in panel.get("dialogue", [])]}
             for panel in page.get("panels", [])] for page in result.get("pages", [])]


def _loaded_plan(project_dir):
    root = Path(project_dir).resolve()
    path = root / "story_pages" / "wardrobe_plan.json"
    if not path.exists() and not path.is_symlink():
        return {}
    if path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Wardrobe plan must use a local project file.")
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _CACHE:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            raise ValueError("Wardrobe plan must contain a JSON object.") from None
        if not isinstance(data, dict):
            raise ValueError("Wardrobe plan must contain a JSON object.")
        if len(_CACHE) > 16:
            _CACHE.clear()
        _CACHE[key] = data
    return _CACHE[key]


def read_plan(project_dir):
    return copy.deepcopy(_loaded_plan(project_dir))


def cache_signature(project_dir):
    plan = _loaded_plan(project_dir)
    return _digest(plan) if plan else None


def scene_policy(project_dir, chapter, scene, source_text, global_start_number=None):
    if type(chapter) is not int or type(scene) is not int or chapter < 1 or scene < 1:
        return {}
    plan = _loaded_plan(project_dir)
    rows = plan.get("scenes", {})
    value = rows.get(f"{chapter}:{scene}") if isinstance(rows, dict) else None
    if not isinstance(value, dict) or not isinstance(source_text, str):
        return {}
    if value.get("source_sha256") != hashlib.sha256(source_text.encode()).hexdigest():
        return {}
    start = global_start_number if global_start_number is not None else value.get("page_start")
    minimum = max(_MIN_PAGE, int(plan.get("scope", {}).get("first_page", _MIN_PAGE)))
    if type(start) is not int or start < minimum:
        return {}
    return copy.deepcopy(value)


def _allowed_path(path):
    if path in (["wardrobe"], ["continuity"], ["visual_plan", "purpose"], ["visual_plan", "treatment"]):
        return True
    if len(path) == 5 and path[0] == "pages" and type(path[1]) is int and path[2] == "panels" and type(path[3]) is int:
        return path[4] in _PANEL_FIELDS
    return (len(path) == 7 and path[0] == "pages" and type(path[1]) is int and path[2] == "panels" and type(path[3]) is int
            and path[4] == "characters" and type(path[5]) is int and path[6] in _CHAR_FIELDS)


def _get(result, path):
    value = result
    try:
        for key in path:
            value = value[key]
        return True, value
    except (KeyError, TypeError, IndexError):
        return False, None


def _apply_patches(result, row):
    patches = row.get("patches", [])
    if row.get("structure_sha256") and _digest(_structure(result)) != row["structure_sha256"]:
        return False
    # Atomic across the scene: a changed free-text/wardrobe field is a user edit,
    # not permission to apply half of a formerly reviewed reframing operation.
    for patch in patches:
        path = patch.get("path", [])
        if not _allowed_path(path):
            return False
        exists, current = _get(result, path)
        before = patch.get("before")
        after = patch.get("after")
        if current not in (before, after) or (not exists and patch.get("before_exists", True)):
            return False
    for patch in patches:
        path = patch["path"]
        parent = result
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = copy.deepcopy(patch.get("after"))
    return True


def _page_policy(value, number):
    policy = copy.deepcopy(value)
    policy["page"] = number
    for change in policy.get("changes", []):
        change["page"] = number
    return policy


def _previous_policy(previous_page):
    ending = (previous_page or {}).get("context", {}).get("ending_context", {})
    locked = ending.get("locked_outfits")
    if not isinstance(locked, dict) or not locked:
        return None
    return {"episode": ending.get("wardrobe_episode", "continued_wardrobe"), "outfits": copy.deepcopy(locked),
            "resets": [name for name, value in locked.items() if not value], "carry_previous": True,
            "prompt_note": "Continue the established wardrobe; a room or camera change alone does not change clothing."}


def _narrow(panel):
    panel.update(focus="faces", shot="closeup")
    names = []
    for actor in panel.get("characters", []):
        names.append(actor["name"])
        actor.update(visible_region="face", outfit="", coverage="", pose="", action="")
        if not actor.get("expression") or "not visible" in actor["expression"].lower():
            actor["expression"] = "Quiet and attentive"
    panel["description"] = "Close-up " + ("portraits of " if len(names) > 1 else "of ") + " and ".join(names) + ", showing their expressions in the established setting."
    panel["extras"] = ""


def _normalize_live(result, policies):
    """Apply source-only locks to new output; props/photos are never recostumed."""
    for page, policy in zip(result.get("pages", []), policies):
        locked = dict(policy.get("outfits", {}))
        locked.update({name: "" for name in policy.get("resets", [])})
        changes = {}
        for change in policy.get("changes", []):
            if change.get("verified") is True:
                changes.setdefault(change["panel"], []).append(change)
        for index, panel in enumerate(page.get("panels", []), 1):
            for change in changes.get(index, []):
                locked[change["name"]] = change["outfit"]
            if _PHOTO.search(panel.get("description", "")) and panel.get("focus") in ("detail", "environment"):
                continue
            for actor in panel.get("characters", []):
                region = actor.get("visible_region", {"faces": "face", "hands": "hands"}.get(panel.get("focus"), "full"))
                if region in ("face", "hands"):
                    actor.update(outfit="", coverage="")
                    continue
                name = actor.get("name")
                narrow = policy.get("narrow_panels", {}).get(str(index), policy.get("require_narrow", []))
                if name in narrow:
                    _narrow(panel)
                    break
                if name not in locked:
                    continue
                outfit = locked[name]
                coverage = actor.get("coverage", "")
                allowed_cover = policy.get("coverage_panels", {}).get(str(index), policy.get("coverage", {})).get(name)
                if not outfit and not (allowed_cover and coverage == allowed_cover):
                    _narrow(panel)
                    break
                old_outfit = actor.get("outfit", "")
                actor["outfit"] = outfit if not allowed_cover else ""
                actor["coverage"] = allowed_cover or ""
                for field in ("description", "extras", "pose", "action"):
                    container = actor if field in ("pose", "action") else panel
                    text = container.get(field, "")
                    if not isinstance(text, str) or not _GARMENTS.search(text) or _PHOTO.search(text):
                        continue
                    forms = re.escape(name)
                    wearing = re.compile(r"(?P<prefix>\b" + forms + r"\s+(?:(?:is|was)\s+)?(?:wears?|wearing|dressed\s+in)\s+)(?P<outfit>[^.;]+)", re.I)
                    if wearing.search(text):
                        container[field] = wearing.sub(lambda match: match["prefix"] + outfit, text)
                    elif old_outfit and old_outfit != outfit and old_outfit.casefold() in text.casefold() and not _PROP.search(text):
                        raise ValueError("Wardrobe continuity text contradicts the source-verified outfit; rewrite this scene.")
                    elif old_outfit and old_outfit != outfit and not _PROP.search(text) and (field in ("pose", "action") or re.search(r"\b" + forms + r"\b", text, re.I)):
                        raise ValueError("Wardrobe continuity garment details require a source-matched rewrite.")
    _refresh_summaries(result, policies)


def _refresh_summaries(result, policies):
    ending = {}
    for policy in policies:
        ending.update(policy.get("outfits", {}))
        ending.update({name: "" for name in policy.get("resets", [])})
        for change in policy.get("changes", []):
            if change.get("verified") is True:
                ending[change["name"]] = change["outfit"]
    garment_note = "; ".join(f"{name}: {value}" for name, value in ending.items() if value)
    policy_note = ("Reviewed visible wardrobe: " + garment_note + ".") if garment_note else "Use the reviewed narrow framing; no replacement garment is established."
    for container, key, limit in ((result, "continuity", 650), (result.get("visual_plan", {}), "purpose", 390),
                                   (result.get("visual_plan", {}), "treatment", 390)):
        text = container.get(key, "")
        if not isinstance(text, str) or not _GARMENTS.search(text):
            continue
        parts = re.split(r"(?<=[.!?])\s+", text)
        kept = [part for part in parts if not _GARMENTS.search(part) or _PROP.search(part) or _PHOTO.search(part)]
        base = " ".join(kept).strip()
        if key == "purpose":
            container[key] = (base or "Preserve the scene's established events and emotional development.")[:limit]
        elif key == "treatment":
            container[key] = ((base + " " if base else "") + "Use the existing panel sequence and reviewed visible framing.")[:limit]
        else:
            container[key] = ((base + " " if base else "") + policy_note)[:limit]


def apply_scene(project_dir, result, chapter, scene, source_text, start_number, previous_page=None):
    corrected = copy.deepcopy(result)
    if type(start_number) is not int or start_number < _MIN_PAGE or not isinstance(result, dict):
        return corrected, []
    row = scene_policy(project_dir, chapter, scene, source_text, start_number)
    if row:
        if row.get("future") is True:
            from pipeline.story_page_wardrobe_future import future_page_policies
            policies = future_page_policies(row, corrected, start_number, previous_page=previous_page)
            _normalize_live(corrected, policies)
            return corrected, policies
        if not _apply_patches(corrected, row):
            return copy.deepcopy(result), []
        values = row.get("page_policies")
        if isinstance(values, list):
            if len(values) != len(corrected.get("pages", [])):
                return copy.deepcopy(result), []
            return corrected, [_page_policy(value, start_number + index) for index, value in enumerate(values)]
        policy = {key: copy.deepcopy(row[key]) for key in ("episode", "outfits", "resets", "changes", "coverage", "require_narrow", "wardrobe_history", "carry_previous", "prompt_note") if key in row}
        policies = [_page_policy(policy, start_number + index) for index in range(len(corrected.get("pages", [])))]
        _normalize_live(corrected, policies)
        return corrected, policies
    # A stale reviewed row is not permission to fall back to another rule.
    rows = _loaded_plan(project_dir).get("scenes", {})
    if isinstance(rows, dict) and f"{chapter}:{scene}" in rows:
        return corrected, []
    previous = _previous_policy(previous_page)
    if previous and not _BOUNDARY.search(source_text):
        policies = [_page_policy(previous, start_number + index) for index in range(len(corrected.get("pages", [])))]
        _normalize_live(corrected, policies)
        return corrected, policies
    return corrected, []


def _patch_diff(original, corrected):
    paths = [["wardrobe"], ["continuity"], ["visual_plan", "purpose"], ["visual_plan", "treatment"]]
    for pi, (old_page, new_page) in enumerate(zip(original.get("pages", []), corrected.get("pages", []))):
        for qi, (old_panel, new_panel) in enumerate(zip(old_page.get("panels", []), new_page.get("panels", []))):
            prefix = ["pages", pi, "panels", qi]
            paths.extend(prefix + [field] for field in _PANEL_FIELDS)
            for ci, _ in enumerate(old_panel.get("characters", [])):
                paths.extend(prefix + ["characters", ci, field] for field in _CHAR_FIELDS)
    patches = []
    for path in paths:
        exists, before = _get(original, path)
        _, after = _get(corrected, path)
        if before != after:
            patches.append({"path": path, "before": copy.deepcopy(before), "after": copy.deepcopy(after), "before_exists": exists})
    return patches


def _design(outfits, page):
    outfits = copy.deepcopy(outfits)
    if 140 <= page <= 169 and "the old man on the hill" in outfits:
        outfits["the old man on the hill"] = "Light-grey lightweight shirt, plain dark-grey trousers, walking shoes, small backpack"
    if "Asin" in outfits:
        if 136 <= page <= 139 and re.search(r"clean|casual", outfits["Asin"], re.I):
            outfits["Asin"] = "Plain light-grey cotton top and dark full-length trousers"
        elif 140 <= page <= 169:
            outfits["Asin"] = ("Black sports bra, black leggings, the light-grey top tied around the waist, dark hiking shoes"
                               if "tied" in outfits["Asin"] else "Black leggings, light-grey top worn normally, dark hiking shoes")
        elif 170 <= page <= 174:
            outfits["Asin"] = "Plain neutral cotton top and full-length dark trousers"
    return outfits


def _policies_from_panels(panel_rows, number, source_sha, note):
    first = panel_rows[0] if panel_rows else {}
    outfits = _design(first.get("known_outfits_metadata", {}), number)
    resets = list(first.get("hidden_or_removed", {}))
    policy = {"episode": first.get("episode", f"reviewed_{number}"), "outfits": outfits,
              "resets": resets, "carry_previous": True, "changes": [], "prompt_note": note,
              "basis": "source-verified episode with labelled render-design colors where source is unspecified"}
    state = {}
    for panel in panel_rows:
        current = _design(panel.get("known_outfits_metadata", {}), number)
        current.update({name: "" for name in panel.get("hidden_or_removed", {})})
        for name, value in current.items():
            if name not in state or state[name] != value:
                policy["changes"].append({"panel": panel["panel"], "name": name, "outfit": value, "verified": True, "source": source_sha})
        state.update(current)
    return policy


def build_reviewed_plan(first_audit, second_audit, raw_run):
    """Normalize the two audited formats into a ledger; returns data, never writes."""
    raw = {}; number = 1
    for scene in raw_run.get("scenes", []):
        raw[(scene["chapter"], scene["index"] + 1)] = (scene, number)
        number += len(scene.get("pages", []))
    rows = {}; notes = []
    pages_first = {row["number"]: row for row in first_audit.get("page_plan", [])}
    replacements = {(row["page"], row["panel"]): row for row in first_audit.get("body_prose_replacements", [])}
    episodes = {row["id"]: row for row in first_audit.get("episodes", [])}
    for source in first_audit.get("scene_sources", []):
        key = (source["chapter"], source["scene"])
        if key not in raw:
            continue
        original, start = raw[key]
        if start < _MIN_PAGE:
            continue
        fixed = copy.deepcopy(original); policies = []
        for pi, page in enumerate(fixed["pages"]):
            page_number = start + pi
            review = pages_first.get(page_number)
            if not review or len(review["panels"]) != len(page["panels"]):
                raise ValueError("Wardrobe audit no longer matches the reviewed page structure.")
            episode = episodes.get(source.get("initial_episode"), {})
            policy = _policies_from_panels(review["panels"], page_number, source["source_sha256"], episode.get("reason", "Follow the reviewed source wardrobe episode."))
            policies.append(policy)
            if pi == 0:
                fixed["wardrobe"] = copy.deepcopy(policy["outfits"])
            for qi, (panel, target_panel) in enumerate(zip(page["panels"], review["panels"]), 1):
                replacement = replacements.get((page_number, qi)) or target_panel.get("body_or_framing_replacement") or {}
                for field in _PANEL_FIELDS:
                    if field in replacement:
                        panel[field] = "closeup" if field == "shot" and replacement[field] == "detail" else replacement[field]
                targets = {target["name"]: target for target in target_panel.get("character_targets", [])}
                for actor in panel.get("characters", []):
                    target = targets.get(actor["name"])
                    if target:
                        for field in _CHAR_FIELDS:
                            if field in target:
                                actor[field] = target[field]
                    if actor["name"] in replacement.get("character_regions", {}):
                        actor["visible_region"] = replacement["character_regions"][actor["name"]]
                    region = actor.get("visible_region")
                    if region in ("face", "hands"):
                        actor.update(outfit="", coverage="")
                        if replacement:
                            actor["pose"] = ""
                            actor["action"] = replacement.get("action_overrides", {}).get(actor["name"], "")
                            if not actor.get("expression") or "not visible" in actor["expression"].lower():
                                actor["expression"] = "Quiet and attentive" if region == "face" else ""
                    else:
                        desired = _design(target_panel.get("known_outfits_metadata", {}), page_number)
                        if actor["name"] in desired:
                            actor["outfit"] = desired[actor["name"]]
                        actor["coverage"] = ""
        _refresh_summaries(fixed, policies)
        if _structure(original) != _structure(fixed):
            raise ValueError("Wardrobe review cannot change names, speakers or panel counts.")
        rows[f"{key[0]}:{key[1]}"] = {"source_sha256": source["source_sha256"], "page_start": start,
            "original_scene_sha256": _digest(_content(original)), "structure_sha256": _digest(_structure(original)),
            "patches": _patch_diff(original, fixed), "page_policies": policies,
            "prompt_note": episodes.get(source.get("initial_episode"), {}).get("reason", "Follow the source-reviewed wardrobe episode.")}
    for review in second_audit.get("scenes", []):
        key = (review["chapter"], review["scene"])
        if key not in raw:
            continue
        original, start = raw[key]
        if start < _MIN_PAGE:
            continue
        fixed = copy.deepcopy(review["corrected_scene"])
        if _structure(original) != _structure(fixed):
            raise ValueError("Wardrobe snapshot no longer matches actor or panel structure.")
        # A reviewed snapshot may never overwrite later edits to lettering.
        for old_page, new_page in zip(original["pages"], fixed["pages"]):
            for old_panel, new_panel in zip(old_page["panels"], new_page["panels"]):
                new_panel["dialogue"] = copy.deepcopy(old_panel.get("dialogue", []))
        policies = []
        actor_knowledge = review.get("actor_desired_outfits", {})
        for pi, page in enumerate(fixed["pages"]):
            outfits = {name: value.get("known_outfit_metadata") or "" for name, value in actor_knowledge.items()
                       if not value.get("historical_unused_metadata")}
            asin = review.get("desired_asin_known_outfit")
            outfits["Asin"] = "" if asin is None or _COVER.search(asin) else asin
            policy = {"episode": review.get("boundary", {}).get("period", f"reviewed_{key[0]}_{key[1]}"),
                      "outfits": outfits, "resets": [name for name, value in outfits.items() if not value],
                      "carry_previous": True, "changes": [], "prompt_note": review.get("boundary", {}).get("note", "")}
            for name, value in outfits.items():
                policy["changes"].append({"panel": 1, "name": name, "outfit": value, "verified": True, "source": review["source_sha256"]})
            # The jacket is removed between the first car image and panel2.
            if key == (16, 11):
                value = ("Black leather jacket worn open over a white crop top; short black leather skirt" if pi == 0
                         else "White crop top and short black leather skirt")
                policy["outfits"]["Asin"] = value
                policy["changes"] = [change for change in policy["changes"] if change["name"] != "Asin"]
                policy["changes"].append({"panel": 1, "name": "Asin", "outfit": value, "verified": True, "source": review["source_sha256"]})
                if pi == 0:
                    policy["changes"].append({"panel": 2, "name": "Asin", "outfit": "White crop top and short black leather skirt", "verified": True, "source": review["source_sha256"]})
            policies.append(policy)
        _refresh_summaries(fixed, policies)
        rows[f"{key[0]}:{key[1]}"] = {"source_sha256": review["source_sha256"], "page_start": start,
            "original_scene_sha256": _digest(_content(original)), "structure_sha256": _digest(_structure(original)),
            "patches": _patch_diff(original, fixed), "page_policies": policies,
            "prompt_note": review.get("boundary", {}).get("note", ""), "review_flags": review.get("review_flags", [])}
    return {"version": 1, "scope": {"first_page": _MIN_PAGE}, "scenes": rows,
            "design_choices_not_canon": copy.deepcopy(first_audit.get("design_gaps_not_canon", [])),
            "notes": notes, "summary": {"scenes": len(rows), "pages": sum(len(row["page_policies"]) for row in rows.values()),
                                          "patches": sum(len(row["patches"]) for row in rows.values())}}
