"""Pure normalization and panel policies for source-reviewed future wardrobes.

No source prose is copied, no model is called, and no project file is written.
Source offsets preserve event order; they are not instructions to depict an act.
"""
from copy import deepcopy
import math
import re

_KEY = re.compile(r"[1-9]\d*:[1-9]\d*")
_HASH = re.compile(r"[a-f0-9]{64}")
_UNSAFE = re.compile(r"\b(?:sex(?:ual)?|fuck\w*|cock|pussy|penis|vagina|genitals?|nipples?|naked|nude|nudity|topless|porn\w*)\b", re.I)
_COVER = re.compile(r"\b(?:blanket|duvet|quilt|sheet|towel|screen)\b", re.I)
_UNKNOWN = re.compile(r"\b(?:fully dressed|specific garments? unstated|existing ordinary clothes|ordinary teaching clothes|same (?:pre[ -]|prior)|other garments unspecified|garments? unspecified)\b", re.I)
_PLACEHOLDER = re.compile(r"^(?:unknown|unspecified|not specified|not visible|outside (?:the )?frame|none|n/?a)$", re.I)


def _text(value, limit=700):
    return re.sub(r"\s+", " ", value).strip()[:limit] if isinstance(value, str) else ""


def _neutral(value, limit=700):
    value = _text(value, limit)
    return "" if _UNSAFE.search(value) else value


def _name(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 60 and not re.search(r"[/\\\x00-\x1f]", value)


def _outfit(value):
    value = _neutral(value, 300)
    if not value or _COVER.search(value) or _UNKNOWN.search(value) or _PLACEHOLDER.fullmatch(value):
        return None
    return re.sub(r"^same\s+", "", value, flags=re.I)


def _outfits(value):
    return {name: outfit for name, raw in value.items() if _name(name) and (outfit := _outfit(raw))} if isinstance(value, dict) else {}


def _names(value):
    return list(dict.fromkeys(name for name in value if _name(name))) if isinstance(value, list) else []


def normalize_future_plan(future):
    """Return ``plan['scenes']`` entries suitable for wardrobe.scene_policy.

    Entry state and exit state remain separate. Verified events contain numeric
    source anchors, never source quotations; no event is forced onto panel1.
    """
    if not isinstance(future, dict):
        raise ValueError("Future wardrobe review must be a scene-keyed object.")
    result = {}
    for key, raw in sorted(future.items(), key=lambda item: tuple(map(int, item[0].split(":"))) if _KEY.fullmatch(str(item[0])) else (0, 0)):
        if not isinstance(key, str) or not _KEY.fullmatch(key) or not isinstance(raw, dict) or not _HASH.fullmatch(str(raw.get("source_sha256", ""))):
            raise ValueError("Every future wardrobe scene needs its source SHA256.")
        sha = raw["source_sha256"]
        length = raw.get("source_length", 0)
        length = length if type(length) is int and length > 0 else 1
        reset = raw.get("episode_action") == "reset"
        outfits = _outfits(raw.get("explicit_outfits"))
        unknown = _names(raw.get("first_look_actors")) if reset else []
        row = {"source_sha256": sha, "future": True, "source_length": length,
               "episode": f"future_{key.replace(':', '_')}" if reset else "continue_previous",
               "outfits": outfits, "resets": [], "carry_previous": not reset,
               "unknown_actors": [name for name in unknown if name not in outfits],
               "changes": [], "events": [], "ending_outfits": dict(outfits), "ending_resets": [],
               "conditional_branch": raw.get("conditional_branch") is True}
        # Prior-scene removal evidence can establish entry state; current-scene
        # removals are applied at their own ordered source position instead.
        removals = raw.get("garment_removal")
        for name, removal in removals.items() if isinstance(removals, dict) else []:
            reference = removal.get("source_ref", {}) if isinstance(removal, dict) else {}
            if isinstance(removal, dict) and isinstance(reference, dict) and _name(name) and removal.get("clear_outfit") is True and reference.get("scene") != key and _HASH.fullmatch(str(reference.get("source_sha256", ""))):
                row["resets"].append(name)
        notes = [_neutral(note) for note in raw.get("notes", [])] if isinstance(raw.get("notes"), list) else []
        notes = [note for note in notes if note]
        for event in raw.get("events", []) if isinstance(raw.get("events"), list) else []:
            if not isinstance(event, dict) or event.get("source_verified") is not True:
                continue
            reference = event.get("source_ref", {})
            if not isinstance(reference, dict) or reference.get("scene") != key or reference.get("source_sha256") != sha:
                continue
            start, end = reference.get("start"), reference.get("end")
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= length:
                continue
            value = {"kind": _neutral(event.get("kind"), 80), "source_ref": {"scene": key, "source_sha256": sha, "start": start, "end": end},
                     "source_verified": True, "outfits": _outfits(event.get("outfits")),
                     "clear_actors": _names(event.get("actors")) if event.get("clear_outfit") is True else [],
                     "require_narrow": _names(event.get("actors")) if event.get("require_narrow") is True else [],
                     "conditional": event.get("conditional") is True, "note": _neutral(event.get("note"))}
            raw_outfits = event.get("outfits")
            value["restore_actors"] = [name for name, outfit in raw_outfits.items() if _name(name) and isinstance(outfit, str)
                                       and re.match(r"(?:same|existing)\b", outfit, re.I) and name not in value["outfits"]] if isinstance(raw_outfits, dict) else []
            if isinstance(event.get("visible_coverage"), dict):
                value["coverage"] = {name: cover for name, raw_cover in event["visible_coverage"].items()
                                     if _name(name) and (cover := _neutral(raw_cover, 300))}
            row["events"].append(value)
        row["events"].sort(key=lambda event: event["source_ref"]["start"])
        exit_outfits = dict(outfits)
        exit_clears = set(row["resets"])
        for event in row["events"]:
            if event["conditional"]:
                continue
            for name in event["clear_actors"]:
                exit_outfits.pop(name, None); exit_clears.add(name)
            exit_outfits.update(event["outfits"])
            exit_clears.difference_update(event["outfits"])
            # A verified redressing event restores a prior chosen look at
            # runtime, even if its garment detail was never stated in prose.
            exit_clears.difference_update(event["restore_actors"])
        row["ending_outfits"], row["ending_resets"] = exit_outfits, sorted(exit_clears)
        event_notes = [event["note"] for event in row["events"] if event["note"]]
        row["prompt_note"] = ("Source-reviewed wardrobe timeline. Keep the same garments across camera/room changes. "
                              "Follow ordered entry/change/exit observations without inventing a dressing action. "
                              "For an unknown ordinary new-day look, choose once and lock it as a design choice, never canon. "
                              "Garment removal requires a non-explicit ordinary reaction or setting cutaway; never stage an act behind a crop. "
                              + " ".join(notes + event_notes))[:12000]
        if raw.get("conditional_branch"):
            row["prompt_note"] += " Hypothetical suggestions, recollections and replayed passages are not new present-time wardrobe changes."
        conflict = raw.get("source_conflict")
        if isinstance(conflict, dict):
            row["report_note"] = _neutral(conflict.get("note"))
        result[key] = row
    return result


def future_page_policies(row, result, start_number, previous_page=None):
    """Materialize reviewed events over existing panels, without creating pages.

    Source-relative placement is a deterministic fallback when exact adaptation
    alignment is unavailable. The entry and final source style remain distinct.
    """
    pages = result.get("pages", []) if isinstance(result, dict) else []
    if not isinstance(row, dict) or not pages:
        return []
    previous = (previous_page or {}).get("context", {}).get("ending_context", {})
    prior = previous.get("locked_outfits", {})
    state = dict(prior) if row.get("carry_previous") and isinstance(prior, dict) else {}
    history = dict(previous.get("wardrobe_history", {})) if isinstance(previous.get("wardrobe_history"), dict) else {}
    history.update({name: value for name, value in state.items() if value})
    episode = row.get("episode", "future_wardrobe")
    if episode == "continue_previous":
        episode = previous.get("wardrobe_episode") or "future_continuation"
    state.update(row.get("outfits", {}))
    state.update({name: "" for name in row.get("resets", [])})
    count = sum(len(page.get("panels", [])) for page in pages)
    length = max(1, int(row.get("source_length", 1)))
    schedule = {}
    for event in row.get("events", []):
        if event.get("conditional"):
            continue
        position = event.get("source_ref", {}).get("start", 0)
        target = min(count, max(1, 1 + math.floor(position / length * count)))
        schedule.setdefault(target, []).append(event)
    policies, ordinal = [], 0
    narrow = set()
    for pi, page in enumerate(pages):
        policy = {"episode": episode, "outfits": dict(state), "resets": [name for name, value in state.items() if not value],
                  "carry_previous": False, "changes": [], "coverage": {}, "require_narrow": [],
                  "narrow_panels": {}, "coverage_panels": {},
                  "prompt_note": row.get("prompt_note", ""), "page": start_number + pi}
        for panel_number, panel in enumerate(page.get("panels", []), 1):
            ordinal += 1
            for event in schedule.get(ordinal, []):
                for name in event.get("clear_actors", []):
                    if state.get(name):
                        history[name] = state[name]
                    state[name] = ""
                narrow.update(event.get("require_narrow", []))
                for name in event.get("restore_actors", []):
                    if history.get(name):
                        state[name] = history[name]
                        narrow.discard(name)
                    else:
                        state.pop(name, None)
                        narrow.discard(name)
                state.update(event.get("outfits", {}))
                narrow.difference_update(event.get("outfits", {}))
                if event.get("coverage"):
                    policy["coverage_panels"].setdefault(str(panel_number), {}).update(event["coverage"])
            # First visible ordinary costume becomes a labelled render design.
            # Tight face/hand shots and cleared private actors never choose it.
            for actor in panel.get("characters", []):
                name = actor.get("name")
                region = actor.get("visible_region", {"faces": "face", "hands": "hands"}.get(panel.get("focus"), "full"))
                if _name(name) and name not in state and name not in narrow and region in ("upper_body", "full"):
                    look = _outfit(actor.get("outfit")) or _outfit(result.get("wardrobe", {}).get(name))
                    if look:
                        state[name] = look
                        history[name] = look
            for name, value in state.items():
                policy["changes"].append({"panel": panel_number, "page": start_number + pi, "name": name,
                                           "outfit": value, "verified": True, "source": row["source_sha256"]})
            if narrow:
                policy["narrow_panels"][str(panel_number)] = sorted(narrow)
        policy["wardrobe_history"] = dict(history)
        policies.append(policy)
    return deepcopy(policies)
