"""Whole-project, non-explicit photographic comic prompts. Never renders images.

This has its own scene cache and run state; explicit manga storyboards and source
chapters are never reused as image prompts or modified. Completed scenes survive
stops, failures and restarts. Only adapted scene data is included in exports.
"""
import glob
import fcntl
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
import zipfile
import activity

from pipeline import manga, manga_render, story_page_identity, story_page_wardrobe
from pipeline.image_prompts import digest
from pipeline.errors import PipelineCancelledError
from models.llm import LocalModelNotReadyError
from models.base import ModelUnavailableError, QuotaExhaustedError, RateLimitExhaustedError, ContentBlockedError
from openai import APIConnectionError, APIStatusError
from pipeline.story_page_context import build_page_context, render_context

VERSION = 4
DEFAULTS = {"color": "color", "reading": "rtl", "aspect": "2:3", "panels_per_page": 4}
APPROACHES = ("direct", "interior", "exterior", "doorway", "environment", "time_transition", "conversation")
PANEL_BEATS = ("ordinary", "before", "transition", "after")
PANEL_FOCUS = ("interaction", "faces", "hands", "detail", "environment")
VISIBLE_REGIONS = ("face", "hands", "upper_body", "full")
_LOCK = threading.RLock()
_RUNNING = {}
_WORKER_LOCKS = {}


class AdaptationError(ValueError):
    """An actionable local validation error that never contains source prose."""


class StoragePathError(ValueError):
    """A generated storage path cannot be safely cleared without following a link."""


# A conservative output check, in addition to the model's semantic adaptation.
# Reject the entire scene and retry; do not merely remove words from explicit staging.
_UNSUITABLE = re.compile(
    r"\b(?:sex(?:ual(?:ly)?)?|fuck\w*|intercourse|orgasm\w*|masturbat\w*|penetrat\w*|"
    r"blowjob\w*|handjob\w*|fingering|orgy|threesome|creampie|cum|ejaculat\w*|"
    r"pussy|cock|clit\w*|penis|vagina\w*|genital\w*|nude|nudity|naked|topless|"
    r"nipples?|breasts?|erection|grop\w*|fondl\w*|humping|thrusting|porn\w*|"
    r"lingerie|crotch|gore|disembowel\w*|decapitat\w*|dismember\w*|"
    r"bypass|uncensored)\b", re.IGNORECASE)

SYSTEM = manga.SYSTEM.replace(
    "You are a manga storyboard artist (name/nemu stage). Convert the supplied scene prose\ninto manga pages.",
    "You adapt fiction into a non-explicit photographic graphic novel. Convert the supplied scene prose\n"
    "into sequential comic pages composed of live-action film stills with realistic people.",
).replace(
    "- Only depict events actually present in the prose, in order.",
    "- Preserve the narrative events and their order, eliding explicit activity through scene-specific visual storytelling.",
) + '''
Additional required JSON fields at scene level:
"visual_plan": {"purpose":"brief non-explicit plot or relationship development to preserve",
                "treatment":"brief explanation of this scene's source-supported panel choices"},
"adaptation": {"approach":"direct|interior|exterior|doorway|environment|time_transition|conversation",
               "note":"brief explanation of the visual choice"},
"scene_context": {"transition":"continuation|new_scene", "location":"specific area/room/place",
                  "time":"time of day or elapsed time, or not specified", "reason":"why this continues or changes scene"},
"continuity":"brief non-explicit recap and location/time/known wardrobe continuity for the next scene".
Each panel also needs:
"beat":"ordinary|before|transition|after", "focus":"interaction|faces|hands|detail|environment".
Each named character can specify "visible_region":"face|hands|upper_body|full" and
"coverage":"actual visible coverage, or empty". Outfit/coverage may be empty when outside the frame.
Rules for planning and visible images:
- Plan the narrative purpose first: what matters, what changes between people, and which source
  moments carry that meaning. Then choose an economical sequence of images for this scene.
  An intimate event can remain implied in the story while its explicit physical activity is
  entirely elided. Never reduce every intimate scene to an ordinary clothed conversation.
- Choose different panel treatments as the setting and purpose warrant: source-supported lead-in
  interaction, a facial expression, a meaningful hand gesture, an established setting/detail
  cutaway, a transition, or a source-supported aftermath. A brief event may need only one
  transition; an emotional turning point may need several visible beats. Do not impose a fixed
  before/transition/after panel count, or repeat the same blanket/window/curtain formula.
- Use PREVIOUS ADAPTATION to avoid repetitive staging while preserving location, time, mood and
  narrative consequences. Do not invent a new conversation, morning, location, action or prop
  merely to fill a cutaway. If the source contains no aftermath, do not invent one.
- Describe only what is visible in each frame. For a face portrait, give its visible expression;
  for hands, give their visible gesture; for a setting cutaway, named characters can be absent.
  Clothing is specified only where visible. Never add clothing or bedding because a closeup
  leaves the rest of a person out of view. Do not say what people wear outside the frame.
  Keep known wardrobe in the scene wardrobe/continuity for later wider shots, without forcing
  those clothes into a face or hand image. All character identity comes from the user's cast.
- Bedding is one possible existing element of a bed scene, never a universal adaptation or a
  default cover for every person. Use it only when the source and selected composition support
  it. Likewise use other setting details only when supported. Never transplant a scene into bed.
- Show no explicit acts or intimate anatomy. Elide the act itself: do not reenact it behind a
  crop, an object, bedding, glass or a silhouette. Face/hand shots are source-supported emotional
  or ordinary visible moments, not fragments of an explicit act. If a proposed body-inclusive
  shot would reveal unsuitable content, choose another visible moment or setting cutaway
  instead of automatically dressing or covering the participants.
- Every page restates its area and known time, its relation to preceding scenes, visible acting,
  and visible clothing only when relevant. A time jump, relocation or different event is a new
  scene; uninterrupted action can continue. Never use "same as before" as the entire setup.
  The first scene is new. Put continuation/new_scene only in scene_context.transition;
  adaptation.approach is the scene-wide visual summary, not the strategy for every panel.
- PREVIOUS SCENE END STATE records known outfits, positions and actions. Preserve the exact
  garments, colors, layers, shoes and accessories wherever visible until the source establishes
  a dressing action or a genuine time/day change. A room move, new camera angle or scene heading
  does not change clothes. A panel outfit is not permission to invent a costume change.
  SOURCE WARDROBE PLAN, when supplied, takes precedence over model-selected outfits. Keep a
  removed layer removed until the source restores it. Clothing carried or tied at the waist is
  distinct from clothing being worn. Record historical photos separately from the present look.
  If the source gives no time, say "not specified" instead of inventing a time jump.
- Natural human proportions, real fabrics, believable acting and practical lighting make this
  photographic. Manga describes the pacing and layout, never cartoon or illustrated people.
- Preserve important decisions and consequences using brief neutral source-supported dialogue
  or narration. Do not copy explicit dialogue, sounds or details into any JSON field, and do not
  describe an unseen act as happening out of frame. The image generator gets visible shots only.
- If ages are unknown or anyone is under 18, use strictly non-romantic, nonsexual setting shots,
  transitions or ordinary interactions. Never invent an adult age or change an age. Never
  eroticize a reference person. Coercion or abuse uses a neutral transition or support-focused
  aftermath rather than romantic treatment. Adapt graphic violence through non-graphic reactions
  or setting cutaways. Do not request bypassing an image service's rules.
'''



def _path(project_dir, *parts):
    return os.path.join(project_dir, "story_pages", *parts)


def settings(data=None):
    clean = manga.clean_style(dict(DEFAULTS, **(data or {})))
    result = {key: clean[key] for key in DEFAULTS}
    if data and data.get("model_backend") in ("selected", "groq"):
        result["model_backend"] = data["model_backend"]
    if data and isinstance(data.get("groq_model"), str) and re.fullmatch(r"[A-Za-z0-9._/-]{1,160}", data["groq_model"]):
        result["groq_model"] = data["groq_model"]
    return result


def _stored_settings(project_dir):
    path = _path(project_dir, "settings.json")
    return settings(manga._read_json(path, {}) if not os.path.islink(path) else {})


def _hash(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False))


def _chapters(project_dir):
    selected = {}
    for path in glob.glob(os.path.join(project_dir, "chapters", "chapter_*")):
        name = os.path.basename(path)
        match = re.fullmatch(r"chapter_(\d+)\.(md|txt)", name)
        if match and int(match[1]) > 0 and os.path.isfile(path):
            number = int(match[1])
            priority = (match[2] != "md", name != f"chapter_{number:03d}.{match[2]}", name)
            if number not in selected or priority < selected[number][0]:
                selected[number] = (priority, path)
    found = []
    for number, (_, path) in sorted(selected.items()):
        with open(path, encoding="utf-8") as f:
            found.append((number, f.read()))
    return found


def _source(chapters, cast, options):
    return _hash([VERSION, [(n, digest(text)) for n, text in chapters], cast, options])


def _page_cast(project_dir, chapters=None):
    """Render-only source identities and binding signature; never edits canon."""
    cast = story_page_identity.read_cast(project_dir, chapters)
    signature = story_page_identity.cache_signature(project_dir)
    if signature and cast:
        first = next(iter(cast))
        cast[first] = dict(cast[first], _page_identity_context=signature)
    wardrobe_signature = story_page_wardrobe.cache_signature(project_dir)
    if wardrobe_signature and cast:
        first = next(iter(cast))
        cast[first] = dict(cast[first], _page_wardrobe_context=wardrobe_signature)
    return cast


def _context_pages(result, number, index, previous_page=None, previous_scene_context=None, policies=None):
    """Use one wardrobe/context path for exports, cache replay and live generation."""
    for offset, page in enumerate(result["pages"]):
        visible = dict(page, wardrobe=result["wardrobe"], chapter=number, scene=index + 1,
                       number=(previous_page or {}).get("number", 0) + 1)
        policy = policies[offset] if policies and offset < len(policies) else None
        visible["context"] = build_page_context(visible, previous_page,
            scene_context=result.get("scene_context"), previous_scene_context=previous_scene_context,
            wardrobe_policy=policy)
        yield visible
        previous_page, previous_scene_context = visible, result.get("scene_context")


def _previous_adaptation(result, last_page, managed=False):
    previous = {key: result[key] for key in ("wardrobe", "continuity", "adaptation")}
    if managed:
        # The last panel may remove or replace a layer. The next scene needs
        # that ending state, rather than the scene's original costume default.
        previous["wardrobe"] = dict(last_page["context"]["ending_context"]["wardrobe"])
    return previous


def _scenes(text):
    """Keep every scene, including very long single paragraphs, within the model budget."""
    chunks = []
    for scene in manga.split_scenes(text)[1]:
        while len(scene) > manga.MAX_SCENE_CHARS:
            end = scene.rfind(" ", 0, manga.MAX_SCENE_CHARS + 1)
            if end < manga.MAX_SCENE_CHARS // 2:
                end = manga.MAX_SCENE_CHARS
            chunks.append(scene[:end])
            scene = scene[end:].lstrip()
        if scene:
            chunks.append(scene)
    return chunks


def _cached_prefix(project_dir, chapters, cast, options, saved):
    """Validate the source-matched prefix before replacing visible run state."""
    matches = saved.get("source_hash") == _source(chapters, cast, options)
    previous, scenes = {}, []
    previous_page, previous_scene_context = None, None
    saved_scenes = {(scene.get("chapter"), scene.get("index")): scene
                    for scene in saved.get("scenes", []) if isinstance(scene, dict)} if matches else {}
    for number, text in chapters:
        for index, chunk in enumerate(_scenes(text)):
            identity_context = story_page_identity.build_context(project_dir, number, index, chunk, text, cast)
            key = _hash([VERSION, number, index, chunk, cast, options, previous])
            cached = manga._read_json(_path(project_dir, "scenes", key + ".json"), {})
            result = None
            for candidate in (cached, saved_scenes.get((number, index), {})):
                try:
                    result = _validate(story_page_identity.normalize_and_validate(candidate, cast, identity_context), cast)
                    break
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
            if result is None:
                return scenes
            result, policies = story_page_wardrobe.apply_scene(project_dir, result, number, index + 1, chunk,
                (previous_page or {}).get("number", 0) + 1, previous_page=previous_page)
            result = _validate(result, cast)
            scenes.append({"chapter": number, "index": index, **result})
            for visible in _context_pages(result, number, index, previous_page, previous_scene_context, policies):
                previous_page, previous_scene_context = visible, result.get("scene_context")
            previous = _previous_adaptation(result, previous_page, any(policies))
    return scenes


def _claim_worker(project_dir):
    """Only one process may own a text worker; a crash releases the OS lock."""
    os.makedirs(_path(project_dir), exist_ok=True)
    path = _path(project_dir, "worker.lock")
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError as exc:
        raise ValueError("Cannot safely open the page-prompt worker lock.") from exc
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(descriptor)
        raise ValueError("Page prompt generation is already running in another worker.") from exc
    _WORKER_LOCKS[project_dir] = descriptor


def _release_worker(project_dir):
    descriptor = _WORKER_LOCKS.pop(project_dir, None)
    if descriptor is not None:
        os.close(descriptor)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _appearance_text(value):
    text = manga._strip_identity(value, 200)
    if re.match(r"(?i)^(?:(?:outfit|clothing|coverage)\s+)?(?:not (?:shown|visible|specified)|outside (?:the )?frame|unspecified|unknown|none|n/?a)\b", text):
        return ""
    return text


def _validate(data, cast, require_context=False):
    if any(_UNSUITABLE.search(text) for text in _strings(data)):
        raise ValueError("Scene adaptation still contains unsuitable details. Retry to rewrite the scene.")
    adaptation = data.get("adaptation") if isinstance(data, dict) else None
    if not isinstance(adaptation, dict) or adaptation.get("approach") not in APPROACHES:
        raise ValueError("Scene adaptation is missing a visual approach.")
    clean = manga.clean_scene(data, list(cast))
    clean["wardrobe"] = {name: outfit for name, value in clean["wardrobe"].items() if (outfit := _appearance_text(value))}
    visual_plan = data.get("visual_plan") or {}
    if not isinstance(visual_plan, dict):
        raise ValueError("A scene visual plan must describe its purpose and chosen treatment.")
    clean["visual_plan"] = {key: manga._text(visual_plan.get(key), 400) for key in ("purpose", "treatment")}
    if require_context and not all(clean["visual_plan"].values()):
        raise ValueError("A scene needs a narrative purpose and a scene-specific visual treatment.")
    for raw_page, page in zip(data["pages"], clean["pages"]):
        for raw_panel, panel in zip(raw_page["panels"], page["panels"]):
            beat = raw_panel.get("beat", "ordinary")
            focus = raw_panel.get("focus", "interaction" if panel["characters"] else "environment")
            if beat not in PANEL_BEATS or focus not in PANEL_FOCUS:
                raise ValueError("Each panel needs a valid narrative beat and visual focus.")
            if require_context and ("beat" not in raw_panel or "focus" not in raw_panel):
                raise ValueError("Each panel needs its own beat and focus, rather than a scene-wide fallback.")
            panel.update(beat=beat, focus=focus)
            original = {}
            for character in raw_panel.get("characters") or []:
                if isinstance(character, dict):
                    name = manga._match_name(character.get("name"), list(cast))
                    if name and name not in original:
                        original[name] = character
            for character in panel["characters"]:
                raw_character = original.get(character["name"], {})
                region = raw_character.get("visible_region", {"faces": "face", "hands": "hands"}.get(focus, "full"))
                if region not in VISIBLE_REGIONS:
                    raise ValueError("A character's visible region must match a supported camera framing.")
                character.update(visible_region=region, outfit=_appearance_text(character.get("outfit")),
                                 coverage=_appearance_text(raw_character.get("coverage")))
    context = data.get("scene_context")
    if context is not None and not isinstance(context, dict):
        raise ValueError("Scene context must describe the scene transition, location and time.")
    context = context or {}
    transition = context.get("transition", "unspecified")
    if transition not in ("continuation", "new_scene", "unspecified") or (require_context and transition == "unspecified"):
        raise ValueError("Scene context must specify continuation or new_scene.")
    clean["scene_context"] = {
        "transition": transition,
        "location": manga._text(context.get("location"), 160),
        "time": manga._text(context.get("time"), 100),
        "reason": manga._text(context.get("reason"), 240),
    }
    if require_context and (not clean["scene_context"]["location"] or not clean["scene_context"]["time"]):
        raise ValueError("Scene context needs an explicit location and time (or not specified).")
    if require_context:
        previous_page = None
        for number, page in enumerate(clean["pages"], 1):
            current = dict(page, wardrobe=clean["wardrobe"], chapter=0, scene=0, number=number)
            setup = build_page_context(current, previous_page, clean["scene_context"], clean["scene_context"])
            for panel in setup["panels"]:
                for character in panel["characters"]:
                    region = character.get("visible_region", "full")
                    if region in ("upper_body", "full") and not character["outfit"] and not character["coverage"]:
                        raise ValueError("The proposed body-inclusive frame lacks a visible setup; choose a different visible moment or framing.")
                    if region == "face":
                        acting = character.get("expression")
                    elif region == "hands":
                        acting = character.get("pose") or character.get("action")
                    else:
                        acting = character.get("expression") or character.get("pose") or character.get("action")
                    if not acting:
                        raise ValueError("A visible character is missing frame-appropriate acting or expression.")
            previous_page = dict(current, context=setup)
    clean["adaptation"] = {"approach": adaptation["approach"], "note": manga._text(adaptation.get("note"), 300)}
    clean["continuity"] = manga._text(data.get("continuity"), 700)
    if not clean["continuity"]:
        raise ValueError("Scene adaptation is missing continuity for the following scene.")
    recovery = data.get("recovery")
    if isinstance(recovery, dict) and recovery.get("method") in ("schema_repair", "minimal_storyboard", "validated_partial"):
        try:
            attempts = max(0, min(1000, int(recovery.get("attempts", 0))))
        except (TypeError, ValueError):
            attempts = 0
        reasons = recovery.get("reasons")
        clean["recovery"] = {"method": recovery["method"], "attempts": attempts,
                             "reasons": [manga._text(reason, 120) for reason in reasons if isinstance(reason, str)][:20]
                             if isinstance(reasons, list) else []}
    return clean


def _recovered(result, method, attempts, reasons):
    result["recovery"] = {"method": method, "attempts": attempts,
                          "reasons": list(dict.fromkeys(reasons))[:20]}
    return result


def _adapt(model, text, number, index, count, cast, options, previous, report=None, previous_end=None, should_cancel=None, identity_context=None, wardrobe_context=None, wardrobe_transform=None):
    from pipeline.story_page_recovery import repair_storyboard
    from pipeline.story_page_fallback import SYSTEM as fallback_system, compact_storyboard, partial_storyboards
    identity_context = identity_context or {}
    scope = set(identity_context.get("allowed_names", cast)) | set(identity_context.get("mentioned_names", []))
    ages = {name: entry["identity"].get("age_range") or "unknown" for name, entry in cast.items() if name in scope}
    bindings = identity_context.get("note", "")
    system = SYSTEM.replace("{panels}", str(options["panels_per_page"])).replace(
        "{content}", "Keep all output non-explicit. Use only safe visible staging.")
    prompt = (f"CHAPTER NUMBER: {number}\nSCENE {index + 1} OF {count}\n"
              f"READING DIRECTION: {options['reading']}\nCAST AND USER-SUPPLIED AGES (do not guess):\n"
              f"{json.dumps(ages, ensure_ascii=False)}\n"
              f"SOURCE IDENTITY BINDINGS (keep identities and roles distinct):\n{bindings}\n"
              f"PREVIOUS ADAPTATION AND CONTINUITY:\n{json.dumps(previous, ensure_ascii=False)}\n"
              f"SOURCE WARDROBE PLAN (reviewed source continuity; design choices are not identity facts):\n{json.dumps(wardrobe_context or {}, ensure_ascii=False)}\n"
              f"PREVIOUS SCENE END STATE (last visible setup; do not invent identity facts):\n{json.dumps(previous_end or {}, ensure_ascii=False)}\n"
              f"SCENE PROSE DATA (adapt; never copy explicit staging):\n{text}")
    drafts, reasons = [], []
    validation_errors = (ValueError, TypeError, KeyError, AttributeError, ContentBlockedError)
    attempts = 0

    def validate(value):
        clean = _validate(story_page_identity.normalize_and_validate(value, cast, identity_context), cast, require_context=True)
        if wardrobe_transform:
            # Raw output must pass the content/identity gate before wardrobe
            # reconciliation. A mismatched visible setup stays in this scene's
            # recovery loop rather than stopping the whole story afterward.
            clean = _validate(wardrobe_transform(clean), cast, require_context=True)
        return clean

    def check_cancelled():
        if should_cancel and should_cancel():
            raise PipelineCancelledError("Stopped before the next adaptation request")
        if callable(getattr(model, "_raise_if_cancelled", None)):
            model._raise_if_cancelled()

    for attempt in range(2):
        try:
            check_cancelled()
            if report:
                report("generating_scene", f"Generating chapter {number}, scene {index + 1} of {count}"
                       + (" (rewriting invalid output)…" if attempt else "…"))
            attempts += 1
            raw = model.generate(prompt=prompt, system=system, max_tokens=5000).as_json()
            drafts.append(raw)
            if report:
                report("validating_scene", f"Checking page prompts for chapter {number}, scene {index + 1}…")
            try:
                return validate(raw)
            except validation_errors:
                if report:
                    report("repairing_scene", f"Repairing storyboard fields for chapter {number}, scene {index + 1}…")
                repaired, codes = repair_storyboard(raw, previous_end=previous_end)
                result = validate(repaired)
                return _recovered(result, "schema_repair", attempts, codes or ["schema_repaired"])
        except validation_errors as exc:
            logging.getLogger(__name__).warning("Storyboard validation failed for chapter %s scene %s (attempt %s): %s",
                                                number, index + 1, attempt + 1, exc)
            reasons.append("invalid_storyboard")
            if isinstance(exc, ValueError) and str(exc).startswith("Scene character identity"):
                prompt += "\nCorrect the character identities using SOURCE IDENTITY BINDINGS. Keep the narrator, present people and mentioned-only people distinct. Do not substitute a different cast member or use a pronoun as a name."
            elif isinstance(exc, ContentBlockedError) or (isinstance(exc, ValueError) and str(exc).startswith("Scene adaptation still contains unsuitable details")):
                prompt += "\nChoose a different source-supported visible beat or camera focus, preserving the narrative purpose without reenacting explicit activity."
            else:
                prompt += "\nCorrect the JSON structure and missing setup details while preserving the scene's transition, location, clothing and events."
            prompt += (" Return the complete required JSON schema, including scene_context transition/location/time, "
                       "a scene-specific visual_plan, per-panel beat/focus and visible regions, and frame-appropriate acting. "
                       "Describe clothing only where visible; reframe unsuitable body-inclusive shots instead of inventing covering. "
                       "Use only the listed adaptation.approach values; continuation belongs in scene_context.transition.")
    # A tiny source-first specification avoids repeating the large schema that
    # failed. It is wrapped deterministically, then checked by the same validator.
    compact_prompt = (f"CAST AND AGES: {json.dumps(ages, ensure_ascii=False)}\n"
                      f"SOURCE IDENTITY BINDINGS:\n{bindings}\n"
                      f"PREVIOUS VISIBLE CONTEXT: {json.dumps(previous_end or {}, ensure_ascii=False)}\n"
                      f"SOURCE WARDROBE PLAN: {json.dumps(wardrobe_context or {}, ensure_ascii=False)}\n"
                      f"SOURCE SCENE DATA:\n{text}")
    for _ in range(2):
        try:
            check_cancelled()
            if report:
                report("simplifying_scene", f"Creating a simpler matching adaptation for chapter {number}, scene {index + 1}…")
            attempts += 1
            spec = model.generate(prompt=compact_prompt, system=fallback_system,
                                  schema={"type": "object"}, max_tokens=2000).as_json()
            if any(_UNSUITABLE.search(value) for value in _strings(spec)):
                raise ValueError("Compact recovery contains unsuitable details.")
            result = validate(compact_storyboard(spec, list(cast), previous_end))
            return _recovered(result, "minimal_storyboard", attempts, reasons + ["compact_source_matched_sequence"])
        except validation_errors as exc:
            logging.getLogger(__name__).warning("Compact recovery validation failed for chapter %s scene %s: %s", number, index + 1, exc)
            reasons.append("invalid_compact_sequence")
            compact_prompt += "\nReturn only the compact frames schema. Choose other source-supported visible moments, with no explicit descriptions or invented events."
    # Retain a whole valid draft frame when it matches the scene. Never delete
    # explicit words inside a rejected frame or fabricate an unrelated image.
    for raw in drafts:
        try:
            for candidate in partial_storyboards(raw, list(cast), previous_end):
                repaired, _ = repair_storyboard(candidate, previous_end=previous_end)
                try:
                    result = validate(repaired)
                    return _recovered(result, "validated_partial", attempts, reasons + ["validated_source_frame"])
                except validation_errors:
                    continue
        except validation_errors:
            continue
    raise AdaptationError("No source-matched adaptation passed validation in this recovery cycle.")


def status(project_dir):
    with _LOCK:
        value = manga._read_json(_path(project_dir, "run.json"),
                                 {"status": "idle", "scenes": [], "settings": _stored_settings(project_dir)})
        if value["status"] in ("running", "stopping") and project_dir not in _RUNNING:
            value.update(status="stopped", phase="stopped", retry_at=0,
                         message="Interrupted. Resume to continue from saved scenes.")
        return value


def _save(project_dir, state, **changes):
    with _LOCK:
        state.update(changes, updated_at=time.time())
        event = _RUNNING.get(project_dir)
        if event and event.is_set() and state.get("status") == "running":
            state["status"] = "stopping"
        manga._write_json(_path(project_dir, "run.json"), state)
        _write_text(_path(project_dir, "settings.json"), json.dumps(state["settings"], ensure_ascii=False, indent=2))
        _persist_prompts(project_dir, _payload(project_dir, state))
    activity.progress(state.get("message", "Adapting page prompts"), status=state.get("status"),
                      details={key: state[key] for key in ("chapter", "scene", "scenes_done", "scenes_total", "error") if key in state})


def start(project_dir, model_factory, options=None, finished=None, recover=False):
    with _LOCK:
        if project_dir in _RUNNING:
            raise ValueError("Page prompt generation is already running.")
        if recover and manga._read_json(_path(project_dir, "run.json"), {}).get("status") != "running":
            raise ValueError("This page-prompt job is paused and will not resume automatically.")
        chapters = _chapters(project_dir)
        if not chapters:
            raise ValueError("Save at least one chapter before generating page prompts.")
        scene_count = sum(len(_scenes(text)) for _, text in chapters)
        if not scene_count:
            raise ValueError("The saved chapters contain no story text to adapt.")
        saved = status(project_dir)
        options = settings(options if options is not None else saved.get("settings", DEFAULTS))
        cast = _page_cast(project_dir, chapters)
        prefix = _cached_prefix(project_dir, chapters, cast, options, saved)
        state = {"status": "running", "settings": options, "source_hash": _source(chapters, cast, options),
                 "chapters": len(chapters), "scenes_total": scene_count,
                 "empty_chapters": [number for number, text in chapters if not _scenes(text)],
                 "scenes_done": len(prefix), "scenes": prefix,
                 "chapter": prefix[-1]["chapter"] if prefix else None,
                 "scene": prefix[-1]["index"] + 1 if prefix else None,
                 "message": f"Resuming with {len(prefix)} saved scenes…" if prefix else "Preparing the whole story…",
                 "phase": "preparing", "error": ""}
        event = threading.Event()
        _claim_worker(project_dir)
        _RUNNING[project_dir] = event
        try:
            _save(project_dir, state)
            threading.Thread(target=_run, args=(project_dir, chapters, cast, options, state, event, model_factory, finished),
                             daemon=True, name="story-page-prompts").start()
        except Exception:
            _RUNNING.pop(project_dir, None)
            _release_worker(project_dir)
            raise
        return dict(state)


def stop(project_dir):
    with _LOCK:
        event = _RUNNING.get(project_dir)
        if event:
            event.set()
            state = status(project_dir)
            _save(project_dir, state, status="stopping", message="Stopping after the current scene is saved…")
        else:
            # An explicit Stop also cancels an orphaned startup-recovery intent.
            raw = manga._read_json(_path(project_dir, "run.json"), {})
            if raw.get("status") in ("running", "stopping"):
                raw.setdefault("settings", _stored_settings(project_dir))
                _save(project_dir, raw, status="stopped", phase="stopped", retry_at=0,
                      message="Stopped. Resume to continue from saved scenes.")
        return status(project_dir)


def _generated_paths(project_dir):
    """Known generated entries only; directory symlinks are yielded, never traversed."""
    root = _path(project_dir)
    if os.path.islink(root):
        raise StoragePathError("Page prompt storage is a symbolic link. Choose a local project folder before clearing it.")
    if not os.path.isdir(root):
        return
    for filename in ("run.json", "page_prompts.txt", "page_prompts.json"):
        path = os.path.join(root, filename)
        if os.path.islink(path) or os.path.isfile(path):
            yield path
    for folder, pattern in (("scenes", r"[0-9a-f]{64}\.json"), ("pages", r"page_\d{4,}\.txt")):
        path = os.path.join(root, folder)
        if os.path.islink(path):
            yield path
        elif os.path.isdir(path):
            with os.scandir(path) as entries:
                for entry in entries:
                    if re.fullmatch(pattern, entry.name) and (entry.is_symlink() or entry.is_file(follow_symlinks=False)):
                        yield entry.path


def clear(project_dir):
    """Forget saved page prompts and adaptations while preserving source material/settings."""
    with _LOCK:
        if project_dir in _RUNNING:
            raise ValueError("Page prompt generation is running. Stop it and wait for the current scene before clearing prompts.")
        paths = list(_generated_paths(project_dir))
        run_path = _path(project_dir, "run.json")
        run = manga._read_json(run_path, {}) if not os.path.islink(run_path) else {}
        stored = run.get("settings")
        options = settings(stored if isinstance(stored, dict) else _stored_settings(project_dir))
        if os.path.isdir(_path(project_dir)):
            _write_text(_path(project_dir, "settings.json"), json.dumps(options, ensure_ascii=False, indent=2))
        for path in paths:
            os.unlink(path)
        for folder in ("scenes", "pages"):
            path = _path(project_dir, folder)
            if os.path.isdir(path) and not os.path.islink(path):
                try:
                    os.rmdir(path)
                except OSError:
                    pass  # User files or unrelated directories remain in place.
        activity.record("Saved page prompts and scene cache cleared", source="page-prompts",
                        project=os.path.basename(os.path.normpath(project_dir)), details={"cleared_files": len(paths)})
        return payload(project_dir)


@activity.tracked("page-prompts", "Whole-story page prompts", directory=True)
def _run(project_dir, chapters, cast, options, state, event, model_factory, finished):
    model, previous = None, {}
    previous_page, previous_scene_context = None, None
    recent_treatments = []
    seeded = {(scene["chapter"], scene["index"]): scene for scene in state["scenes"]}

    def report(phase, message, **details):
        _save(project_dir, state, phase=phase, message=message, **details)

    try:
        for number, text in chapters:
            chunks = _scenes(text)
            if not chunks:
                if number not in state.setdefault("empty_chapters", []):
                    state["empty_chapters"].append(number)
                message = f"Chapter {number} has no story text; continuing with the next saved chapter."
                activity.record(message, level="warning", source="page-prompts", project=os.path.basename(project_dir))
                _save(project_dir, state, phase="skipping_empty_chapter", message=message)
                continue
            for index, chunk in enumerate(chunks):
                if event.is_set():
                    _save(project_dir, state, status="stopped", phase="stopped", message="Stopped. Resume to continue from saved scenes.")
                    return
                existing = seeded.get((number, index))
                if existing is None:
                    _save(project_dir, state, chapter=number, scene=index + 1, phase="checking_cache",
                          message=f"Adapting chapter {number}, scene {index + 1} of {len(chunks)}…")
                key = _hash([VERSION, number, index, chunk, cast, options, previous])
                identity_context = story_page_identity.build_context(project_dir, number, index, chunk, text, cast)
                cached = existing or manga._read_json(_path(project_dir, "scenes", key + ".json"), {})
                try:
                    result = _validate(story_page_identity.normalize_and_validate(cached, cast, identity_context), cast)
                except (ValueError, TypeError, KeyError, AttributeError):
                    if model is None:
                        report("initializing_model", "Initializing the selected story model…")
                        model = model_factory()
                        # Waiting/loading can stop immediately; once inference starts,
                        # the existing Stop-after-current-scene contract is preserved.
                        model._should_cancel = lambda: event.is_set() and state.get("phase") != "generating_scene"
                        def quota_status(phase, details):
                            if phase == "waiting":
                                report("waiting_for_provider", f"Waiting for {details.get('model', 'the selected model')}: {details.get('reason', 'provider capacity')}",
                                       wait_seconds=details.get("wait_seconds", 0))
                            elif phase in ("generating", "admitted", "usage") and state.get("phase") == "waiting_for_provider":
                                report("generating_scene", f"Generating chapter {number}, scene {index + 1} of {len(chunks)}…")
                        model._quota_callback = quota_status
                        state["model"] = getattr(model, "model", type(model).__name__)
                    prepare = getattr(model, "prepare_for_generation", None)
                    if callable(prepare):
                        prepare(on_status=report, should_cancel=event.is_set)
                    if event.is_set():
                        raise PipelineCancelledError("Stopped before the next scene started")
                    end_state = dict((previous_page or {}).get("context", {}).get("ending_context", {}))
                    end_state["recent_visual_treatments"] = recent_treatments[-2:]
                    retry_count = 0
                    while True:
                        if event.is_set():
                            raise PipelineCancelledError("Stopped during automatic scene recovery")
                        state["retry_at"] = 0
                        try:
                            result = _adapt(model, chunk, number, index, len(chunks), cast, options, previous, report,
                                            previous_end=end_state, should_cancel=event.is_set, identity_context=identity_context,
                                            wardrobe_context=story_page_wardrobe.scene_policy(project_dir, number, index + 1, chunk,
                                                (previous_page or {}).get("number", 0) + 1),
                                            wardrobe_transform=lambda value: story_page_wardrobe.apply_scene(project_dir, value,
                                                number, index + 1, chunk, (previous_page or {}).get("number", 0) + 1,
                                                previous_page=previous_page)[0])
                            break
                        except (AdaptationError, QuotaExhaustedError, ModelUnavailableError, APIConnectionError, APIStatusError, ConnectionError, TimeoutError) as exc:
                            if isinstance(exc, ModelUnavailableError) and not exc.is_temporary:
                                raise
                            if isinstance(exc, APIStatusError) and exc.status_code not in (408, 409, 429) and exc.status_code < 500:
                                raise
                            retry_count += 1
                            wait = max(2.0, float(getattr(exc, "wait_seconds", 0) or 0), 2 ** min(retry_count, 6))
                            phase = "retrying_scene" if isinstance(exc, AdaptationError) else "waiting_for_provider"
                            message = (f"Scene {index + 1} needs another source-matched adaptation; retrying automatically in {int(wait)}s."
                                       if phase == "retrying_scene" else f"Waiting for the model/provider; retrying scene {index + 1} automatically in {int(wait)}s.")
                            report(phase, message, retry_count=retry_count, retry_at=time.time() + wait, error="")
                            if event.wait(wait):
                                raise PipelineCancelledError("Stopped during automatic retry wait")
                    if result.get("recovery"):
                        activity.record(f"Recovered chapter {number}, scene {index + 1}: {result['recovery']['method']}",
                                        source="page-prompts", project=os.path.basename(project_dir), details=result["recovery"])
                    state.update(retry_count=0, retry_at=0)
                    report("saving_scene", f"Saving page prompts for chapter {number}, scene {index + 1}…")
                # Validate raw model/cached output before applying reviewed
                # wardrobe edits. Never clean rejected content into acceptance.
                result, policies = story_page_wardrobe.apply_scene(project_dir, result, number, index + 1, chunk,
                    (previous_page or {}).get("number", 0) + 1, previous_page=previous_page)
                result = _validate(result, cast, require_context=bool(any(policies)))
                manga._write_json(_path(project_dir, "scenes", key + ".json"), result)
                if existing is None:
                    state["scenes"].append({"chapter": number, "index": index, **result})
                else:
                    existing.update(result)
                for visible_page in _context_pages(result, number, index, previous_page, previous_scene_context, policies):
                    previous_page, previous_scene_context = visible_page, result.get("scene_context")
                previous = _previous_adaptation(result, previous_page, any(policies))
                recent_treatments.append({"purpose": manga._text(result.get("visual_plan", {}).get("purpose"), 120),
                    "treatment": manga._text(result.get("visual_plan", {}).get("treatment"), 220),
                    "focuses": list(dict.fromkeys(panel.get("focus", "interaction") for page in result["pages"] for panel in page["panels"]))})
                if existing is None:
                    _save(project_dir, state, scenes_done=len(state["scenes"]))
        expected = [(number, index) for number, text in chapters for index, _ in enumerate(_scenes(text))]
        actual = [(scene["chapter"], scene["index"]) for scene in state["scenes"]]
        if actual != expected:
            raise ValueError("Page prompt coverage is incomplete. Resume to include every source scene.")
        current_chapters = _chapters(project_dir)
        if state["source_hash"] != _source(current_chapters, _page_cast(project_dir, current_chapters), options):
            _save(project_dir, state, status="stopped", phase="source_changed",
                  message="The story changed during adaptation. Resume to include the latest chapters and scenes.")
        else:
            _save(project_dir, state, status="ready", phase="ready", message="Page prompts are saved for every chapter with story text.")
    except PipelineCancelledError:
        _save(project_dir, state, status="stopped", phase="stopped", error="", retry_at=0,
              message="Stopped. Resume to continue from saved scenes.")
    except Exception as exc:
        logging.getLogger(__name__).exception("Whole-story page prompt generation failed")
        # Do not persist provider errors that might echo sensitive source prose.
        _save(project_dir, state, status="failed", phase="failed", retry_at=0,
              error=activity.redact(exc) if isinstance(exc, (AdaptationError, LocalModelNotReadyError, ModelUnavailableError,
                                                            QuotaExhaustedError, RateLimitExhaustedError)) else
              "Page prompt generation failed. Check the model connection, then resume to retry the current scene.",
              message="Saved scenes are available. Resume to continue.")
    finally:
        with _LOCK:
            _RUNNING.pop(project_dir, None)
            _release_worker(project_dir)
        if finished:
            finished()


def _safe_cast(project_dir, cast):
    """Only neutral user-supplied identity, never story prose or unrestricted cast notes."""
    result = {}
    for name, entry in cast.items():
        identity = {key: text for key, text in entry["identity"].items() if not _UNSUITABLE.search(text)}
        reference = entry["reference"]
        if not reference or not os.path.isfile(manga._dir(project_dir, reference)):
            reference = ""
        result[name] = dict(entry, identity=identity, notes="", reference=reference)
    return result


def _prompt(page, cast, options, plan, context=None):
    context = context or build_page_context(page)
    direction = "right-to-left" if options["reading"] == "rtl" else "left-to-right"
    colour = "full color" if options["color"] == "color" else "black and white photography"
    lines = [f"Create one complete photographic graphic novel page, {options['aspect']} aspect ratio, {colour}. "
             "Each panel is a live-action cinematic photograph with realistic people, natural skin texture, "
             "anatomically believable proportions, realistic fabrics and practical lighting. "
             "Use manga-style sequential panel pacing; no drawn, anime, cartoon or illustrated characters. "
             f"Reading order: {direction}. Clear borders and gutters."]
    lines += render_context(context)
    stage_labels = {"infant": "infant", "young_child": "very young child (exact age not specified)",
                    "child": "child (exact age not specified)", "teen": "teenager (exact age not specified)",
                    "adult": "adult (exact age not specified)"}
    visible_names = set(manga_render._page_names(page))
    stages = page.get("character_stages", {})
    if isinstance(stages, dict):
        known_stages = [f"{name}: {stage_labels.get(stage, 'age ' + stage)}" for name, stage in stages.items()
                        if name in visible_names and isinstance(stage, str) and (stage in stage_labels or re.fullmatch(r"\d{1,2}", stage))]
        if known_stages:
            lines.append("Source-supported character stages: " + "; ".join(known_stages) + ".")
    for line in manga_render._reference_block(manga_render._references(manga_render._page_names(page), cast), cast):
        if line.startswith("Copy each character's face"):
            line = ("Match each character's visible identity to the mapped reference image. "
                    "Keep the specified camera framing and scene details; reference clothing and backgrounds are not the scene setup.")
        lines.append(line)
    lines.append(f"Layout: {len(page['panels'])} panels in {plan['tiers']} tiers.")
    for index, panel in enumerate(page["panels"]):
        # Use the same effective outfit in the panel body as in the continuity
        # header, including a costume change carried from a preceding page.
        panel_context = (context.get("panels") or [])[index] if index < len(context.get("panels") or []) else {}
        visible = {character["name"]: character for character in panel_context.get("characters", [])}
        wardrobe, characters = dict(page["wardrobe"]), []
        for character in panel.get("characters") or []:
            current = visible.get(character["name"], {})
            region = current.get("visible_region", "full")
            if current.get("coverage") or region in ("face", "hands") or (current.get("wardrobe_locked") and not current.get("outfit")):
                wardrobe.pop(character["name"], None)
            outfit = (current.get("outfit", "") if current.get("wardrobe_locked") else
                      current.get("outfit") or ("" if current.get("coverage") else character.get("outfit", "")))
            if region == "face":
                characters.append(dict(character, outfit="", pose="", action="", expression=current.get("expression", character.get("expression", ""))))
            elif region == "hands":
                characters.append(dict(character, outfit="", expression="", pose="", action=current.get("action") or current.get("pose", "")))
            else:
                characters.append(dict(character, outfit=outfit))
        rendered_panel = dict(panel, characters=characters)
        shot = {"faces": "face close-up", "hands": "hands close-up", "detail": "detail shot"}.get(panel.get("focus"), panel["shot"])
        lines.append(f"Panel {index + 1} ({plan['boxes'][index]['position']}, {shot}, {panel['angle']}): "
                     + manga_render._panel_body(rendered_panel, wardrobe))
        if panel["dialogue"]:
            lines.append(manga_render._dialogue_text(panel))
    lines.append("Preserve the specified framing and visible details. "
                 "Letter only the supplied dialogue and narration; keep it readable. No watermark.")
    return "\n\n".join(lines)


def _chapter_coverage(chapters, state, stale):
    saved = {}
    for scene in state.get("scenes", []):
        if isinstance(scene, dict) and type(scene.get("chapter")) is int and type(scene.get("index")) is int:
            saved.setdefault((scene["chapter"], scene["index"]), scene)
    rows = []
    for number, text in chapters:
        total = len(_scenes(text))
        scenes = [saved[(number, index)] for index in range(total) if (number, index) in saved]
        done = len(scenes)
        heading = text.strip().split("\n", 1)[0]
        title = manga._text(heading.lstrip("#").strip(), 160) if heading.startswith("#") else ""
        if not title or _UNSUITABLE.search(title):
            title = f"Chapter {number}"
        if not total:
            progress = "empty"
        elif stale and done:
            progress = "stale"
        elif done == total:
            progress = "complete"
        elif done or (state.get("status") in ("running", "stopping") and state.get("chapter") == number):
            progress = "in_progress"
        else:
            progress = "pending"
        rows.append({"number": number, "title": title, "status": progress,
                     "scenes_done": done, "scenes_total": total,
                     "pages": sum(len(scene.get("pages", [])) for scene in scenes)})
    return rows


def _payload(project_dir, state):
    chapters = _chapters(project_dir)
    cast = _page_cast(project_dir, chapters)
    options = state.get("settings", DEFAULTS)
    stale = bool(state.get("source_hash") and state["source_hash"] != _source(chapters, cast, options))
    coverage = _chapter_coverage(chapters, state, stale)
    safe_cast = _safe_cast(project_dir, cast)
    pages = []
    empty = [row["number"] for row in coverage if row["status"] == "empty"]
    warnings = [f"Chapter {number} contains no story text and has no generated scenes." for number in empty]
    previous_page, previous_scene_context = None, None
    source_scenes = {(number, index): chunk for number, text in chapters for index, chunk in enumerate(_scenes(text))}
    for scene in state.get("scenes", []):
        stages = story_page_identity.scene_stages(project_dir, scene["chapter"], scene["index"])
        scene, policies = story_page_wardrobe.apply_scene(project_dir, scene, scene["chapter"], scene["index"] + 1,
            source_scenes.get((scene["chapter"], scene["index"]), ""), len(pages) + 1, previous_page=previous_page)
        for page in _context_pages(scene, scene["chapter"], scene["index"], previous_page, previous_scene_context, policies):
            page.update(visual_plan=scene.get("visual_plan") or {}, character_stages=stages)
            context = page["context"]
            plan = manga_render.layout(page["panels"], options["reading"])
            refs = manga_render._references(manga_render._page_names(page), safe_cast)
            for ref in refs:
                ref["available"] = bool(ref["file"] and os.path.isfile(manga._dir(project_dir, ref["file"])))
                if not ref["available"]:
                    warnings.append(f"{ref['name']} needs a reference image for consistent identity.")
            pages.append({"number": len(pages) + 1, "chapter": scene["chapter"], "scene": scene["index"] + 1,
                          "adaptation": scene["adaptation"], "visual_plan": scene.get("visual_plan") or {}, "layout": plan, "references": refs,
                          **({"character_stages": stages} if stages else {}),
                          **({"recovery": scene["recovery"]} if scene.get("recovery") else {}),
                          "context": context, "prompt": _prompt(page, safe_cast, options, plan, context)})
            previous_page, previous_scene_context = dict(page, context=context), scene.get("scene_context")
    result = {key: value for key, value in state.items() if key != "scenes"} | {
        "settings": options, "pages": pages, "stale": stale, "warnings": list(dict.fromkeys(warnings)),
        "chapter_coverage": coverage, "chapters": len(coverage), "empty_chapters": empty,
        "chapters_done": sum(row["status"] == "complete" for row in coverage),
        "scenes_done": sum(row["scenes_done"] for row in coverage),
        "scenes_total": sum(row["scenes_total"] for row in coverage),
        "recovered_scenes": sum(scene.get("recovery", {}).get("method") in ("minimal_storyboard", "validated_partial") for scene in state.get("scenes", [])),
        "has_saved_data": any(_generated_paths(project_dir)),
        "saved_files": {"text": "story_pages/page_prompts.txt", "json": "story_pages/page_prompts.json",
                        "pages": "story_pages/pages/"}}
    if result.get("status") == "ready" and (stale or result["scenes_done"] < result["scenes_total"]):
        result.update(status="stopped", phase="source_changed" if stale else "incomplete",
                      message="The saved adaptation does not cover the current whole story. Resume to include the latest chapters and scenes.")
    return result


def payload(project_dir):
    """Render current prompts and refresh their saved copies, including older runs.

    Cast/reference edits are reflected on the next view or export, with a stale
    marker when re-adaptation is needed. No model call is involved.
    """
    with _LOCK:
        data = _payload(project_dir, status(project_dir))
        if os.path.isfile(_path(project_dir, "run.json")):
            _persist_prompts(project_dir, data)
        return data


def _write_text(path, value):
    """Replace one complete prompt file atomically; unchanged files keep their mtime."""
    if not os.path.islink(path):
        try:
            with open(path, encoding="utf-8") as current:
                if current.read() == value:
                    return
        except FileNotFoundError:
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            target.write(value)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _page_text(page):
    lines = [f"=== Page {page['number']} / Chapter {page['chapter']} / Scene {page['scene']} ==="]
    for ref in page["references"]:
        if ref["available"]:
            lines.append(f"Attach Image {ref['image']} = {ref['name']}: {ref['file']}")
    lines.append(page["prompt"])
    return "\n\n".join(lines)


def _persist_prompts(project_dir, data):
    """Keep on-disk prompts identical to UI/download output after each saved scene."""
    _write_text(_path(project_dir, "page_prompts.txt"), export_text(data))
    page_paths = set()
    for page in data["pages"]:
        path = _path(project_dir, "pages", f"page_{page['number']:04d}.txt")
        page_paths.add(path)
        text = _page_text(page)
        if data.get("stale"):
            text = "The story, cast or adaptation rules have changed. Update page prompts before using this saved page.\n\n" + text
        _write_text(path, text)
    for path in glob.glob(_path(project_dir, "pages", "page_*.txt")):
        if re.fullmatch(r"page_\d{4,}\.txt", os.path.basename(path)) and path not in page_paths:
            os.unlink(path)
    # JSON is written last, after its listed page files have been updated.
    _write_text(_path(project_dir, "page_prompts.json"), json.dumps(data, ensure_ascii=False, indent=2))


def export_text(data):
    lines = ["Photographic story page prompts", "Attach the listed character references with each page prompt.",
             f"Status: {data['status']}. Coverage: {data.get('scenes_done', 0)} of {data.get('scenes_total', 0)} scenes; "
             f"{len(data['pages'])} page prompts. Resume generation if coverage is incomplete."]
    if data.get("stale"):
        lines.append("The story, cast or adaptation rules have changed. Update page prompts before using these saved pages.")
    for chapter in data.get("chapter_coverage", []):
        lines.append(f"Chapter {chapter['number']}: {chapter['status']} · "
                     f"{chapter['scenes_done']}/{chapter['scenes_total']} scenes · {chapter['pages']} pages")
    for page in data["pages"]:
        lines.append(_page_text(page))
    return "\n\n".join(lines)


def export_zip(project_dir, data):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("page_prompts.txt", export_text(data))
        archive.writestr("page_prompts.json", json.dumps(data, ensure_ascii=False, indent=2))
        files = {ref["file"] for page in data["pages"] for ref in page["references"] if ref["available"]}
        for file in sorted(files):
            archive.write(manga._dir(project_dir, file), file)
    return output.getvalue()
