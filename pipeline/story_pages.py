"""Whole-project, non-explicit photographic comic prompts. Never renders images.

This has its own scene cache and run state; explicit manga storyboards and source
chapters are never reused as image prompts or modified. Completed scenes survive
stops, failures and restarts. Only adapted scene data is included in exports.
"""
import glob
import io
import json
import os
import re
import threading
import time
import zipfile

from pipeline import manga, manga_render
from pipeline.image_prompts import digest

VERSION = 3
DEFAULTS = {"color": "color", "reading": "rtl", "aspect": "2:3", "panels_per_page": 4}
APPROACHES = ("direct", "interior", "exterior", "doorway", "environment", "time_transition", "conversation")
_LOCK = threading.RLock()
_RUNNING = {}


class AdaptationError(ValueError):
    """An actionable local validation error that never contains source prose."""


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
    "- Preserve the narrative events and their order, using safe cutaways where needed.",
) + '''
Additional required JSON fields at scene level:
"adaptation": {"approach":"direct|interior|exterior|doorway|environment|time_transition|conversation",
               "note":"brief general-audience explanation of the visual choice"},
"continuity":"brief non-explicit recap and location/time/outfit continuity for the next scene".
Adaptation rules override literal depiction:
- Every page is non-explicit, regardless of the story genre. Use ordinary clothing or modest
  coverage appropriate to the setting, including opaque bedding in bed scenes. Show natural human proportions, skin texture,
  believable acting and practical lighting. Manga describes panel pacing, never drawn characters.
- Prefer an "interior" adaptation for an intimate scene between known adults: stay inside the
  actual established location and convey the same relationship beat through modestly covered,
  non-explicit interaction. Use faces, eye contact, holding hands, a reassuring shoulder touch,
  an ordinary embrace, or people standing or sitting together, as appropriate to the source.
  Choose only the gestures that communicate this scene's emotion and relationship; do not add
  a new relationship decision or a conversation absent from the prose. Safe replacement gestures
  may stand in for explicit contact without reenacting it. Use natural eye-level, shoulder-up
  or hands-and-faces framing and ordinary poses; cropping alone must never conceal an explicit act.
  Show the emotional development within the scene, not just an unrelated room or an empty exterior.
- In a bed scene between known adults, they may rest or talk side by side beneath an opaque
  blanket covering their chests, torsos, hips and legs. Faces, hands and shoulders may be visible.
  Clothing is not required underneath the blanket. Describe only visible bedding coverage, never
  what is underneath it. For these covered characters leave wardrobe/outfit fields empty and put
  blanket coverage in the panel description; do not invent shirts, trousers or sleepwear.
  Bedding must remain opaque and securely placed, with no visible intimate anatomy, revealing
  contours, suggestive positions or outlines of an act. Preserve a calm, non-explicit resting
  or conversational moment, never a covered reenactment of an explicit act.
- Vary the treatment with the scene's location, emotion and plot, using PREVIOUS ADAPTATION.
  When an interior interaction cannot convey the moment appropriately, choose an exterior with
  an opaque lit curtain, an empty corridor and closed door, an established room detail, a clear
  passage of time, or a later fully clothed conversation already present in the source.
  For a window view, softly lit shadows may convey ordinary standing figures behind the curtain.
  Shadows may only be indistinct upright figures in ordinary poses: never outlines of an act,
  suggestive silhouettes, translucent clothing, exposed bodies, erotic poses or voyeuristic framing.
- Preserve important relationship decisions, emotional changes and consequences in brief neutral
  dialogue or narration. Never quote explicit dialogue, sounds, titles, or details from the source.
  Do not explain the off-screen act in captions or describe it as happening behind the curtain.
- If ages are unknown or anyone is under 18, use strictly non-romantic, nonsexual environment
  shots, time transitions or ordinary conversation. Never invent an adult age or change an age.
  Never eroticize a reference person. For coercion or abuse, use a neutral location/time transition
  or support-focused aftermath, never romantic lighting or silhouettes. For graphic violence use
  reactions or an environment cutaway without injuries or gore.
- Describe only the safe visible image in every output field, including wardrobe, hooks, extras,
  continuity and adaptation notes. Do not include the original explicit action, even as a negative
  instruction. Do not ask an image tool to ignore or bypass its rules. No guarantees of acceptance.
- Do not invent a new plot event or location to fill a cutaway. If a later conversation is absent
  from the source, use an environment cutaway instead. Do not repeat one exterior for every scene.
'''


def _path(project_dir, *parts):
    return os.path.join(project_dir, "story_pages", *parts)


def settings(data=None):
    clean = manga.clean_style(dict(DEFAULTS, **(data or {})))
    return {key: clean[key] for key in DEFAULTS}


def _hash(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False))


def _chapters(project_dir):
    found = []
    for path in glob.glob(os.path.join(project_dir, "chapters", "chapter_*.md")):
        match = re.fullmatch(r"chapter_(\d+)\.md", os.path.basename(path))
        if match and int(match[1]) > 0:
            with open(path, encoding="utf-8") as f:
                found.append((int(match[1]), f.read()))
    return sorted(found)


def _source(chapters, cast, options):
    return _hash([VERSION, [(n, digest(text)) for n, text in chapters], cast, options])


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


def _validate(data, cast):
    if any(_UNSUITABLE.search(text) for text in _strings(data)):
        raise ValueError("Scene adaptation still contains unsuitable details. Retry to rewrite the scene.")
    adaptation = data.get("adaptation") if isinstance(data, dict) else None
    if not isinstance(adaptation, dict) or adaptation.get("approach") not in APPROACHES:
        raise ValueError("Scene adaptation is missing a visual approach.")
    clean = manga.clean_scene(data, list(cast))
    clean["adaptation"] = {"approach": adaptation["approach"], "note": manga._text(adaptation.get("note"), 300)}
    clean["continuity"] = manga._text(data.get("continuity"), 700)
    if not clean["continuity"]:
        raise ValueError("Scene adaptation is missing continuity for the following scene.")
    return clean


def _adapt(model, text, number, index, count, cast, options, previous):
    ages = {name: entry["identity"].get("age_range") or "unknown" for name, entry in cast.items()}
    system = SYSTEM.replace("{panels}", str(options["panels_per_page"])).replace(
        "{content}", "Keep all output non-explicit. Use only safe visible staging.")
    prompt = (f"CHAPTER NUMBER: {number}\nSCENE {index + 1} OF {count}\n"
              f"READING DIRECTION: {options['reading']}\nCAST AND USER-SUPPLIED AGES (do not guess):\n"
              f"{json.dumps(ages, ensure_ascii=False)}\n"
              f"PREVIOUS ADAPTATION AND CONTINUITY:\n{json.dumps(previous, ensure_ascii=False)}\n"
              f"SCENE PROSE DATA (adapt; never copy explicit staging):\n{text}")
    for attempt in range(2):
        try:
            response = model.generate(prompt=prompt, system=system, max_tokens=5000)
            return _validate(response.as_json(), cast)
        except (ValueError, TypeError, KeyError, AttributeError):
            if attempt:
                raise AdaptationError("Could not produce a valid non-explicit scene adaptation. Resume to retry this scene.") from None
            prompt += "\nRewrite as safe visible environment shots and neutral dialogue. Return the complete required JSON schema."


def status(project_dir):
    with _LOCK:
        value = manga._read_json(_path(project_dir, "run.json"), {"status": "idle", "scenes": []})
        if value["status"] in ("running", "stopping") and project_dir not in _RUNNING:
            value.update(status="stopped", message="Interrupted. Resume to continue from saved scenes.")
        return value


def _save(project_dir, state, **changes):
    with _LOCK:
        state.update(changes, updated_at=time.time())
        manga._write_json(_path(project_dir, "run.json"), state)


def start(project_dir, model_factory, options=None, finished=None):
    with _LOCK:
        if project_dir in _RUNNING:
            raise ValueError("Page prompt generation is already running.")
        chapters = _chapters(project_dir)
        if not chapters:
            raise ValueError("Save at least one chapter before generating page prompts.")
        saved = status(project_dir)
        options = settings(options if options is not None else saved.get("settings", DEFAULTS))
        cast = manga.read_cast(project_dir)
        state = {"status": "running", "settings": options, "source_hash": _source(chapters, cast, options),
                 "chapters": len(chapters), "scenes_total": sum(len(_scenes(t)) for _, t in chapters),
                 "scenes_done": 0, "scenes": [], "chapter": None, "scene": None,
                 "message": "Preparing the whole story…", "error": ""}
        event = threading.Event()
        _RUNNING[project_dir] = event
        try:
            _save(project_dir, state)
            threading.Thread(target=_run, args=(project_dir, chapters, cast, options, state, event, model_factory, finished),
                             daemon=True, name="story-page-prompts").start()
        except Exception:
            _RUNNING.pop(project_dir, None)
            raise
        return dict(state)


def stop(project_dir):
    with _LOCK:
        event = _RUNNING.get(project_dir)
        if event:
            event.set()
            state = status(project_dir)
            _save(project_dir, state, status="stopping", message="Stopping after the current scene is saved…")
        return status(project_dir)


def _run(project_dir, chapters, cast, options, state, event, model_factory, finished):
    model, previous = None, {}
    try:
        for number, text in chapters:
            chunks = _scenes(text)
            if not chunks:
                raise AdaptationError(f"Chapter {number} has no prose to adapt. Add chapter text, then resume.")
            for index, chunk in enumerate(chunks):
                if event.is_set():
                    _save(project_dir, state, status="stopped", message="Stopped. Resume to continue from saved scenes.")
                    return
                _save(project_dir, state, chapter=number, scene=index + 1,
                      message=f"Adapting chapter {number}, scene {index + 1} of {len(chunks)}…")
                key = _hash([VERSION, number, index, chunk, cast, options, previous])
                cached = manga._read_json(_path(project_dir, "scenes", key + ".json"), {})
                try:
                    result = _validate(cached, cast)
                except (ValueError, TypeError, KeyError, AttributeError):
                    if model is None:
                        model = model_factory()
                    result = _adapt(model, chunk, number, index, len(chunks), cast, options, previous)
                    manga._write_json(_path(project_dir, "scenes", key + ".json"), result)
                state["scenes"].append({"chapter": number, "index": index, **result})
                previous = {k: result[k] for k in ("wardrobe", "continuity", "adaptation")}
                _save(project_dir, state, scenes_done=len(state["scenes"]))
        _save(project_dir, state, status="ready", message="Every saved chapter has page prompts.")
    except Exception as exc:
        # Do not persist provider errors that might echo sensitive source prose.
        _save(project_dir, state, status="failed",
              error=str(exc) if isinstance(exc, AdaptationError) else
              "Page prompt generation failed. Check the model connection, then resume to retry the current scene.",
              message="Saved scenes are available. Resume to continue.")
    finally:
        with _LOCK:
            _RUNNING.pop(project_dir, None)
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


def _prompt(page, cast, options, plan):
    direction = "right-to-left" if options["reading"] == "rtl" else "left-to-right"
    colour = "full color" if options["color"] == "color" else "black and white photography"
    lines = [f"Create one complete photographic graphic novel page, {options['aspect']} aspect ratio, {colour}. "
             "Each panel is a live-action cinematic photograph with realistic people, natural skin texture, "
             "anatomically believable proportions, realistic fabrics and practical lighting. "
             "Use manga-style sequential panel pacing; no drawn, anime, cartoon or illustrated characters. "
             f"Reading order: {direction}. Clear borders and gutters."]
    lines += manga_render._reference_block(manga_render._references(manga_render._page_names(page), cast), cast)
    lines.append("Use references for identity only; apply the clothing or opaque bedding coverage specified for each panel. "
                 "Where a blanket provides the specified coverage, do not invent clothing underneath.")
    lines.append(f"Layout: {len(page['panels'])} panels in {plan['tiers']} tiers.")
    for index, panel in enumerate(page["panels"]):
        lines.append(f"Panel {index + 1} ({plan['boxes'][index]['position']}, {panel['shot']}, {panel['angle']}): "
                     + manga_render._panel_body(panel, page["wardrobe"]))
        if panel["dialogue"]:
            lines.append(manga_render._dialogue_text(panel))
    lines.append("Keep every panel non-explicit, with modest coverage from clothing or opaque bedding as described. "
                 "Letter only the supplied dialogue and narration; keep it readable. No watermark.")
    return "\n\n".join(lines)


def payload(project_dir):
    state = status(project_dir)
    cast = manga.read_cast(project_dir)
    options = state.get("settings", DEFAULTS)
    stale = bool(state.get("source_hash") and state["source_hash"] != _source(_chapters(project_dir), cast, options))
    safe_cast = _safe_cast(project_dir, cast)
    pages, warnings = [], []
    for scene in state.get("scenes", []):
        for page in scene["pages"]:
            page = dict(page, wardrobe=scene["wardrobe"])
            plan = manga_render.layout(page["panels"], options["reading"])
            refs = manga_render._references(manga_render._page_names(page), safe_cast)
            for ref in refs:
                ref["available"] = bool(ref["file"] and os.path.isfile(manga._dir(project_dir, ref["file"])))
                if not ref["available"]:
                    warnings.append(f"{ref['name']} needs a reference image for consistent identity.")
            pages.append({"number": len(pages) + 1, "chapter": scene["chapter"], "scene": scene["index"] + 1,
                          "adaptation": scene["adaptation"], "layout": plan, "references": refs,
                          "prompt": _prompt(page, safe_cast, options, plan)})
    return {key: value for key, value in state.items() if key != "scenes"} | {
        "settings": options, "pages": pages, "stale": stale, "warnings": list(dict.fromkeys(warnings))}


def export_text(data):
    lines = ["Photographic story page prompts", "Attach the listed character references with each page prompt.",
             f"Status: {data['status']}. Coverage: {data.get('scenes_done', 0)} of {data.get('scenes_total', 0)} scenes; "
             f"{len(data['pages'])} page prompts. Resume generation if coverage is incomplete."]
    for page in data["pages"]:
        lines.append(f"\n=== Page {page['number']} / Chapter {page['chapter']} / Scene {page['scene']} ===")
        for ref in page["references"]:
            if ref["available"]:
                lines.append(f"Attach Image {ref['image']} = {ref['name']}: {ref['file']}")
        lines.append(page["prompt"])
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
