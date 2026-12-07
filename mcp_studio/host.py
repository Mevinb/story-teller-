"""Run Story Teller's single-call model steps with the connected agent's own model.

``prepare`` returns the exact system/user prompts the studio would send; the agent
answers with JSON, and ``save`` validates it with the studio's own validators and
stores it through the normal pipeline functions (by replaying the agent's answers
as the model output), so caches, activity and the studio UI stay identical.
"""
from __future__ import annotations

import copy

from mcp_studio import ActionError


class _Reply:
    def __init__(self, data):
        self._data = data

    def as_json(self):
        return self._data


class ReplayModel:
    """A model whose responses are answers the host agent already wrote."""

    def __init__(self, replies):
        self._replies = list(replies)

    def generate(self, prompt="", system="", **_):
        if not self._replies:
            raise ValueError("The host agent supplied fewer answers than the pipeline requested.")
        return _Reply(self._replies.pop(0))

    def get_name(self):
        return "host-agent"


STORYBOARD_SCHEMA = {
    "wardrobe": {"Exact Name": "outfit worn in this scene"},
    "pages": [{"page_turn_hook": "why the reader turns the page, or empty",
               "panels": [{"size": "splash|large|medium|small",
                           "shot": "establishing|wide|full|medium|closeup|extreme_closeup",
                           "angle": "eye_level|high|low|overhead|side|behind|dutch|pov",
                           "setting": "...", "lighting": "...", "description": "...",
                           "characters": [{"name": "Exact Name", "expression": "...", "pose": "...",
                                           "action": "...", "outfit": "only if different"}],
                           "extras": "", "dialogue": [{"speaker": "Exact Name or empty",
                                                       "type": "speech|thought|narration|sfx", "text": "..."}]}]}],
}


def _chapter_context(local, project, chapter):
    from pipeline import manga
    from pipeline.image_prompts import adult_content
    directory, text = str(local.path(project)), local.chapter_text(project, chapter)
    title, chunks = manga.split_scenes(text)
    if not chunks:
        raise ActionError("This chapter has no prose to storyboard.")
    cast, style = manga.read_cast(directory), manga.read_style(directory)
    outline = manga.scene_outline(directory, chapter, text)
    notes = outline if len(outline) == len(chunks) else [None] * len(chunks)
    adult = adult_content(manga.project_genre(directory), text)
    return directory, text, title, chunks, cast, style, notes, adult


def prepare_storyboard(local, project, chapter, scene=None):
    from pipeline import manga
    directory, text, title, chunks, cast, style, notes, adult = _chapter_context(local, project, chapter)
    board = manga.read(directory, text)
    prior = board.get("scenes") or []
    if scene is not None and not 0 <= scene < len(chunks):
        raise ActionError(f"scene must be between 0 and {len(chunks) - 1}")
    targets = [scene] if scene is not None else list(range(len(chunks)))
    system, requests = None, []
    for index in targets:
        previous = (prior[index - 1].get("wardrobe") or {}) if 0 < index <= len(prior) else {}
        system, prompt = manga.storyboard_request(title, index, len(chunks), chunks[index], cast, style,
                                                  previous, notes[index], adult)
        requests.append({"scene": index, "prompt": prompt})
    return {
        "chapter": chapter, "title": title, "scene_count": len(chunks), "current_status": board["status"],
        "cast": list(cast), "system": system, "requests": requests, "schema": STORYBOARD_SCHEMA,
        "instructions": (
            "For each request, act on `system` with the request `prompt` as the user message and produce one JSON "
            "storyboard object per scene (shape in `schema`; at most 8 pages per scene and 1-8 panels per page). "
            "Work through scenes in order and carry each scene's wardrobe into the next unless the prose changes it. "
            "Then call manga_storyboard action='save' with storyboards=[{scene, storyboard}, ...]: all scenes for a "
            "new board, or any subset to replace scenes of a complete board."),
    }


def save_storyboard(local, project, chapter, storyboards):
    from pipeline import manga
    directory, text, _, chunks, cast, _, notes, _ = _chapter_context(local, project, chapter)
    roster = list(cast)
    answers, errors = {}, []
    for item in storyboards:
        index = item.get("scene") if isinstance(item, dict) else None
        data = item.get("storyboard") if isinstance(item, dict) else None
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(chunks):
            errors.append(f"scene index {index!r} is outside 0..{len(chunks) - 1}")
            continue
        if index in answers:
            errors.append(f"scene {index} was supplied twice")
            continue
        try:
            manga.clean_scene(copy.deepcopy(data), roster)
        except ValueError as exc:
            errors.append(f"scene {index}: {exc}")
            continue
        answers[index] = data
    if errors:
        raise ActionError("Nothing was saved. Fix these storyboards and save again: " + "; ".join(errors))
    if not answers:
        raise ActionError("Supply at least one storyboard")
    with local.guard(project):
        board = manga.read(directory, text)
        complete = len(board.get("scenes") or []) == len(chunks) and board["status"] in ("ready", "failed")
        if len(answers) == len(chunks):
            result = manga.generate(directory, text, ReplayModel([answers[i] for i in range(len(chunks))]),
                                    force=True, outline=notes)
        elif complete:
            for index in sorted(answers):
                result = manga.generate(directory, text, ReplayModel([answers[index]]), force=True, scene=index,
                                        outline=notes)
                if result["status"] != "ready":
                    break
        else:
            missing = sorted(set(range(len(chunks))) - set(answers))
            raise ActionError(f"This chapter has no complete storyboard yet; also supply scenes {missing}.")
    if result["status"] != "ready":
        raise ActionError(f"Storyboard was not saved: {result.get('error', 'unknown error')}")
    return {"status": "ready", "chapter": chapter, "saved_scenes": sorted(answers),
            "pages": sum(len(scene.get("pages") or []) for scene in result.get("scenes") or []),
            "warnings": list(dict.fromkeys(w for s in result.get("scenes") or [] for w in s.get("warnings") or []))}


def prepare_image_prompts(local, project, source):
    from pipeline import image_prompts, manga
    directory, text = local.prompt_source(project, source)
    system, prompt = image_prompts.request(text, manga.project_genre(str(directory)))
    return {"source": source, "system": system, "prompt": prompt,
            "schema": {"highlights": [{"title": "...", "context": "brief scene context",
                                       "characters": ["exact character name"], "prompt": "visual description"}]},
            "instructions": "Act on `system` with `prompt` as the user message, then call scene_image_prompts "
                            "action='save' with the resulting JSON object as `result`."}


def save_image_prompts(local, project, source, result):
    from pipeline import image_prompts, manga
    directory, text = local.prompt_source(project, source)
    try:
        image_prompts.highlights_from(copy.deepcopy(result))
    except ValueError as exc:
        raise ActionError(f"Nothing was saved: {exc}") from exc
    with local.guard(project):
        saved = image_prompts.generate(str(directory), text, ReplayModel([result]), force=True,
                                       genre=manga.project_genre(str(directory)))
    if saved["status"] != "ready":
        raise ActionError(f"Scene prompts were not saved: {saved.get('error', 'unknown error')}")
    return dict(saved, source=source)
