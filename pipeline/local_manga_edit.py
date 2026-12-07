"""Local-only storyboard editing and lettering; no model or render dispatch."""
import copy
import hashlib
import io
from pathlib import Path
import time

from PIL import Image


def _editable(page):
    return {"panels": copy.deepcopy(page["panels"]), "page_turn_hook": page.get("page_turn_hook", "")}


def _ending_signature(page):
    ending = page.get("context", {}).get("ending_context", {})
    return {"wardrobe": ending.get("wardrobe", {}), "location": ending.get("location"),
            "people": [actor.get("name") for actor in ending.get("characters", [])]}


def _visual(page):
    return [{key: value for key, value in panel.items() if key != "dialogue"} for panel in page["panels"]]


def _reletter(core, project_dir, record, page, options):
    old = record.get("file", "")
    if not core._page_image(project_dir, record):
        return False
    unlettered = core._path(project_dir, old.replace("_lettered", ""))
    if not unlettered.is_file():
        return False
    image_data = unlettered.read_bytes()
    with Image.open(io.BytesIO(image_data)) as image:
        canvas = image.convert("RGB")
    style = copy.deepcopy(record.get("render_style")) or core._style(project_dir, options)
    style["comfy"].update(page_width=canvas.width, page_height=canvas.height)
    border = style["comfy"]["border"]
    rectangles = [(x + border, y + border, max(1, width - 2 * border), max(1, height - 2 * border))
                  for x, y, width, height in core.manga_comfy._page_plan(page, style)]
    bubbles, warnings = core.manga_letter.letter(canvas, page["panels"], rectangles, style)
    _, fingerprint = core._render_recipe(record, page, record.get("references_hash"), style)
    file = f"renders/page_{record['number']:04d}_{fingerprint}_lettered.png"
    core._bytes(core._path(project_dir, file.replace("_lettered", "")), image_data)
    core._bytes(core._path(project_dir, file), core.manga_letter.png(canvas))
    core._write(project_dir, f"renders/page_{record['number']:04d}_{fingerprint}.lettering.json", {"bubbles": bubbles, "warnings": warnings})
    record.update(file=file, fingerprint=fingerprint, status="ready", error="", updated_at=time.time())
    core._record_render(record, style)
    return True


def edit_page(project_dir, number, data, client=None):
    from pipeline import local_manga as core
    if type(number) is not int or number < 1 or not isinstance(data, dict) or set(data) != {"revision", "script"}:
        raise ValueError("Send a page number, its current revision, and its editable script.")
    if type(data["revision"]) is not int or data["revision"] < 1:
        raise ValueError("Page revision must be a positive integer.")
    changes = data["script"]
    if not isinstance(changes, dict) or set(changes) - {"panels", "page_turn_hook"} or not isinstance(changes.get("panels"), list):
        raise ValueError("Edit only the page's panels and page-turn hook.")
    if not 1 <= len(changes["panels"]) <= 8:
        raise ValueError("Use between one and eight readable panels on this page.")
    project_dir = str(Path(project_dir).resolve())
    with core._LOCK:
        event = core.threading.Event()
        core._claim_job(project_dir, event)
        try:
            state = core._read(project_dir, "run.json", {})
            record = next((row for row in state.get("pages", []) if row.get("number") == number), None)
            if not record or record.get("superseded"):
                raise ValueError("Choose a current saved storyboard page to edit.")
            if data["revision"] != record.get("revision", 1):
                raise core.RevisionConflictError("This page changed since you opened it. Reload the latest revision before saving.")
            chapters = core._chapters(project_dir)
            chapter_text = dict(chapters).get(record["chapter"])
            chunks = core._scenes(chapter_text or "")
            if not 0 < record["scene"] <= len(chunks):
                raise ValueError("This source scene changed. Remake its storyboard before editing.")
            source = chunks[record["scene"] - 1]
            sha = hashlib.sha256(source.encode()).hexdigest()
            if record.get("source_sha256") != sha:
                raise ValueError("This source scene changed. Remake its storyboard before editing.")
            cast = core.story_page_identity.read_cast(project_dir, chapters)
            identity = core.story_page_identity.build_context(project_dir, record["chapter"], record["scene"] - 1, source, chapter_text, cast)
            old_page = copy.deepcopy(record["script"])
            # All identity and scene coordinates remain server-owned. This is
            # a render-only user override, never a change to the story canon.
            candidate = {"wardrobe": copy.deepcopy(old_page.get("wardrobe", {})),
                         "scene_context": {"transition": old_page.get("context", {}).get("transition", "new_scene"),
                             "location": old_page.get("context", {}).get("location", "Not specified"),
                             "time": old_page.get("context", {}).get("time", "Not specified")},
                         "continuity": record.get("continuity", ""), "pages": [copy.deepcopy(changes)]}
            clean = core._validate(candidate, cast, identity, source_text=source)
            page = dict(old_page, **clean["pages"][0])
            page.pop("character_stages", None)
            if identity.get("character_stages"):
                page["character_stages"] = copy.deepcopy(identity["character_stages"])
            context = (copy.deepcopy(old_page["context"]) if _visual(old_page) == _visual(page) and old_page.get("context")
                       else core.build_page_context(page, scene_context=clean["scene_context"]))
            page["context"] = context
            manual = dict(old_page.get("context", {}).get("ending_context", {}).get("manual_outfits", {}))
            bases = dict(old_page.get("context", {}).get("ending_context", {}).get("manual_base_outfits", {}))
            old_outfits = old_page.get("context", {}).get("ending_context", {}).get("wardrobe", {})
            for name, outfit in context["ending_context"].get("wardrobe", {}).items():
                if old_outfits.get(name) != outfit:
                    manual[name] = outfit
                    bases.setdefault(name, old_outfits.get(name, ""))
            context["ending_context"].update(manual_outfits=manual, manual_base_outfits=bases)
            record["versions"] = core._versions(record)
            core._archive(project_dir, record, "edit")
            record.update(script=page, revision=record.get("revision", 1) + 1, manual_edit=True,
                          dirty=True, status="stale", error="Storyboard edited. Remake this image to apply visual changes.", updated_at=time.time())
            record["panel_count"] = len(page["panels"])
            options = core.settings(project_dir)
            style = core._style(project_dir, options)
            record["prompt"] = "\n\n".join(core.manga_comfy.qwen_prompts(panel, page, cast, style, {}, (options["width"], options["height"]))[0] for panel in page["panels"])
            rows = [row for row in state["pages"] if row.get("chapter") == record["chapter"] and row.get("scene") == record["scene"] and not row.get("superseded")]
            working = core._read(project_dir, core._working_path(record["chapter"], record["scene"]), {})
            result = working.get("result") if working.get("source_sha256") == sha else None
            result = copy.deepcopy(result) if result else core._script_result(rows)
            index = record.get("scene_page_index", 0)
            result["pages"][index] = _editable(page)
            manual_pages = set(working.get("manual_pages", [])) | {index}
            core._write(project_dir, core._working_path(record["chapter"], record["scene"]), {
                "source_sha256": sha, "planner_signature": core._planner_signature(project_dir, cast, options),
                "result": result, "manual_pages": sorted(manual_pages), "updated_at": time.time()})
            if _ending_signature(old_page) != _ending_signature(page):
                marker = record["chapter"], record["scene"], index
                for later in state["pages"]:
                    if not later.get("superseded") and (later["chapter"], later["scene"], later.get("scene_page_index", 0)) > marker:
                        later.update(needs_review=True, status="stale", error="Earlier scene continuity was edited. Continue or remake this source scene to review it.")
            if _visual(old_page) == _visual(page):
                try:
                    updated = _reletter(core, project_dir, record, page, options)
                except (OSError, ValueError, RuntimeError):
                    updated = False
                if not updated:
                    record["error"] = "Lettering saved. The original unlettered image is unavailable; remake the image to update it."
            core._save(project_dir, state, status="stopped", phase="edited", message="Storyboard edits saved. Existing image versions are preserved.", error="")
            core.manga_library.publish_generated(project_dir)
        finally:
            core._finish_job(project_dir, None)
    return core.status(project_dir, client)
