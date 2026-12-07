"""Model-free Story Teller operations directly on project storage.

These work without the studio or any model. Mutations that the studio guards
take the same cross-process project lease, so they refuse to run while the
studio is generating, storyboarding or rendering for that project.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import re
import tempfile
import time

from mcp_studio import ActionError

SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}\Z")
IMAGE_TYPES = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpg"}
PROTECTED_METADATA = {"state_version", "current_chapter", "total_scenes_written", "created_at", "word_count"}
MAX_INLINE_TEXT = 60000


def window(payload, key, offset=0, limit=20):
    """Return ``payload`` with only a page of its ``key`` list, plus the total count."""
    items = payload.get(key)
    if not isinstance(items, list):
        return payload
    offset, limit = max(0, int(offset)), max(1, int(limit))
    shown = items[offset:offset + limit]
    return dict(payload, **{key: shown, f"{key}_total": len(items), f"{key}_offset": offset,
                            f"{key}_more": max(0, len(items) - offset - len(shown))})


def image_kind(data):
    for magic, kind in IMAGE_TYPES.items():
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def read_image_input(image_path=None, image_base64=None, limit=50 * 1024 * 1024):
    """Image bytes from an absolute local file path or base64 (a data: URL is accepted)."""
    if bool(image_path) == bool(image_base64):
        raise ActionError("Provide exactly one of image_path (absolute file path) or image_base64.")
    if image_path:
        path = Path(image_path).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise ActionError(f"image_path must be an existing absolute file path: {image_path}")
        if path.stat().st_size > limit:
            raise ActionError(f"Image is larger than {limit // (1024 * 1024)} MB")
        data = path.read_bytes()
    else:
        import base64
        import binascii
        value = image_base64.split(",", 1)[1] if image_base64.startswith("data:") else image_base64
        try:
            data = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ActionError("image_base64 is not valid base64 data") from exc
        if len(data) > limit:
            raise ActionError(f"Image is larger than {limit // (1024 * 1024)} MB")
    if not image_kind(data):
        raise ActionError("The image must be PNG, JPEG or WebP")
    return data


class LocalStudio:
    def __init__(self, projects_dir):
        self.root = Path(projects_dir).expanduser().absolute()

    # ─── Plumbing ────────────────────────────────────────────────────────────

    def path(self, project, *, must_exist=True) -> Path:
        if not isinstance(project, str) or not SLUG.fullmatch(project):
            raise ActionError("Use the project slug returned by list_projects, e.g. my_story")
        path = self.root / project
        if path.is_symlink() or (must_exist and not (path / "state.json").is_file()):
            raise ActionError(f"Project '{project}' does not exist")
        return path

    def config(self):
        import config
        config.PROJECTS_DIR = str(self.root)
        return config

    @contextlib.contextmanager
    def guard(self, project):
        from pipeline.project_lock import ProjectBusy, project_guard
        try:
            with project_guard(self.root, project):
                yield
        except ProjectBusy as exc:
            raise ActionError(f"{exc} The studio may be writing, storyboarding or rendering this project.") from exc

    def busy(self, project):
        from pipeline.project_lock import project_busy
        return project_busy(self.root, project)

    def storage(self, project):
        """The studio's storage pipeline (no model is initialized)."""
        self.config()
        from pipeline.orchestrator import PipelineOrchestrator
        pipeline = PipelineOrchestrator(project, initialize_models=False)
        pipeline.load_project()
        return pipeline

    def chapter_text(self, project, number):
        path = self.path(project) / "chapters" / f"chapter_{int(number):03d}.md"
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            raise ActionError(f"Chapter {number} of '{project}' has no committed text") from None

    def write_export(self, project, filename, data):
        folder = self.path(project) / "exports"
        if folder.is_symlink():
            raise ActionError("The project's exports folder must not be a symlink")
        folder.mkdir(exist_ok=True)
        data = data.encode("utf-8") if isinstance(data, str) else data
        fd, temporary = tempfile.mkstemp(prefix=".export-", dir=folder)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(temporary, folder / filename)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return {"path": str(folder / filename), "bytes": len(data)}

    def text_export(self, project, filename, text):
        result = self.write_export(project, filename, text)
        if len(text) <= MAX_INLINE_TEXT:
            result["content"] = text
        else:
            result["content"] = text[:MAX_INLINE_TEXT]
            result["content_truncated"] = True
        return result

    def safe_file(self, path):
        """An existing file inside the projects directory, without following links outside it."""
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if self.root.resolve() not in resolved.parents or not resolved.is_file():
            raise ActionError("Path must be an existing file inside the Story Teller projects directory")
        return resolved

    @staticmethod
    def prune_derived(project_dir):
        from pipeline.image_prompts import prune
        from pipeline.manga import prune as prune_manga
        prune(str(project_dir))
        prune_manga(str(project_dir))

    # ─── Story bible, chapters and destructive maintenance ───────────────────

    def update_state(self, project, updates, replace_characters=False, expected_version=None):
        if not isinstance(updates, dict) or not updates or set(updates) - {"metadata", "characters", "world", "plot"}:
            raise ActionError("updates may contain only metadata, characters, world and plot")
        metadata = updates.get("metadata", {})
        if not isinstance(metadata, dict) or set(metadata) & PROTECTED_METADATA:
            raise ActionError("metadata must be an object; counters and state versions are managed by Story Teller: "
                              + ", ".join(sorted(PROTECTED_METADATA)))
        for key in ("characters", "world", "plot"):
            if key in updates and not isinstance(updates[key], dict):
                raise ActionError(f"{key} must be an object")
        from memory.state_manager import StateManager
        directory = self.path(project)
        with self.guard(project):
            manager = StateManager(str(directory))
            current = int(manager.load().get("metadata", {}).get("state_version", 0))
            if expected_version is not None and expected_version != current:
                raise ActionError(f"State changed: expected version {expected_version}, current version is {current}. "
                                  "Reload with get_project and retry.")
            manager.apply_state_update(copy.deepcopy(updates),
                                       replace_characters=bool(replace_characters and "characters" in updates))
            state = manager.load()
        return {"project": project, "state_version": state["metadata"].get("state_version", 0), "state": state}

    def edit_chapter(self, project, chapter, content):
        content = (content or "").strip()
        if not content:
            raise ActionError("content is required and cannot be empty")
        self.path(project)
        with self.guard(project):
            pipeline = self.storage(project)
            try:
                result = pipeline.update_chapter_content(chapter, content)
            except FileNotFoundError as exc:
                raise ActionError(str(exc)) from exc
            self.prune_derived(pipeline.project_dir)
        return {"status": "ok", **result}

    def delete_data(self, project, scope, confirm, from_chapter=None):
        if confirm != project:
            raise ActionError(f"This permanently deletes data. Set confirm to the exact project slug '{project}' "
                              "after the user explicitly approved it.")
        directory = self.path(project)
        with self.guard(project):
            if scope == "project":
                self.config()
                from pipeline.orchestrator import PipelineOrchestrator
                if not PipelineOrchestrator.delete_project(project):
                    raise ActionError("Project not found")
                return {"status": "ok", "deleted": "project", "project": project}
            pipeline = self.storage(project)
            if scope == "chapters_from":
                if not isinstance(from_chapter, int) or from_chapter < 1:
                    raise ActionError("from_chapter must be an integer >= 1")
                result = pipeline.delete_chapters_from(from_chapter)
                self.prune_derived(directory)
                return result
            pipeline.state_manager.reset_generated()
            pipeline.vector_store.prune_chapters(0)
            self.prune_derived(directory)
            batch = directory / "manga" / "batch.json"
            if batch.is_file():
                batch.unlink()
            return {"status": "ok", "message": "Generated content cleared"}

    def continuity(self, project):
        self.path(project)
        return self.storage(project).continuity_report()

    def world_bible(self, project):
        directory = self.path(project)
        json_path, md_path = directory / "world_bible.json", directory / "world_bible.md"
        if not json_path.is_file():
            raise ActionError("World Bible not generated yet. Use action='build' first.")
        return {"world_bible": json.loads(json_path.read_text(encoding="utf-8")),
                "markdown": md_path.read_text(encoding="utf-8") if md_path.is_file() else ""}

    def build_world_bible(self, project, max_chapters=999):
        directory = self.path(project)
        from pipeline.world_bible import WorldBibleGenerator
        bible = WorldBibleGenerator(project_dir=str(directory), llm=None).generate(max_chapters=max_chapters)
        return {"status": "ok", "use_llm": False, "locations": len(bible.locations), "factions": len(bible.factions),
                "objects": len(bible.objects), "rules": len(bible.rules), "events": len(bible.events),
                "relationships": len(bible.relationships), "markdown_path": str(directory / "world_bible.md"),
                "json_path": str(directory / "world_bible.json")}

    def export_files(self, project, fmt):
        directory = self.path(project)
        from pipeline.exporter import StoryExporter, epub_available
        exporter = StoryExporter(project_dir=str(directory), output_dir=str(directory))
        if fmt == "md":
            files = {"markdown": exporter.export_markdown()}
        elif fmt == "txt":
            files = {"txt": exporter.export_txt()}
        elif fmt == "epub":
            if not epub_available():
                raise ActionError("ebooklib is not installed. Run: venv/bin/pip install ebooklib")
            files = {"epub": exporter.export_epub()}
        else:
            files = exporter.export_all(include_epub=epub_available())
        return {"status": "ok", "format": fmt, "files": files}

    # ─── Combine & Polish versions ───────────────────────────────────────────

    def versions(self, project, action, suffix=None, new_name=None):
        from pipeline import story_versions
        directory = str(self.path(project))
        try:
            if action == "list":
                return {"versions": story_versions.list_versions(directory)}
            if action == "read":
                return story_versions.read_version(directory, suffix or "latest")
            if action == "rename":
                return story_versions.rename_version(directory, suffix, new_name)
            if action == "delete":
                deleted = story_versions.delete_version(directory, suffix)
            else:
                deleted = story_versions.delete_all(directory)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            raise ActionError(str(exc)) from exc
        from pipeline.image_prompts import prune
        prune(directory)
        return {"status": "ok", "deleted": deleted}

    # ─── Scene image prompts (1-3 highlights per chapter or polished story) ──

    def prompt_source(self, project, source):
        directory = self.path(project)
        if re.fullmatch(r"chapter:[1-9][0-9]*", source or ""):
            path = directory / "chapters" / f"chapter_{int(source.split(':')[1]):03d}.md"
        elif re.fullmatch(r"story:[A-Za-z0-9_-]+", source or ""):
            suffix = source.split(":", 1)[1]
            path = directory / ("combined_polished" + ("" if suffix == "latest" else "_" + suffix) + ".md")
        else:
            raise ActionError("source must be chapter:<number>, story:latest or story:<version suffix>")
        try:
            return directory, path.read_text(encoding="utf-8")
        except OSError:
            raise ActionError("Story source not found") from None

    def image_prompts(self, project, source):
        from pipeline import image_prompts
        directory, text = self.prompt_source(project, source)
        result = dict(image_prompts.read(str(directory), text), source=source)
        raw = image_prompts._path(str(directory), text)
        if os.path.isfile(raw) and json.loads(Path(raw).read_text(encoding="utf-8")).get("status") == "generating" \
                and self.busy(project):
            result.update(status="generating", error="")
        return result

    # ─── Manga: cast sheet, style, storyboards, exports, ComfyUI ─────────────

    def manga_overview(self, project):
        from pipeline import manga
        directory = str(self.path(project))
        return {"cast": list(manga.read_cast(directory).values()), "style": manga.stored_style(directory),
                "engines": list(manga.ENGINES), "style_defaults": manga.STYLE_DEFAULTS}

    def manga_style(self, project, data):
        from pipeline import manga
        saved = manga.save_style(str(self.path(project)), copy.deepcopy(data or {}))
        saved.pop("genre", None)
        return {"style": saved}

    def _character(self, character):
        from pipeline import manga
        if not manga.valid_name(character):
            raise ActionError("Invalid character name (1-60 characters, no slashes or control characters)")
        return manga

    def manga_cast(self, project, character, data):
        manga = self._character(character)
        return {"entry": manga.update_cast_entry(str(self.path(project)), character, copy.deepcopy(data or {}))}

    def manga_delete_cast(self, project, character):
        manga = self._character(character)
        manga.delete_cast_entry(str(self.path(project)), character)
        return {"status": "ok"}

    def manga_reference(self, project, character, data, analyze=False, mode=None):
        manga = self._character(character)
        try:
            entry, warning = manga.set_reference(str(self.path(project)), character, data, mode=mode, analyze=analyze)
        except ValueError as exc:
            raise ActionError(str(exc)) from exc
        return {"entry": entry, "warning": warning,
                "path": str(self.path(project) / "manga" / entry["reference"]) if entry["reference"] else ""}

    def manga_reference_path(self, project, character):
        manga = self._character(character)
        path = manga.reference_path(str(self.path(project)), character)
        if not path or not os.path.isfile(path):
            raise ActionError(f"{character} has no reference image")
        return path

    def _board_status(self, project, directory, text, board):
        from pipeline import manga
        raw = manga._read_json(manga._path(directory, text), {})
        if raw.get("status") == "generating" and self.busy(project):
            return dict(board, status="generating", error="")
        return board

    def storyboard(self, project, chapter, page=None):
        from pipeline import manga, manga_render
        directory, text = str(self.path(project)), self.chapter_text(project, chapter)
        board = self._board_status(project, directory, text, manga.read(directory, text))
        title, chunks = manga.split_scenes(text)
        result = {"chapter": chapter, "status": board["status"], "error": board.get("error", ""),
                  "title": board.get("title") or title, "scene_count": len(chunks),
                  "storyboarded_scenes": len(board.get("scenes") or [])}
        pages = manga_render.flatten(board)
        if page is not None:
            match = next((p for p in pages if p["number"] == page), None)
            if not match:
                raise ActionError(f"Unknown page {page}; this storyboard has {len(pages)} pages")
            rendered = manga_render.render(board, manga.read_cast(directory), manga.read_style(directory))
            result["page"] = next(p for p in rendered["pages"] if p["number"] == page)
            return result
        result.update(page_count=len(pages), pages=pages,
                      warnings=list(dict.fromkeys(w for s in board.get("scenes") or [] for w in s.get("warnings") or [])))
        return result

    def storyboard_edit(self, project, chapter, op, page, panel, data):
        from pipeline import manga
        directory, text = str(self.path(project)), self.chapter_text(project, chapter)
        with self.guard(project):
            try:
                board = manga.edit(directory, text, op, page, panel, copy.deepcopy(data or {}))
            except LookupError as exc:
                raise ActionError(str(exc)) from exc
            except ValueError as exc:
                raise ActionError(str(exc)) from exc
        return {"status": board["status"], "page": page, "panel": panel,
                "pages": sum(len(scene.get("pages") or []) for scene in board.get("scenes") or [])}

    def _ready_board(self, project, chapter):
        from pipeline import manga
        directory, text = str(self.path(project)), self.chapter_text(project, chapter)
        board = manga.read(directory, text)
        if not board.get("scenes"):
            raise ActionError("Storyboard this chapter first (manga_storyboard action='prepare'/'save' or 'generate').")
        return directory, text, board

    def manga_export(self, project, chapter, fmt, unit):
        from pipeline import manga, manga_comfy, manga_render
        directory, text, board = self._ready_board(project, chapter)
        cast, style = manga.read_cast(directory), manga.read_style(directory)
        rendered = manga_render.render(board, cast, style)
        base = f"{project}_chapter_{chapter:03d}_manga"
        if fmt != "zip":
            return self.text_export(project, f"{base}_{fmt}_{unit}s.txt", manga_render.export_text(rendered, fmt, unit))
        manga_dir = os.path.join(directory, "manga")
        files = manga_comfy.workflow_files(board, cast, style, project, chapter)
        if style["comfy"]["engine"] == "qwen":
            for character, file in manga_comfy.reference_names(project, cast).items():
                path = os.path.join(manga_dir, cast[character]["reference"])
                if os.path.isfile(path):
                    files[f"comfyui/input/{file}"] = Path(path).read_bytes()
        for record in manga_comfy.read_lettered(directory, text).values():
            path = os.path.join(manga_dir, "renders", record["file"])
            if os.path.isfile(path):
                files[f"lettered/page_{record['page']:02d}.png"] = Path(path).read_bytes()
        return self.write_export(project, base + ".zip", manga_render.export_zip(rendered, board, manga_dir, files))

    def _target(self, board, page, panel):
        from pipeline import manga_comfy
        found = manga_comfy.find_page(board, page) if isinstance(page, int) else None
        if not found or (panel is not None and not 1 <= panel <= len(found["panels"])):
            raise ActionError("Unknown page or panel")
        return found

    def manga_workflow(self, project, chapter, page, panel=None):
        from pipeline import manga, manga_comfy
        directory, _, board = self._ready_board(project, chapter)
        found = self._target(board, page, panel)
        workflow = manga_comfy.build_workflow(project, chapter, found, panel, manga.read_cast(directory),
                                              manga.read_style(directory))
        name = f"{project}_ch{chapter:03d}_page_{page:02d}" + (f"_panel_{panel}" if panel else "") + ".json"
        return self.write_export(project, name, json.dumps(workflow, indent=2, ensure_ascii=False))

    def comfy_status(self):
        self.config()
        from pipeline import comfy_client
        try:
            return {"reachable": True, "url": comfy_client.base_url(), **comfy_client.options()}
        except (OSError, ValueError, comfy_client.ComfyError) as exc:
            return {"reachable": False, "url": comfy_client.base_url(), "error": str(exc)[:200],
                    "can_start_local": comfy_client.can_start_local()}

    def start_comfyui(self, wait=180):
        config = self.config()
        from pipeline import comfy_client
        import logger
        try:
            started = comfy_client.start_local(os.path.join(logger.LOGS_DIR, "comfyui.log"), wait=wait)
        except comfy_client.ComfyError as exc:
            raise ActionError(str(exc)) from exc
        return {"status": "started" if started else "already_running", "url": config.COMFYUI_URL}

    def render_status(self, project, chapter):
        from pipeline import manga, manga_comfy, comfy_client
        self.config()
        directory, text, board = self._ready_board(project, chapter)
        pending = any(job.get("status") in ("queued", "running")
                      for job in manga_comfy.read_jobs(directory, text).values())
        jobs, reachable = manga_comfy.refresh_jobs(directory, text, comfy_client)
        style = manga.read_style(directory)
        renders = os.path.join(directory, "manga", "renders")
        listed = []
        for job in sorted(jobs.values(), key=lambda j: j["key"]):
            page = manga_comfy.find_page(board, job["page"])
            fresh = page and (not job["panel"] or job["panel"] <= len(page["panels"])) \
                and manga_comfy.source_hash(page, job["panel"]) == job["source"]
            listed.append(dict(job, stale=not fresh, path=os.path.join(renders, job["file"]) if job.get("file") else ""))
        lettered = []
        for record in sorted(manga_comfy.read_lettered(directory, text).values(), key=lambda r: r["page"]):
            page = manga_comfy.find_page(board, record["page"])
            stale = not page or manga_comfy.lettered_stale(directory, text, page, style, record, jobs)
            lettered.append(dict(record, stale=stale, path=os.path.join(renders, record["file"])))
        result = {"jobs": listed, "lettered": lettered}
        if pending:
            result["comfyui_reachable"] = reachable
        return result

    def render_queue(self, project, chapter, page, panel=None):
        from pipeline import manga_comfy, comfy_client
        config = self.config()
        directory, text, board = self._ready_board(project, chapter)
        found = self._target(board, page, panel)
        try:
            return {"job": manga_comfy.queue_render(project, directory, text, chapter, found, panel, comfy_client)}
        except comfy_client.ComfyError as exc:
            raise ActionError(str(exc)) from exc
        except (OSError, ValueError):
            raise ActionError(f"ComfyUI is not reachable at {config.COMFYUI_URL}. Use manga_render "
                              "action='start_comfyui' or start ComfyUI, then retry.") from None

    def render_letter(self, project, chapter, page):
        from pipeline import manga, manga_comfy, comfy_client
        self.config()
        directory, text, board = self._ready_board(project, chapter)
        found = self._target(board, page, None)
        manga_comfy.refresh_jobs(directory, text, comfy_client)
        try:
            record = manga_comfy.build_lettered(directory, text, found, manga.read_style(directory))
        except ValueError as exc:
            raise ActionError(str(exc)) from exc
        return {"lettered": dict(record, path=os.path.join(directory, "manga", "renders", record["file"]))}

    def manga_batch_status(self, project):
        from pipeline import manga_batch
        return {"batch": manga_batch.status(str(self.path(project)))}

    # ─── Whole-story photographic page prompts and page images ──────────────

    def page_prompts(self, project):
        from pipeline import story_pages
        return story_pages.payload(str(self.path(project)))

    def clear_page_prompts(self, project, confirm):
        if confirm != project:
            raise ActionError(f"Clearing deletes saved page prompts. Set confirm to '{project}' after the user approved it.")
        from pipeline import story_pages
        with self.guard(project):
            try:
                return story_pages.clear(str(self.path(project)))
            except ValueError as exc:
                raise ActionError(str(exc)) from exc

    def export_page_prompts(self, project, fmt):
        from pipeline import story_pages
        directory = str(self.path(project))
        data = story_pages.payload(directory)
        if not data["pages"]:
            raise ActionError("Generate page prompts first (page_prompts action='start').")
        if data["stale"]:
            raise ActionError("The story, cast or prompt-planning rules changed. Update page prompts before exporting.")
        if fmt == "text":
            return self.text_export(project, f"{project}_page_prompts.txt", story_pages.export_text(data))
        if fmt == "json":
            return self.write_export(project, f"{project}_page_prompts.json", json.dumps(data, ensure_ascii=False, indent=2))
        return self.write_export(project, f"{project}_page_prompts.zip", story_pages.export_zip(directory, data))

    def page_characters(self, project):
        from pipeline import story_page_characters, story_pages
        directory = str(self.path(project))
        characters = story_page_characters.list_characters(directory, story_pages.payload(directory).get("pages", []))
        for character in characters:
            path = story_page_characters.image_path(directory, character["id"])
            character["image_path"] = str(path) if path else ""
        return {"characters": characters}

    def page_images(self, project):
        from pipeline import story_page_images
        return story_page_images.status(str(self.path(project)))

    def page_image_path(self, project, page):
        from pipeline import story_page_images
        path = story_page_images.image_path(str(self.path(project)), page)
        if not path:
            raise ActionError(f"No saved image for page {page}")
        return path

    # ─── Local manga (Groq storyboard -> local Qwen/ComfyUI pages) ───────────

    def local_manga(self, project):
        from pipeline import local_manga
        return local_manga.status(str(self.path(project).resolve()))

    def local_manga_export(self, project, fmt):
        data = self.local_manga(project)
        pages = data.get("pages", [])
        if not pages:
            raise ActionError("Generate local Manga storyboards first (local_manga action='start').")
        if fmt == "json":
            return self.write_export(project, f"{project}_local_manga.json", json.dumps(data, ensure_ascii=False, indent=2))
        lines = ["Local Qwen Manga", f"Status: {data.get('status', 'idle')}."]
        for page in pages:
            lines.extend([f"=== Page {page['number']} / Chapter {page['chapter']} / Scene {page['scene']} ===",
                          f"Status: {page.get('status', 'queued')}.", str(page.get("prompt", ""))])
        return self.text_export(project, f"{project}_local_manga.txt", "\n\n".join(lines))

    def local_manga_image(self, project, page, version=None):
        from pipeline import local_manga
        directory = self.path(project).resolve()
        try:
            path = local_manga.image_path(str(directory), page, version=version)
        except ValueError as exc:
            raise ActionError(str(exc)) from exc
        if not path:
            raise ActionError(f"No saved local Manga image for page {page}")
        return str(self.safe_file(path))

    # ─── Finished manga page library ─────────────────────────────────────────

    def _library(self):
        from pipeline import manga_library
        return manga_library

    def manga_pages(self, project):
        library = self._library()
        data = library.payload(self.path(project))
        folder = self.path(project) / "manga_pages"
        for page in data.get("pages", []):
            page["path"] = str(folder / page["filename"]) if page.get("filename") else ""
        return data

    def upload_manga_page(self, project, label, data, after=None, before=None, has_before=False):
        library = self._library()
        position = {"after": after} if after is not None else {}
        if has_before:
            position["before"] = before
        try:
            return library.upload(self.path(project), label, data, **position)
        except (ValueError, OSError) as exc:
            raise ActionError(str(exc)) from exc

    def rename_manga_page(self, project, label, new_label):
        library = self._library()
        try:
            return library.rename(self.path(project), label, new_label)
        except (ValueError, OSError) as exc:
            raise ActionError(str(exc)) from exc

    def manga_page_path(self, project, label):
        library = self._library()
        try:
            path = library.image_path(self.path(project), label)
        except (ValueError, OSError) as exc:
            raise ActionError(str(exc)) from exc
        if path is None:
            raise ActionError(f"Manga page '{label}' not found")
        return str(path)

    def manga_page_generation(self, project):
        from pipeline import manga_page_generation
        return manga_page_generation.status(self.path(project))

    # ─── Activity, logs and durable jobs ─────────────────────────────────────

    def activity(self, project="", source="", level="", search="", limit=50, before=0):
        import activity
        import logger
        if source and source not in activity.SOURCES:
            raise ActionError("Unknown activity source; choose one of: " + ", ".join(activity.SOURCES))
        activity.ingest_process_logs(logger.LOGS_DIR)
        return activity.query(limit=limit, before=before, project=project[:120], source=source, level=level,
                              search=search[:240])

    def raw_log(self, log, lines=200, search=""):
        import activity
        import logger
        names = {"app": "app.log", "llm": "llm.log", "error": "error.log", "comfyui": "comfyui.log",
                 "llama": "llama_server.log", "studio": "studio.log"}
        path = Path(logger.LOGS_DIR) / names[log]
        output = []
        if path.is_file():
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 524288))
                data = handle.read().decode("utf-8", errors="replace")
            output = [activity.redact(line) for line in data.splitlines() if not search or search.lower() in line.lower()]
        return {"log": log, "file": str(path), "available": path.is_file(), "lines": output[-lines:]}

    def jobs(self):
        self.config()
        from pipeline.job_store import JobStore
        return {"jobs": JobStore().status(), "checked_at": time.time()}
