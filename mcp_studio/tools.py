"""MCP tools covering every Story Teller studio feature beyond core authoring.

Model-free work runs directly on project storage. Features that need the studio's
own models or background workers go through the running studio's API (start it
with ``studio_server``). Several steps can instead use the connected agent's own
model through ``prepare``/``save`` actions.
"""
import functools
import io
from typing import Annotated, Any, Literal
from urllib.parse import quote

from mcp.server.mcpserver import Image
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from mcp_studio import ActionError
from mcp_studio.local import LocalStudio, read_image_input, window
from mcp_studio.studio import StudioClient
from mcp_studio import host

Project = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$", description="Project slug from list_projects")]
ChapterNo = Annotated[int, Field(ge=1, description="One-based chapter number")]
PageNo = Annotated[int, Field(ge=1)]
Wait = Annotated[float, Field(ge=0, le=120, description="Seconds to wait for new progress events")]
Offset = Annotated[int, Field(ge=0)]
Limit = Annotated[int, Field(ge=1, le=200)]
SENSITIVE_SETTINGS = {"GROQ_API_KEY", "GROQ_API_KEYS", "GEMINI_API_KEY", "GEMINI_API_KEYS",
                      "OPENROUTER_API_KEY", "OPENROUTER_API_KEYS"}
LONG = 900.0

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)
STUDIO = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)


class StoryboardAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene: int = Field(ge=0, description="Zero-based scene index from the prepare step")
    storyboard: dict[str, Any] = Field(description="The JSON storyboard your model wrote for this scene")


def _safe(fn):
    """Return clean tool errors for expected failures instead of raw exceptions."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ActionError:
            raise
        except ImportError as exc:
            raise ActionError(f"This feature needs the full Story Teller environment (venv with requirements.txt): "
                              f"{exc}") from exc
        except (ValueError, LookupError, OSError) as exc:
            raise ActionError(str(exc) or type(exc).__name__) from exc
    return wrapper


def _require(**values):
    missing = [name for name, value in values.items() if value is None or value == ""]
    if missing:
        raise ActionError("This action requires: " + ", ".join(missing))


def register(server, local: LocalStudio, studio: StudioClient):
    def tool(annotations):
        def decorate(fn):
            return server.tool(annotations=annotations)(_safe(fn))
        return decorate

    def p(project):
        return f"/api/project/{quote(project, safe='')}"

    def live_or_local(remote, fallback):
        if studio.reachable():
            return dict(remote(), studio_running=True)
        return dict(fallback(), studio_running=False,
                    note="The studio is not running, so this is the saved state; nothing can be running.")

    # ─── Story bible, chapters, maintenance ──────────────────────────────────

    @tool(WRITE)
    def update_project_state(project: Project, updates: dict[str, Any], replace_characters: bool = False,
                             expected_version: Annotated[int, Field(ge=0)] | None = None) -> dict:
        """Story Bible editor: merge metadata (title, genre, premise, setting, themes, ...), characters,
        world and plot into canonical state, like the studio's Bible page.

        replace_characters=True replaces the entire character map (characters not listed are removed).
        For facts established while authoring, prefer update_memory. Never store guessed facts.
        """
        return local.update_state(project, updates, replace_characters, expected_version)

    @tool(DESTRUCTIVE)
    def edit_chapter(project: Project, chapter: ChapterNo, content: Annotated[str, Field(min_length=1)]) -> dict:
        """Replace a committed chapter's complete Markdown text, like the studio's reader editor.

        Later chapters' memory is re-synchronized; scene prompts and manga storyboards for the old prose
        become stale. Read the chapter first and send the full revised text.
        """
        return local.edit_chapter(project, chapter, content)

    @tool(DESTRUCTIVE)
    def delete_project_data(project: Project, scope: Literal["chapters_from", "generated", "project"], confirm: str,
                            from_chapter: Annotated[int, Field(ge=1)] | None = None) -> dict:
        """Permanently delete story data. Only call after the user explicitly asked for it.

        scope: chapters_from (chapter `from_chapter` and every later chapter, with their memory),
        generated (all chapters/plot/vectors; keeps premise, characters and manga setup), or project
        (the whole project folder). `confirm` must equal the project slug.
        """
        return local.delete_data(project, scope, confirm, from_chapter)

    @tool(READ)
    def continuity_report(project: Project) -> dict:
        """Deterministic continuity overview: unresolved threads, planted seeds, character statuses,
        active motifs, narrative phase and warnings. No model call."""
        return local.continuity(project)

    @tool(WRITE)
    def world_bible(project: Project, action: Literal["read", "build"] = "read", use_llm: bool = False,
                    max_chapters: Annotated[int, Field(ge=1)] = 999) -> dict:
        """Read or (re)build the World Bible (locations, factions, objects, rules, events, relationships).

        build with use_llm=false is fast regex extraction done locally; use_llm=true asks the running
        studio's model for richer extraction.
        """
        if action == "read":
            return local.world_bible(project)
        if not use_llm:
            return local.build_world_bible(project, max_chapters)
        return studio.json("POST", p(project) + "/world-bible", json={"use_llm": True, "max_chapters": max_chapters},
                           timeout=LONG)

    @tool(DESTRUCTIVE)
    def polished_versions(project: Project,
                          action: Literal["list", "read", "rename", "delete", "delete_all"] = "list",
                          suffix: str | None = None, new_name: str | None = None, confirm: str | None = None) -> dict:
        """Manage saved Combine & Polish results (polished story + analysis).

        suffix 'latest' is the active version; others come from list. delete/delete_all are permanent and
        need confirm equal to the project slug. Start a new polish with polish_story.
        """
        if action in ("delete", "delete_all") and confirm != project:
            raise ActionError(f"Deleting is permanent; set confirm to '{project}' after the user approved it.")
        if action in ("rename", "delete"):
            _require(suffix=suffix)
        return local.versions(project, action, suffix, new_name)

    @tool(WRITE)
    def premise_architect(action: Literal["generate", "refine", "expand", "save"], project: Project | None = None,
                          idea: str = "", mode: Literal["auto", "continue", "rearchitect"] = "auto",
                          target_chapters: Annotated[int, Field(ge=1, le=150)] | None = None,
                          target_beats: Annotated[int, Field(ge=1, le=300)] | None = None,
                          steps: list[str] | None = None, characters: dict[str, Any] | None = None,
                          setting: str | None = None, themes: list[str] | None = None, model: str | None = None,
                          apply_to_bible: bool = False) -> dict:
        """Studio Premise Architect: turn an idea/draft into ordered story beats, refine or expand beats.

        generate/refine/expand use the running studio's model (pass `model` to pick one from
        studio_settings action='models'); generate works without a project for a brand-new story.
        save (model-free) stores `steps` as the project's numbered premise beats plus optional setting
        and themes. To use your own model instead, call prepare_writing_task stage='premise'.
        """
        if action == "save":
            _require(project=project, steps=steps)
            metadata = {"premise": "\n\n".join(f"{i + 1}. {step.strip()}" for i, step in enumerate(steps) if step.strip())}
            if setting is not None:
                metadata["setting"] = setting
            if themes is not None:
                metadata["themes"] = themes
            return local.update_state(project, {"metadata": metadata})
        body = {"model": model} if model else {}
        for key, value in (("characters", characters), ("setting", setting), ("themes", themes)):
            if value is not None:
                body[key] = value
        if action == "generate":
            body.update(idea=idea, mode=mode)
            if target_beats:
                body["target_beats"] = target_beats
            if target_chapters:
                body["target_chapters"] = target_chapters
            if project:
                body["apply_to_bible"] = apply_to_bible
            return studio.json("POST", (p(project) if project else "/api") + "/premise/generate", json=body,
                               timeout=LONG)
        _require(project=project, steps=steps)
        body["steps"] = steps
        if action == "expand" and target_beats:
            body["target_beats"] = target_beats
        return studio.json("POST", p(project) + f"/premise/{action}", json=body, timeout=LONG)

    # ─── Writing with the studio's own models ────────────────────────────────

    @tool(STUDIO)
    def generate_chapters(project: Project, chapter_count: Annotated[int, Field(ge=-1, le=20)] = 1,
                          pacing: Literal["slow", "moderate", "fast"] = "moderate", model: str | None = None,
                          chapter_title: str | None = None, scene_briefs: list[str] | None = None) -> dict:
        """Start the studio's own writing pipeline as a durable background job.

        Automatic: chapter_count 1-20 next chapters, or -1 to keep writing until the premise is covered.
        Guided: give chapter_title and scene_briefs (1-20) to write one chapter scene by scene from your briefs.
        Follow progress with generation_status; stop with cancel_generation. To write with your own model
        instead, use prepare_writing_task + save_draft + commit_draft.
        """
        if scene_briefs:
            _require(chapter_title=chapter_title)
            body = {"chapter_title": chapter_title, "scenes": scene_briefs, "scene_count": len(scene_briefs),
                    "pacing": pacing, "model": model or ""}
            return studio.json("POST", p(project) + "/generate/manual", json=body, timeout=120)
        if chapter_count == 0:
            raise ActionError("chapter_count must be 1-20, or -1 for the entire story")
        return studio.json("POST", p(project) + "/generate", json={"chapter_count": chapter_count, "pacing": pacing,
                                                                   "model": model or ""}, timeout=120)

    @tool(READ)
    def generation_status(project: Project, wait_seconds: Wait = 0, after_event_id: str | None = None) -> dict:
        """Progress of studio writing for a project: active jobs, manual session state, durable job record and
        live pipeline events (planning, scenes, quality checks, done/error).

        Pass the returned last_event_id as after_event_id to get only newer events; wait_seconds blocks for new
        events (up to 120 s).
        """
        studio.require()
        result = {"activity": studio.json("GET", p(project) + "/activity"),
                  "manual_session": studio.json("GET", p(project) + "/generate/manual/status")}
        jobs = studio.json("GET", "/api/jobs").get("jobs") or []
        result["job"] = next((job for job in jobs if isinstance(job, dict) and job.get("project") == project), None)
        result["stream"] = studio.events(p(project) + "/generate/stream", after=after_event_id, wait=wait_seconds)
        return result

    @tool(STUDIO)
    def cancel_generation(project: Project) -> dict:
        """Stop the studio's running writing job or manual-session scene for this project."""
        return studio.json("POST", p(project) + "/generate/cancel")

    @tool(STUDIO)
    def manual_session(project: Project,
                       action: Literal["status", "start", "write_scene", "add_scene", "update_scene", "delete_scene",
                                       "regenerate_scene", "cancel_scene", "finish", "abort", "resume"] = "status",
                       chapter_title: str | None = None, pacing: Literal["slow", "moderate", "fast"] = "moderate",
                       model: str | None = None, scene_brief: str | None = None, text: str | None = None,
                       index: Annotated[int, Field(ge=0)] | None = None,
                       chapter: Annotated[int, Field(ge=1)] | None = None) -> dict:
        """The studio's interactive scene-by-scene chapter writer (Manual mode).

        start(chapter_title) -> write_scene(scene_brief) uses the studio model; add_scene(text) appends your
        own prose; update_scene/delete_scene/regenerate_scene(index) edit scenes; cancel_scene stops a running
        scene; finish commits the chapter; abort keeps the checkpoint; resume(chapter) reopens a chapter.
        Scene results arrive as events in generation_status.
        """
        base = p(project) + "/generate/manual"
        if action == "status":
            return studio.json("GET", base + "/status")
        if action == "start":
            _require(chapter_title=chapter_title)
            return studio.json("POST", base + "/start", json={"chapter_title": chapter_title, "pacing": pacing,
                                                              "model": model or ""}, timeout=300)
        if action == "write_scene":
            _require(scene_brief=scene_brief)
            return studio.json("POST", base + "/scene", json={"scene_brief": scene_brief})
        if action == "add_scene":
            _require(text=text)
            return studio.json("POST", base + "/scene/typed", json={"text": text})
        if action in ("update_scene", "delete_scene", "regenerate_scene"):
            _require(index=index)
            if action == "update_scene":
                _require(text=text)
                return studio.json("PUT", base + f"/scene/{index}", json={"text": text})
            if action == "delete_scene":
                return studio.json("DELETE", base + f"/scene/{index}")
            return studio.json("POST", base + f"/scene/{index}/regenerate", json={"scene_brief": scene_brief or ""})
        if action == "resume":
            _require(chapter=chapter)
            return studio.json("POST", p(project) + f"/chapter/{chapter}/resume", timeout=300)
        return studio.json("POST", base + {"cancel_scene": "/cancel_scene", "finish": "/finish", "abort": "/abort"}[action])

    @tool(STUDIO)
    def story_feedback(project: Project, action: Literal["score_scene", "branch_options"],
                       scene_text: str | None = None, scene: dict[str, Any] | None = None, previous_ending: str = "",
                       count: Annotated[int, Field(ge=2, le=5)] = 3, direction_hint: str = "") -> dict:
        """Studio analysis tools. score_scene rates scene_text for coherence, pacing, voice and temporal flow;
        branch_options proposes `count` distinct directions for the next chapter (uses the studio model).
        With your own model, use prepare_writing_task stage='review' or 'branches' instead."""
        if action == "score_scene":
            _require(scene_text=scene_text)
            return studio.json("POST", p(project) + "/score-scene", timeout=LONG,
                               json={"scene_text": scene_text, "scene": scene or {}, "previous_ending": previous_ending})
        return studio.json("POST", p(project) + "/branch-options", json={"count": count, "direction_hint": direction_hint},
                           timeout=LONG)

    @tool(STUDIO)
    def polish_story(project: Project, action: Literal["status", "start", "cancel"] = "status",
                     mode: Literal["polish", "whole"] = "polish", model: str | None = None, wait_seconds: Wait = 0,
                     after_event_id: str | None = None) -> dict:
        """Combine & Polish with Gemini in the studio: polish merges all chapters into one continuity-polished
        story with an analysis; whole regenerates the whole story in one pass. Needs GEMINI_API_KEY.
        Results are saved as polished versions (see polished_versions)."""
        if action == "start":
            return studio.json("POST", p(project) + "/combine", json={"mode": mode, **({"model": model} if model else {})})
        if action == "cancel":
            return studio.json("POST", p(project) + "/combine/cancel")
        studio.require()
        return {"activity": studio.json("GET", p(project) + "/activity"),
                "stream": studio.events(p(project) + "/combine/stream", after=after_event_id, wait=wait_seconds)}

    # ─── Images: scene prompts ───────────────────────────────────────────────

    @tool(WRITE)
    def scene_image_prompts(project: Project, source: str,
                            action: Literal["read", "prepare", "save", "generate"] = "read",
                            result: dict[str, Any] | None = None) -> dict:
        """1-3 illustrated highlight prompts for a chapter or polished story. source: chapter:<n>, story:latest
        or story:<version suffix>.

        prepare + save use YOUR model (prepare returns the exact prompt; save validates your JSON `result`);
        generate asks the running studio's model in the background; read shows the saved prompts.
        """
        if action == "read":
            return local.image_prompts(project, source)
        if action == "prepare":
            return host.prepare_image_prompts(local, project, source)
        if action == "save":
            _require(result=result)
            return host.save_image_prompts(local, project, source, result)
        return studio.json("POST", p(project) + "/image-prompts", json={"source": source})

    # ─── Manga ───────────────────────────────────────────────────────────────

    @tool(WRITE)
    def manga_setup(project: Project, action: Literal["get", "set_style", "set_cast", "delete_cast", "set_reference"] = "get",
                    character: str | None = None, data: dict[str, Any] | None = None, image_path: str | None = None,
                    image_base64: str | None = None, analyze: bool = False,
                    analysis_mode: Literal["auto", "local", "cloud"] | None = None) -> dict:
        """Manga cast sheet and art style.

        get: cast entries (identity fields, tags, notes, LoRA, reference image path) and style.
        set_style(data): color bw|color, reading rtl|ltr, aspect, panels_per_page, art_style, style_tags,
        negative, letter_font, letter_size, comfy{engine noobai|qwen, checkpoint, steps, cfg, ...}.
        set_cast(character, data): identity{age_range, gender, face, hair, eyes, skin, build, height,
        distinctive_marks}, identity_tags, notes, lora{name, strength, trigger}.
        set_reference(character, image_path|image_base64): store the identity reference image. You can look at
        the image yourself and fill identity with set_cast, or set analyze=true to use Story Teller's vision model.
        """
        if action == "get":
            overview = local.manga_overview(project)
            for entry in overview["cast"]:
                entry["reference_path"] = str(local.path(project) / "manga" / entry["reference"]) if entry["reference"] else ""
            return overview
        if action == "set_style":
            _require(data=data)
            return local.manga_style(project, data)
        _require(character=character)
        if action == "set_cast":
            _require(data=data)
            return local.manga_cast(project, character, data)
        if action == "delete_cast":
            return local.manga_delete_cast(project, character)
        image = read_image_input(image_path, image_base64, limit=8 * 1024 * 1024)
        return local.manga_reference(project, character, image, analyze, analysis_mode)

    @tool(WRITE)
    def manga_storyboard(project: Project, chapter: ChapterNo,
                         action: Literal["read", "prepare", "save", "generate", "edit"] = "read",
                         scene: Annotated[int, Field(ge=0)] | None = None, page: PageNo | None = None,
                         panel: Annotated[int, Field(ge=1, le=8)] | None = None,
                         storyboards: list[StoryboardAnswer] | None = None,
                         op: Literal["update", "insert", "delete", "move", "reroll"] | None = None,
                         fields: dict[str, Any] | None = None, direction: Literal["up", "down"] | None = None) -> dict:
        """Manga storyboard (pages and panels) for a chapter.

        read: status and pages (with page=N, that page's rendered prompts and lettering).
        prepare(+scene) / save(storyboards): storyboard with YOUR model using the studio's exact prompts and
        validation. generate(+scene): the running studio's model does it in the background.
        edit(op, page, panel): update/insert with fields {size, shot, angle, setting, lighting, description,
        characters, extras, dialogue}, delete, move(direction up|down) or reroll the panel's seed.
        """
        if action == "read":
            return local.storyboard(project, chapter, page)
        if action == "prepare":
            return host.prepare_storyboard(local, project, chapter, scene)
        if action == "save":
            _require(storyboards=storyboards)
            return host.save_storyboard(local, project, chapter, [item.model_dump() for item in storyboards])
        if action == "generate":
            return studio.json("POST", p(project) + f"/manga/chapter/{chapter}",
                               json={"scene": scene} if scene is not None else {})
        _require(op=op, page=page, panel=panel)
        return local.storyboard_edit(project, chapter, op, page, panel,
                                     dict(fields or {}, **({"direction": direction} if direction else {})))

    @tool(WRITE)
    def manga_export(project: Project, chapter: ChapterNo,
                     format: Literal["natural", "tags", "zip", "workflow"] = "natural",
                     unit: Literal["page", "panel"] = "page", page: PageNo | None = None,
                     panel: Annotated[int, Field(ge=1, le=8)] | None = None) -> dict:
        """Export a storyboarded chapter's image prompts into the project's exports/ folder.

        natural (prose prompts) or tags (booru tags + layout) per page or panel, returned inline too; zip
        bundles prompts, ComfyUI workflows, references and lettered pages; workflow writes one ComfyUI
        API-format workflow JSON for `page` (or one `panel`).
        """
        if format == "workflow":
            _require(page=page)
            return local.manga_workflow(project, chapter, page, panel)
        return local.manga_export(project, chapter, format, unit)

    @tool(STUDIO)
    def manga_render(project: Project, chapter: ChapterNo | None = None,
                     action: Literal["status", "queue", "letter", "comfy_status", "start_comfyui"] = "status",
                     page: PageNo | None = None, panel: Annotated[int, Field(ge=1, le=8)] | None = None,
                     wait: Annotated[int, Field(ge=10, le=600)] = 180) -> dict:
        """Render storyboarded manga with ComfyUI (NoobAI-XL or Qwen Image, per manga_setup style.comfy).

        queue(chapter, page[, panel]) queues a page or single panel; status(chapter) refreshes jobs and lists
        render files (view them with view_image); letter(chapter, page) assembles the page from the best
        renders and draws dialogue balloons. comfy_status / start_comfyui check or launch local ComfyUI.
        """
        if action == "comfy_status":
            return local.comfy_status()
        if action == "start_comfyui":
            return local.start_comfyui(wait)
        _require(chapter=chapter)
        local.path(project)
        if action == "status":
            return local.render_status(project, chapter)
        _require(page=page)
        if action == "queue":
            return local.render_queue(project, chapter, page, panel)
        return local.render_letter(project, chapter, page)

    @tool(STUDIO)
    def manga_batch(project: Project, action: Literal["status", "start", "stop"] = "status") -> dict:
        """Whole-project manga production in the studio: storyboards every chapter, then renders every page
        through ComfyUI. Uses the studio's model; ComfyUI is started automatically when possible."""
        if action == "status":
            return live_or_local(lambda: studio.json("GET", p(project) + "/manga/batch"),
                                 lambda: local.manga_batch_status(project))
        return studio.json("POST", p(project) + "/manga/batch", json={"action": action})

    @tool(WRITE)
    def page_prompts(project: Project,
                     action: Literal["status", "start", "stop", "clear", "export", "characters"] = "status",
                     settings: dict[str, Any] | None = None, format: Literal["text", "json", "zip"] = "text",
                     confirm: str | None = None, offset: Offset = 0, limit: Limit = 10) -> dict:
        """Whole-story photographic page prompts (one prompt per illustrated page, with identity/wardrobe
        continuity).

        start/stop run the studio's background adaptation (settings as in the studio's Pages view); status
        lists progress and a window of pages (offset/limit); export writes text/json/zip to exports/;
        characters lists saved character profiles; clear deletes saved prompts (confirm = project slug).
        """
        if action == "status":
            data = live_or_local(lambda: studio.json("GET", p(project) + "/page-prompts"),
                                 lambda: local.page_prompts(project))
            return window(data, "pages", offset, limit)
        if action == "start":
            return window(studio.json("POST", p(project) + "/page-prompts",
                                      json={"action": "start", **({"settings": settings} if settings else {})}),
                          "pages", offset, limit)
        if action == "stop":
            if studio.reachable():
                return window(studio.json("POST", p(project) + "/page-prompts", json={"action": "stop"}),
                              "pages", offset, limit)
            from pipeline import story_pages
            return window(story_pages.stop(str(local.path(project))), "pages", offset, limit)
        if action == "clear":
            return local.clear_page_prompts(project, confirm)
        if action == "export":
            return local.export_page_prompts(project, format)
        return local.page_characters(project)

    @tool(STUDIO)
    def page_images(project: Project, action: Literal["status", "start", "stop"] = "status",
                    pages: list[Annotated[int, Field(ge=1)]] | None = None, settings: dict[str, Any] | None = None,
                    force: bool = False, offset: Offset = 0, limit: Limit = 20) -> dict:
        """Render page-prompt pages to images through the configured image MCP (Image Harness) in the studio.

        start(pages?, settings?, force?) renders all or selected pages; status lists render records with
        image paths (view with view_image); stop finishes after the current page.
        """
        if action == "status":
            data = live_or_local(lambda: studio.json("GET", p(project) + "/page-prompts/images"),
                                 lambda: local.page_images(project))
        else:
            body = {"action": action}
            if action == "start":
                body.update(force=force, **({"pages": pages} if pages else {}), **({"settings": settings} if settings else {}))
            data = studio.json("POST", p(project) + "/page-prompts/images", json=body)
        for record in data.get("renders") or []:
            if isinstance(record, dict) and record.get("url"):
                try:
                    record["path"] = local.page_image_path(project, record["number"])
                except (ActionError, KeyError, TypeError):
                    pass
        return window(data, "renders", offset, limit)

    @tool(STUDIO)
    def local_manga(project: Project,
                    action: Literal["status", "start", "pause", "continue", "remake", "stop", "edit_page", "export"] = "status",
                    settings: dict[str, Any] | None = None, scope: Literal["page", "scene"] | None = None,
                    page: PageNo | None = None, chapter: ChapterNo | None = None,
                    scene: Annotated[int, Field(ge=1)] | None = None,
                    revision: Annotated[int, Field(ge=1)] | None = None, script: dict[str, Any] | None = None,
                    format: Literal["json", "text"] = "json", offset: Offset = 0, limit: Limit = 10) -> dict:
        """Local manga: Groq storyboards rendered by local Qwen Image/ComfyUI, run by the studio.

        start(settings: groq_model, start_chapter, end_chapter, steps, width, height, visual_style
        realistic|cartoon), pause/stop, continue, remake(scope page+page, or scene+chapter+scene),
        edit_page(page, revision, script{panels[1-8], page_turn_hook}); status shows pages with image paths;
        export writes json/text to exports/.
        """
        if action == "status":
            data = live_or_local(lambda: studio.json("GET", p(project) + "/local-manga"),
                                 lambda: local.local_manga(project))
            for record in data.get("pages") or []:
                if isinstance(record, dict) and isinstance(record.get("number"), int):
                    try:
                        record["path"] = local.local_manga_image(project, record["number"])
                    except ActionError:
                        pass
            return window(data, "pages", offset, limit)
        if action == "export":
            return local.local_manga_export(project, format)
        if action == "edit_page":
            _require(page=page, revision=revision, script=script)
            return studio.json("PATCH", p(project) + f"/local-manga/pages/{page}",
                               json={"revision": revision, "script": script})
        body = {"action": action}
        if action == "start" and settings:
            body["settings"] = settings
        if action == "remake":
            _require(scope=scope)
            body["scope"] = scope
            if scope == "page":
                _require(page=page)
                body["page"] = page
            else:
                _require(chapter=chapter, scene=scene)
                body.update(chapter=chapter, scene=scene)
            if settings:
                body["settings"] = settings
        return window(studio.json("POST", p(project) + "/local-manga", json=body), "pages", offset, limit)

    @tool(WRITE)
    def manga_pages(project: Project,
                    action: Literal["list", "upload", "rename", "generate", "generation_status"] = "list",
                    label: str | None = None, new_label: str | None = None, image_path: str | None = None,
                    image_base64: str | None = None, after: str | None = None, before: str | None = None,
                    prompt: str | None = None, options: dict[str, Any] | None = None) -> dict:
        """Finished manga page library (projects/<p>/manga_pages): list pages in reading order with file paths,
        upload a PNG/JPEG/WebP page (label, position after/before another label), rename a label, or generate
        a new page image with Image Harness through the studio (label, after, prompt, options)."""
        if action == "list":
            return local.manga_pages(project)
        if action == "upload":
            _require(label=label)
            image = read_image_input(image_path, image_base64)
            return local.upload_manga_page(project, label, image, after, before, before is not None)
        if action == "rename":
            _require(label=label, new_label=new_label)
            return local.rename_manga_page(project, label, new_label)
        if action == "generation_status":
            return live_or_local(lambda: studio.json("GET", p(project) + "/manga-pages/generation"),
                                 lambda: local.manga_page_generation(project))
        _require(label=label, after=after)
        body = {"label": label, "after": after, "prompt": prompt or "", **({"before": before} if before else {}),
                **({"options": options} if options else {})}
        return studio.json("POST", p(project) + "/manga-pages/generate", json=body)

    @tool(READ)
    def view_image(path: str, max_size: Annotated[int, Field(ge=128, le=2048)] = 1024) -> list[Image | str]:
        """Show a Story Teller image (render, lettered page, page image, reference, manga page) given a path
        returned by another Story Teller tool. Images are downscaled to max_size pixels."""
        from PIL import Image as PILImage, ImageOps
        resolved = local.safe_file(path)
        with PILImage.open(resolved) as image:
            image = ImageOps.exif_transpose(image)
            original = image.size
            image.thumbnail((max_size, max_size))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88)
        return [Image(data=buffer.getvalue(), format="jpeg"),
                f"{resolved} ({original[0]}x{original[1]}, shown at {image.size[0]}x{image.size[1]})"]

    # ─── Studio server, settings, logs, vision ───────────────────────────────

    @tool(STUDIO)
    def studio_server(action: Literal["status", "start", "stop"] = "status",
                      wait: Annotated[int, Field(ge=5, le=600)] = 180) -> dict:
        """The Story Teller studio web app, needed for features that use Story Teller's own models or
        background workers. status shows URL, active model and jobs; start launches ./start.sh in the
        background (it keeps running after this MCP exits; may start llama-server); stop only stops a studio
        started by this MCP server."""
        if action == "start":
            return studio.start(wait)
        if action == "stop":
            return studio.stop()
        return studio.status()

    @tool(STUDIO)
    def studio_settings(action: Literal["get", "update", "models", "switch_model", "keys", "rotate_key"] = "get",
                        settings: dict[str, Any] | None = None, model: str | None = None,
                        provider: Literal["groq", "gemini", "openrouter"] | None = None) -> dict:
        """Studio model and generation settings (secrets are redacted).

        get/update: .env-backed settings (BACKEND_MODE local|hybrid|groq|gemini|openrouter, model names,
        llama/sampling/scene-length values...). API keys cannot be changed here; edit .env or the studio.
        models lists local GGUF and cloud models; switch_model(model) e.g. 'groq:<id>', 'gemini:<id>',
        'openrouter:<id>', 'hybrid' or a GGUF file; keys shows key-pool health; rotate_key(provider).
        """
        if action == "get":
            return studio.json("GET", "/api/settings")
        if action == "update":
            _require(settings=settings)
            blocked = sorted(SENSITIVE_SETTINGS & set(settings))
            if blocked:
                raise ActionError(f"API keys ({', '.join(blocked)}) are not accepted through MCP. Edit .env or use "
                                  "the studio's Settings page.")
            return studio.json("PUT", "/api/settings", json={"settings": settings})
        if action == "models":
            return studio.json("GET", "/api/models")
        if action == "switch_model":
            _require(model=model)
            return studio.json("POST", "/api/models/switch", json={"model": model}, timeout=300)
        if action == "keys":
            return studio.json("GET", "/api/keys/status")
        _require(provider=provider)
        return studio.json("POST", f"/api/keys/rotate/{provider}")

    @tool(READ)
    def activity_log(action: Literal["recent", "raw_log", "jobs"] = "recent", project: str = "", source: str = "",
                     level: Literal["", "debug", "info", "warning", "error", "critical"] = "", search: str = "",
                     limit: Annotated[int, Field(ge=1, le=300)] = 50, before: Annotated[int, Field(ge=0)] = 0,
                     log: Literal["app", "llm", "error", "comfyui", "llama", "studio"] = "app") -> dict:
        """System activity history (operations, progress, failures) across studio and MCP work, filtered by
        project/source/level/search; raw_log tails a diagnostic log file (redacted); jobs lists durable
        writing jobs."""
        if action == "jobs":
            return local.jobs()
        if action == "raw_log":
            return local.raw_log(log, limit, search)
        return local.activity(project, source, level, search, limit, before)

    @tool(STUDIO)
    def vision(action: Literal["status", "analyze", "chat_start", "chat_message"] = "status",
               image_path: str | None = None, image_base64: str | None = None,
               mode: Literal["auto", "local", "cloud"] | None = None, prompt_extra: str = "",
               session_id: str | None = None, message: str | None = None) -> dict:
        """The studio's vision module: analyze a person image into a detailed physical description (for
        character creation), or chat about an image. Uses the studio's local or cloud vision backend."""
        if action == "status":
            return studio.json("GET", "/api/vision/status")
        if action == "chat_message":
            _require(session_id=session_id, message=message)
            return studio.json("POST", "/api/vision/chat/message", json={"session_id": session_id, "message": message},
                               timeout=LONG)
        import base64
        from mcp_studio.local import image_kind
        data = read_image_input(image_path, image_base64, limit=20 * 1024 * 1024)
        mime = {"png": "image/png", "webp": "image/webp"}.get(image_kind(data), "image/jpeg")
        encoded = f"data:{mime};base64," + base64.b64encode(data).decode()
        if action == "chat_start":
            return studio.json("POST", "/api/vision/chat/start", json={"image_base64": encoded}, timeout=LONG)
        return studio.json("POST", "/api/vision/analyze", timeout=LONG,
                           json={"image_base64": encoded, "prompt_extra": prompt_extra, **({"mode": mode} if mode else {})})
