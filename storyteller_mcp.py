#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=2.3.0,<3", "httpx>=0.28.1,<1"]
# ///
"""Story Teller over MCP: authoring with the connected agent's model plus every studio feature.

The client launches this server directly. Authoring and all model-free features
work on project storage locally; features that need Story Teller's own models or
background workers use the running studio web app (startable via studio_server).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field


DEFAULT_URL = "http://127.0.0.1:5000"
DEFAULT_PROJECTS_DIR = Path(__file__).resolve().parent / "projects"
Project = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")]
Version = Annotated[int, Field(ge=0)]
Chapter = Annotated[int, Field(ge=1)]
Stage = Literal["plan", "write", "review", "revise", "premise", "branches"]

GUIDE = """Story Teller lets the connected agent use its own model for every writing step.
The MCP client starts this server directly. Project storage works without the
Story Teller web app, an LLM backend, or provider API keys.

Workflow:
1. list_projects or create_project; get_project returns state_version.
2. prepare_writing_task for plan/write/review/revise, or get_writing_context.
   Read required older chapters with read_chapter. Keep canonical names, facts,
   timeline, unresolved threads and the user's intended beats consistent.
   If context is truncated, use get_project and read_chapter for complete records.
3. Write using YOUR model. Save the complete scene list with save_draft, supplying
   the current expected_version. Summaries must describe what was actually written.
   Drafts persist across agent/model changes and server restarts.
4. Review continuity and prose. Use get_draft and save_draft with draft_revision
   to revise the pending chapter without overwriting another agent's changes.
5. commit_draft with expected_version, draft_revision and a unique request_id
   (e.g. a UUID). Reuse all three on a network retry; commits are idempotent.
   Committing appends the next chapter and updates chapter summaries/counters.
6. update_memory separately with only facts established in approved prose or
   explicitly supplied by the user. Read the new state_version after each write.
   Never persist guessed character facts from a plan or prompt.
7. export_story returns the committed story as Markdown (or md/txt/epub files).

On conflict, reload state and draft, reconcile the changes, then retry explicitly.
Drafts do not run the legacy model pipeline, evolution engine or FAISS embedding.
Structured continuity, recent prose and text search are supplied directly instead.
Existing chapters remain readable in the Story Teller UI and usable by manga tools.

Every studio feature is also available:
- Story management (local, no model): update_project_state (Bible editor), edit_chapter,
  delete_project_data (destructive; only on explicit user request), continuity_report,
  world_bible, polished_versions, premise_architect action='save'.
- With YOUR model: prepare_writing_task stages premise/branches; manga_storyboard and
  scene_image_prompts actions prepare -> save (Story Teller's exact prompts + validation).
- Manga (local): manga_setup (cast sheet, reference images, style), manga_storyboard
  read/edit, manga_export, manga_render (ComfyUI renders + lettering), manga_pages,
  view_image to look at any returned image path.
- Studio engine (needs the studio web app; check/start it with studio_server):
  generate_chapters + generation_status/cancel_generation, manual_session,
  premise_architect generate/refine/expand, story_feedback, polish_story,
  manga_storyboard/scene_image_prompts action='generate', manga_batch, page_prompts,
  page_images, local_manga, manga_pages generate, studio_settings, vision.
  Background jobs return immediately; poll their status tools.
- activity_log shows history, progress and failures across studio and MCP work.
"""

STAGES = {
    "plan": "Act as story architect and scene planner. Plan the next chapter around the user's beats. "
            "Return a chapter title, plot direction, ordered scene briefs, locations, known cast, "
            "continuity constraints and intended ending. Keep proposed events separate from established facts.",
    "write": "Act as scene writer. Turn the approved beats into immersive fiction with concrete action, "
             "sensory detail, attributed dialogue and distinct voices. Start at the previous ending, "
             "preserve exact identities and chronology, and avoid recap or invented plot detours. "
             "Return scene records containing text, summary, location and characters, plus a chapter summary.",
    "review": "Act as consistency reviewer and editor. Check the pending draft against canon and recent "
              "chapters for contradictions, identity mistakes, timeline errors, repeated events and "
              "unearned developments. Assess voice, pacing and clarity. Return concrete issues with "
              "quoted evidence and proposed repairs; do not commit or change canon during review.",
    "revise": "Act as revision editor. Repair the specified draft issues while preserving the user's "
              "events, character voices and established facts. Return the complete revised scene list "
              "and accurate summaries, ready for save_draft with the existing draft_revision.",
    "premise": "Act as premise architect. Turn the user's idea or draft into a story premise: title, genre, "
               "setting, themes, cast (description, pronouns, personality) and an ordered list of story beats, "
               "roughly one to three per planned chapter. Keep every event the user specified, verbatim in order; "
               "label invented material as suggestions until approved. Save approved beats with "
               "premise_architect action='save' and approved cast/world facts with update_memory.",
    "branches": "Act as story consultant. Propose two to five clearly distinct directions for the next chapter, "
                "each with a title, a short premise, the threads it opens or resolves and its risk to "
                "established canon. Ground every option in the unresolved threads and the user's premise beats; "
                "do not change canon until the user chooses.",
}


class StoryTellerError(ToolError, ResourceError):
    """An actionable API or input failure, safe to return to the MCP client."""


class DraftScene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=250000)
    summary: str = Field(default="", max_length=10000)
    location: str = Field(default="", max_length=1000)
    characters: list[str] = Field(default_factory=list, max_length=100)


class AuthoringAPI:
    def __init__(self, url: str, client: httpx.Client | None = None):
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError("API URL must be an http(s) URL without credentials, query or fragment")
        self.url = url.rstrip("/")
        self.client = client

    @staticmethod
    def project_path(project: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", project):
            raise StoryTellerError("Use the project slug returned by list_projects, e.g. my_story")
        return f"/api/authoring/projects/{project}"

    def request(self, method: str, path: str, **kwargs) -> dict:
        try:
            if self.client is not None:
                response = self.client.request(method, self.url + path, **kwargs)
            else:
                with httpx.Client(timeout=30, trust_env=False, follow_redirects=False) as client:
                    response = client.request(method, self.url + path, **kwargs)
        except httpx.RequestError as exc:
            raise StoryTellerError(
                "Story Teller API is unreachable. Start the updated Story Teller app and check "
                "STORYTELLER_URL or --url. If a commit timed out, retry with the same request_id."
            ) from exc
        try:
            data = response.json()
        except ValueError as exc:
            raise StoryTellerError(
                "The API returned a non-JSON response. Check the URL and restart the updated app."
            ) from exc
        if not response.is_success:
            message = data.get("error", "Request failed") if isinstance(data, dict) else "Request failed"
            hint = " Reload project and draft before reconciling and retrying." if response.status_code == 409 else ""
            raise StoryTellerError(f"Story Teller API ({response.status_code}): {message}.{hint}")
        if not isinstance(data, dict):
            raise StoryTellerError("The API returned an unexpected response; update the Story Teller app.")
        return data

    def status(self) -> dict:
        data = self.request("GET", "/api/authoring")
        if data.get("service") != "story-teller-authoring" or data.get("api_version") != 1:
            raise StoryTellerError("This URL does not serve the supported Story Teller authoring API. Update the app or check --url.")
        return data

    def invoke(self, operation: str, project: str | None = None, **kwargs) -> dict:
        if operation == "list_projects":
            return self.request("GET", "/api/authoring/projects")
        if operation == "create_project":
            return self.request("POST", "/api/authoring/projects", json=kwargs)
        path = self.project_path(project)
        routes = {
            "get_project": ("GET", ""), "list_chapters": ("GET", "/chapters"),
            "get_draft": ("GET", "/draft"), "save_draft": ("PUT", "/draft"),
            "commit_draft": ("POST", "/commit"), "update_memory": ("PATCH", "/memory"),
            "get_context": ("GET", "/context"), "export_story": ("GET", "/export"),
        }
        if operation == "read_chapter":
            return self.request("GET", path + f"/chapters/{kwargs['chapter']}")
        method, suffix = routes[operation]
        return self.request(method, path + suffix, **({"params": kwargs} if method == "GET" else {"json": kwargs}))


class LocalAuthoring:
    """Direct storage access; the MCP process is the complete server."""

    def __init__(self, projects_dir):
        from pipeline.agent_authoring import AuthoringService
        self.service = AuthoringService(Path(projects_dir).expanduser().absolute())

    def status(self) -> dict:
        return {"service": "story-teller-authoring", "api_version": 1, "model_mode": "host_agent",
                "backend": "standalone", "projects_dir": str(self.service.root),
                "capabilities": ["projects", "context", "drafts", "chapters", "memory", "export"]}

    def invoke(self, operation: str, project: str | None = None, **kwargs) -> dict:
        from pipeline.agent_authoring import project_slug
        from pipeline.project_lock import ProjectBusy, project_guard
        try:
            function = getattr(self.service, operation)
            if operation == "list_projects":
                return function()
            if operation == "create_project":
                with project_guard(self.service.root, project_slug(kwargs.get("title"))):
                    return function(**kwargs)
            # Validate before forming the lock's path, including resource arguments.
            AuthoringAPI.project_path(project)
            with project_guard(self.service.root, project):
                return function(project, **kwargs)
        except (ValueError, OSError, ProjectBusy) as exc:
            raise StoryTellerError(str(exc)) from exc


def build_server(api_url: str | None = None, http_client: httpx.Client | None = None,
                 *, projects_dir: str | Path | None = None, studio_url: str | None = None,
                 studio_client: httpx.Client | None = None) -> MCPServer:
    from mcp_studio import tools as studio_tools
    from mcp_studio.local import LocalStudio
    from mcp_studio.studio import StudioClient

    api = (AuthoringAPI(api_url or DEFAULT_URL, http_client) if api_url is not None or http_client is not None
           else LocalAuthoring(projects_dir or DEFAULT_PROJECTS_DIR))
    local = LocalStudio(projects_dir or DEFAULT_PROJECTS_DIR)
    studio = StudioClient(studio_url or (api.url if isinstance(api, AuthoringAPI) else None), studio_client)
    guide_text = GUIDE
    if isinstance(api, AuthoringAPI):
        guide_text += "\nThis instance uses the optional HTTP bridge; the app at the configured URL must be running.\n"
    server = MCPServer(
        "Story Teller", version="2.0.0", instructions=guide_text,
        description="Write long-form fiction with the connected agent's model and drive every Story Teller "
                    "studio feature: story bible, chapters, premise, generation, polish, manga and page images.",
    )
    read = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
    write = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
    commit = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    @server.tool(annotations=read)
    def storyteller_status() -> dict:
        """Show storage, authoring capabilities and the studio URL used for model-backed features.

        Does not contact the studio; use studio_server action='status' for that.
        """
        return dict(api.status(), studio_url=studio.url, studio_features=[
            "story_bible", "chapter_editing", "continuity", "world_bible", "premise", "generation",
            "manual_scenes", "polish", "scene_image_prompts", "manga", "comfyui_render", "page_prompts",
            "page_images", "local_manga", "manga_pages", "settings", "activity", "vision"])

    @server.tool(annotations=read)
    def list_projects() -> dict:
        """List existing Story Teller projects and their canonical slugs."""
        return api.invoke("list_projects")

    @server.tool(annotations=write)
    def create_project(title: str, genre: str, premise: str, characters: dict[str, Any] | None = None,
                       themes: list[str] | None = None, setting: str = "") -> dict:
        """Create a project from user-supplied facts. Returns its slug and state_version."""
        return api.invoke("create_project", title=title, genre=genre, premise=premise,
                          characters=characters or {}, themes=themes or [], setting=setting)

    @server.tool(annotations=read)
    def get_project(project: Project) -> dict:
        """Read full canonical state and the current state_version for optimistic writes."""
        return api.invoke("get_project", project)

    @server.tool(annotations=read)
    def list_chapters(project: Project) -> dict:
        """List committed chapters. Pending drafts are available through get_draft."""
        return api.invoke("list_chapters", project)

    @server.tool(annotations=read)
    def read_chapter(project: Project, chapter: Chapter) -> dict:
        """Read the complete text of a committed chapter by its one-based number."""
        return api.invoke("read_chapter", project, chapter=chapter)

    @server.tool(annotations=read)
    def get_writing_context(project: Project, query: str = "",
                            recent_chapters: Annotated[int, Field(ge=0, le=10)] = 2,
                            max_chars: Annotated[int, Field(ge=1000, le=100000)] = 24000) -> dict:
        """Get structured continuity, recent prose and optional text-search matches without an LLM call."""
        return api.invoke("get_context", project, query=query, recent_chapters=recent_chapters, max_chars=max_chars)

    @server.tool(annotations=read)
    def get_draft(project: Project) -> dict:
        """Recover the persistent pending chapter, its draft_revision and base state version."""
        return api.invoke("get_draft", project)

    @server.tool(annotations=write)
    def save_draft(project: Project, title: str, scenes: list[DraftScene], summary: str,
                   expected_version: Version, draft_revision: str | None = None) -> dict:
        """Save a complete next-chapter draft. Pass its current draft_revision when replacing it.

        Provide summaries of written events only. expected_version comes from get_project/context.
        """
        return api.invoke("save_draft", project, title=title, scenes=[scene.model_dump() for scene in scenes],
                          summary=summary, expected_version=expected_version, draft_revision=draft_revision)

    @server.tool(annotations=commit)
    def commit_draft(project: Project, expected_version: Version, draft_revision: str, request_id: str) -> dict:
        """Append the approved draft as the next chapter. Reuse request_id and arguments on retries.

        Returns the new state_version. Does not invoke a model or infer continuity facts.
        """
        return api.invoke("commit_draft", project, expected_version=expected_version,
                          draft_revision=draft_revision, request_id=request_id)

    @server.tool(annotations=write)
    def update_memory(project: Project, updates: dict[str, Any], expected_version: Version) -> dict:
        """Merge explicit canonical facts into characters/world/plot/allowed metadata.

        Never submit guesses from plans or prompts. Counters and chapter summaries are managed by commit.
        """
        return api.invoke("update_memory", project, updates=updates, expected_version=expected_version)

    @server.tool(annotations=write)
    def export_story(project: Project, format: Literal["inline", "md", "txt", "epub", "all"] = "inline") -> dict:
        """Return the committed story as one Markdown document (inline), or write md/txt/epub/all files
        into the project folder and return their paths."""
        if format == "inline":
            return api.invoke("export_story", project)
        try:
            return local.export_files(project, format)
        except (ValueError, OSError) as exc:
            raise StoryTellerError(str(exc)) from exc

    def writing_task(project: str, stage: Stage, instructions: str = "", query: str = "") -> dict:
        context = get_writing_context(project, query=query)
        draft = get_draft(project).get("draft")
        return {"stage": stage, "role": STAGES[stage], "user_instructions": instructions,
                "writing_context": context, "draft": draft,
                "workflow": "Use your own model. Save and review the draft; commit when the requested chapter is ready. "
                            "Only explicit, established facts belong in update_memory."}

    @server.tool(annotations=read)
    def prepare_writing_task(project: Project, stage: Stage = "write", instructions: str = "", query: str = "") -> dict:
        """Prepare architect, writer, continuity-reviewer or editor instructions for YOUR model."""
        return writing_task(project, stage, instructions, query)

    @server.resource("storyteller://guide", mime_type="text/plain")
    def guide() -> str:
        """Model-independent authoring workflow and conflict recovery."""
        return guide_text

    @server.resource("storyteller://projects", mime_type="application/json")
    def projects_resource() -> str:
        """Current project inventory."""
        return json.dumps(list_projects(), ensure_ascii=False)

    @server.resource("storyteller://projects/{project}/state", mime_type="application/json")
    def state_resource(project: str) -> str:
        """Canonical state for a project."""
        return json.dumps(get_project(project), ensure_ascii=False)

    @server.resource("storyteller://projects/{project}/chapters/{chapter}", mime_type="text/markdown")
    def chapter_resource(project: str, chapter: int) -> str:
        """Committed chapter Markdown."""
        if chapter < 1:
            raise StoryTellerError("chapter must be a positive integer")
        return read_chapter(project, chapter)["text"]

    @server.prompt()
    def write_story(project: str, instructions: str = "") -> str:
        """Continue a project using the connected agent's writing model."""
        return guide_text + "\n\n" + json.dumps(writing_task(project, "write", instructions), ensure_ascii=False)

    @server.prompt()
    def review_story(project: str, instructions: str = "") -> str:
        """Review a pending draft against established Story Teller continuity."""
        return json.dumps(writing_task(project, "review", instructions), ensure_ascii=False)

    @server.prompt()
    def storyboard_manga(project: str, chapter: int) -> str:
        """Storyboard a committed chapter as manga with the connected agent's model."""
        from mcp_studio import host
        return ("Storyboard this chapter with your own model. For each request, follow `system` with the "
                "request prompt as input, then save all scenes with manga_storyboard action='save'.\n\n"
                + json.dumps(host.prepare_storyboard(local, project, int(chapter)), ensure_ascii=False))

    studio_tools.register(server, local, studio)
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--url", help="Optional HTTP bridge to a running Story Teller app for authoring tools "
                                       "(default: STORYTELLER_URL when --projects-dir is not given)")
    backend.add_argument("--projects-dir", help="Local project storage (default: STORYTELLER_PROJECTS_DIR or this "
                                                "repository's projects directory)")
    parser.add_argument("--studio-url", default=None,
                        help="Studio web app used for model-backed features (default: STORYTELLER_STUDIO_URL, "
                             "--url, or FLASK_HOST/FLASK_PORT from .env)")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost", "::1"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="Local Streamable HTTP MCP port")
    parser.add_argument("--print-config", action="store_true", help="Print an absolute-path MCP client JSON config")
    parser.add_argument("--check", action="store_true", help="Show server status, then exit")
    args = parser.parse_args(argv)
    if args.url is None and args.projects_dir is None:
        args.url = os.getenv("STORYTELLER_URL") or None
    if args.projects_dir is None:
        args.projects_dir = os.getenv("STORYTELLER_PROJECTS_DIR", str(DEFAULT_PROJECTS_DIR))
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    try:
        if args.print_config:
            script = str(Path(__file__).resolve())
            launcher = Path(os.getenv("STORYTELLER_MCP_LAUNCHER", Path(script).with_name("start_mcp.sh"))).absolute()
            command = str(launcher) if launcher.is_file() and os.access(launcher, os.X_OK) else sys.executable
            server_args = [] if command == str(launcher) else ["-u", script]
            server_args += (["--url", AuthoringAPI(args.url).url] if args.url else
                            ["--projects-dir", str(Path(args.projects_dir).expanduser().absolute())])
            if args.studio_url:
                from mcp_studio.studio import resolve_url
                server_args += ["--studio-url", resolve_url(args.studio_url)]
            print(json.dumps({"mcpServers": {"storyteller": {
                "command": command, "args": server_args,
            }}}, indent=2))
        elif args.check:
            from mcp_studio.studio import StudioClient
            api = AuthoringAPI(args.url) if args.url else LocalAuthoring(args.projects_dir)
            studio = StudioClient(args.studio_url or args.url)
            print(json.dumps(dict(api.status(), studio_url=studio.url, studio_running=studio.reachable()), indent=2))
        else:
            server = build_server(args.url, projects_dir=args.projects_dir, studio_url=args.studio_url)
            if args.transport == "stdio":
                server.run()
            else:
                server.run(transport="streamable-http", host=args.host, port=args.port,
                           stateless_http=True, json_response=True)
    except (ValueError, StoryTellerError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
