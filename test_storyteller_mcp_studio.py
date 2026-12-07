"""Studio features over MCP: local model-free tools, host-agent manga/prompts and studio routing."""
import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mcp.server.mcpserver", reason="Install requirements-mcp.txt for MCP tests")
from mcp import Client
from PIL import Image as PILImage

from storyteller_mcp import build_server

STUDIO = "http://studio.test"
PROSE_ONE = "Mira climbed the lighthouse stairs.\n\nThe lamp was cold."
PROSE_TWO = "Down at the harbor, Tomas waited with the brass compass."


def run(coro):
    return asyncio.run(coro)


async def call(client, name, arguments=None, *, error=False):
    result = await client.call_tool(name, arguments or {})
    text = " ".join(part.text for part in result.content if part.type == "text")
    assert result.is_error == error, text
    if error:
        assert "Traceback" not in text
        return text
    return result.structured_content or json.loads(text)


def offline(request):
    raise httpx.ConnectError("refused", request=request)


@pytest.fixture
def story(tmp_path):
    """A project with one committed two-scene chapter, written through the authoring tools."""
    projects = tmp_path / "projects"
    with httpx.Client(transport=httpx.MockTransport(offline)) as studio_http:
        server = build_server(projects_dir=projects, studio_url=STUDIO, studio_client=studio_http)

        async def setup():
            async with Client(server, mode="legacy") as client:
                created = await call(client, "create_project", {
                    "title": "Harbor Lights", "genre": "mystery", "premise": "A keeper follows a light.",
                    "characters": {"Mira": {"description": "A keeper.", "pronouns": "she/her"},
                                   "Tomas": {"description": "A sailor.", "pronouns": "he/him"}},
                })
                project, version = created["project"], created["state_version"]
                saved = await call(client, "save_draft", {
                    "project": project, "title": "The Cold Lamp", "summary": "Mira and Tomas.",
                    "expected_version": version, "scenes": [
                        {"text": PROSE_ONE, "summary": "Mira climbs.", "location": "Lighthouse", "characters": ["Mira"]},
                        {"text": PROSE_TWO, "summary": "Tomas waits.", "location": "Harbor", "characters": ["Tomas"]}],
                })
                await call(client, "commit_draft", {"project": project, "expected_version": version,
                                                    "draft_revision": saved["draft"]["revision"], "request_id": "c1"})
                return project
        project = run(setup())
        yield server, project, projects


def png(path, size=(64, 96), color=(200, 30, 30)):
    PILImage.new("RGB", size, color).save(path, format="PNG")
    return str(path)


def storyboard(name, text):
    return {"wardrobe": {name: "oilskin coat"}, "pages": [{"page_turn_hook": "", "panels": [
        {"size": "large", "shot": "wide", "angle": "eye_level", "setting": "stairs", "lighting": "dusk",
         "description": text, "characters": [{"name": name, "expression": "tense", "pose": "climbing",
                                              "action": "climbs"}],
         "extras": "", "dialogue": [{"speaker": name, "type": "speech", "text": "Hello?"}]}]}]}


def test_every_studio_feature_is_a_registered_tool_with_honest_annotations(story):
    server, _, _ = story
    tools = {tool.name: tool for tool in run(server.list_tools())}
    assert len(tools) == 41
    assert {
        "update_project_state", "edit_chapter", "delete_project_data", "continuity_report", "world_bible",
        "polished_versions", "premise_architect", "generate_chapters", "generation_status", "cancel_generation",
        "manual_session", "story_feedback", "polish_story", "scene_image_prompts", "manga_setup",
        "manga_storyboard", "manga_export", "manga_render", "manga_batch", "page_prompts", "page_images",
        "local_manga", "manga_pages", "view_image", "studio_server", "studio_settings", "activity_log", "vision",
    } <= tools.keys()
    for name in ("delete_project_data", "edit_chapter", "polished_versions"):
        assert tools[name].annotations.destructive_hint is True
    for name in ("continuity_report", "view_image", "activity_log", "generation_status"):
        assert tools[name].annotations.read_only_hint is True
    assert "confirm" in tools["delete_project_data"].input_schema["required"]


def test_story_bible_edits_protect_counters_and_versions(story):
    server, project, projects = story

    async def flow():
        async with Client(server, mode="legacy") as client:
            state = await call(client, "get_project", {"project": project})
            version = state["state_version"]
            await call(client, "update_project_state", {"project": project, "expected_version": version - 1,
                                                        "updates": {"metadata": {"setting": "Coast"}}}, error=True)
            await call(client, "update_project_state", {"project": project,
                                                        "updates": {"metadata": {"current_chapter": 0}}}, error=True)
            updated = await call(client, "update_project_state", {
                "project": project, "expected_version": version, "replace_characters": True,
                "updates": {"metadata": {"setting": "A storm coast"}, "characters": {"Mira": {"description": "Keeper."}}}})
            assert updated["state"]["metadata"]["setting"] == "A storm coast"
            assert set(updated["state"]["characters"]) == {"Mira"}
            assert updated["state"]["metadata"]["current_chapter"] == 1
            saved = await call(client, "premise_architect", {"action": "save", "project": project,
                                                            "steps": ["Mira sees a light.", "Tomas lies."]})
            assert saved["state"]["metadata"]["premise"] == "1. Mira sees a light.\n\n2. Tomas lies."
            exported = await call(client, "export_story", {"project": project, "format": "md"})
            assert Path(exported["files"]["markdown"]).is_file()
            built = await call(client, "world_bible", {"project": project, "action": "build"})
            assert Path(built["json_path"]).is_file()
            assert "world_bible" in await call(client, "world_bible", {"project": project})
            await call(client, "delete_project_data", {"project": project, "scope": "project", "confirm": "no"},
                       error=True)
            assert (projects / project).is_dir()

    run(flow())


def test_host_agent_storyboards_manga_with_studio_prompts_and_validation(story):
    server, project, projects = story

    async def flow():
        async with Client(server, mode="legacy") as client:
            prepared = await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "prepare"})
            assert prepared["scene_count"] == 2 and len(prepared["requests"]) == 2
            assert "manga storyboard artist" in prepared["system"]
            assert "SCENE PROSE DATA" in prepared["requests"][1]["prompt"] and "Tomas" in prepared["requests"][1]["prompt"]
            cache = projects / project / "manga" / "chapters"
            message = await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "save",
                                                              "storyboards": [{"scene": 0, "storyboard": {"pages": []}}]},
                                 error=True)
            assert "Nothing was saved" in message and not cache.exists()
            await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "save", "storyboards": [
                {"scene": 0, "storyboard": storyboard("Mira", "Mira climbs.")}]}, error=True)
            saved = await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "save",
                                                            "storyboards": [
                {"scene": 0, "storyboard": storyboard("Mira", "Mira climbs.")},
                {"scene": 1, "storyboard": storyboard("Tomas", "Tomas waits.")}]})
            assert saved["status"] == "ready" and saved["pages"] == 2
            board = await call(client, "manga_storyboard", {"project": project, "chapter": 1})
            assert board["status"] == "ready" and board["page_count"] == 2
            assert board["pages"][1]["panels"][0]["characters"][0]["name"] == "Tomas"
            await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "save", "storyboards": [
                {"scene": 1, "storyboard": storyboard("Tomas", "Tomas turns away.")}]})
            await call(client, "manga_storyboard", {"project": project, "chapter": 1, "action": "edit", "op": "update",
                                                    "page": 1, "panel": 1, "fields": {"description": "Mira pauses."}})
            page = await call(client, "manga_storyboard", {"project": project, "chapter": 1, "page": 2})
            assert "Tomas turns away" in json.dumps(page["page"])
            exported = await call(client, "manga_export", {"project": project, "chapter": 1})
            assert "Mira pauses" in exported["content"] and Path(exported["path"]).parent.name == "exports"
            archive = await call(client, "manga_export", {"project": project, "chapter": 1, "format": "zip"})
            assert Path(archive["path"]).stat().st_size > 0
            workflow = await call(client, "manga_export", {"project": project, "chapter": 1, "format": "workflow",
                                                           "page": 1})
            assert json.loads(Path(workflow["path"]).read_text())

    run(flow())


def test_cast_sheet_reference_without_vision_and_image_viewing(story, tmp_path):
    server, project, projects = story

    async def flow():
        async with Client(server, mode="legacy") as client:
            await call(client, "manga_setup", {"project": project, "action": "set_style",
                                               "data": {"color": "color", "panels_per_page": 3}})
            entry = await call(client, "manga_setup", {"project": project, "action": "set_reference",
                                                       "character": "Mira", "image_path": png(tmp_path / "mira.png")})
            assert entry["warning"] == "" and Path(entry["path"]).is_file()
            await call(client, "manga_setup", {"project": project, "action": "set_cast", "character": "Mira",
                                               "data": {"identity": {"hair": "short grey hair"}}})
            overview = await call(client, "manga_setup", {"project": project})
            mira = next(item for item in overview["cast"] if item["name"] == "Mira")
            assert mira["identity"]["hair"] == "short grey hair" and overview["style"]["panels_per_page"] == 3
            result = await client.call_tool("view_image", {"path": mira["reference_path"], "max_size": 128})
            assert not result.is_error and result.content[0].type == "image"
            picture = PILImage.open(io.BytesIO(__import__("base64").b64decode(result.content[0].data)))
            assert max(picture.size) <= 128
            await call(client, "view_image", {"path": str(tmp_path / "mira.png")}, error=True)
            uploaded = await call(client, "manga_pages", {"project": project, "action": "upload", "label": "1",
                                                          "image_path": png(tmp_path / "page.png")})
            assert uploaded["count"] == 1
            listed = await call(client, "manga_pages", {"project": project})
            assert Path(listed["pages"][0]["path"]).is_file()

    run(flow())


def test_host_agent_scene_prompts_and_polished_versions(story):
    server, project, projects = story
    directory = projects / project
    (directory / "combined_polished.md").write_text("# Polished\n\nMira climbed.", encoding="utf-8")
    (directory / "story_analysis.md").write_text("Analysis", encoding="utf-8")

    async def flow():
        async with Client(server, mode="legacy") as client:
            prepared = await call(client, "scene_image_prompts", {"project": project, "source": "story:latest",
                                                                  "action": "prepare"})
            assert "visual highlights" in prepared["system"] and "Mira climbed" in prepared["prompt"]
            await call(client, "scene_image_prompts", {"project": project, "source": "chapter:1", "action": "save",
                                                       "result": {"highlights": []}}, error=True)
            saved = await call(client, "scene_image_prompts", {"project": project, "source": "chapter:1", "action": "save",
                                                               "result": {"highlights": [{"title": "Cold lamp",
                                                                          "context": "Top of the tower",
                                                                          "characters": ["Mira"],
                                                                          "prompt": "Mira at the cold lamp"}]}})
            assert saved["status"] == "ready" and saved["highlights"][0]["references"] == ["Reference 1: Mira"]
            assert (await call(client, "scene_image_prompts", {"project": project, "source": "chapter:1"}))["status"] == "ready"
            versions = await call(client, "polished_versions", {"project": project})
            assert [v["suffix"] for v in versions["versions"]] == ["latest"]
            assert (await call(client, "polished_versions", {"project": project, "action": "read"}))["analysis"] == "Analysis"
            await call(client, "polished_versions", {"project": project, "action": "rename", "suffix": "../latest",
                                                     "new_name": "x"}, error=True)
            renamed = await call(client, "polished_versions", {"project": project, "action": "rename",
                                                               "suffix": "latest", "new_name": "First draft"})
            assert renamed["new_suffix"] == "First_draft"
            await call(client, "polished_versions", {"project": project, "action": "delete_all"}, error=True)
            await call(client, "polished_versions", {"project": project, "action": "delete_all", "confirm": project})
            assert not list(directory.glob("combined_polished*.md"))

    run(flow())


def test_chapter_editing_and_deletion_resync_state(story, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    server, project, projects = story

    async def flow():
        async with Client(server, mode="legacy") as client:
            edited = await call(client, "edit_chapter", {"project": project, "chapter": 1,
                                                         "content": "# Chapter 1: The Cold Lamp\n\nMira lit the lamp."})
            assert edited["status"] == "ok"
            chapter = await call(client, "read_chapter", {"project": project, "chapter": 1})
            assert "Mira lit the lamp." in chapter["text"]
            report = await call(client, "continuity_report", {"project": project})
            assert report["status"] == "ok"
            deleted = await call(client, "delete_project_data", {"project": project, "scope": "chapters_from",
                                                                 "from_chapter": 1, "confirm": project})
            assert deleted["deleted_chapters"] == [1]
            assert (await call(client, "list_chapters", {"project": project}))["chapters"] == []

    run(flow())


# ─── Studio routing ──────────────────────────────────────────────────────────

class FakeStudio:
    def __init__(self, stream=""):
        self.requests = []
        self.stream = stream

    def __call__(self, request):
        self.requests.append(request)
        path = request.url.path
        if path == "/api/authoring":
            return httpx.Response(200, json={"service": "story-teller-authoring", "api_version": 1})
        if path.endswith("/generate/stream"):
            return httpx.Response(200, text=self.stream, headers={"Content-Type": "text/event-stream"})
        if path == "/api/jobs":
            return httpx.Response(200, json={"jobs": [{"project": "harbor_lights", "status": "running"}]})
        if path.endswith("/generate/manual/scene"):
            return httpx.Response(404, json={"error": "No active manual session. Call /manual/start first."})
        return httpx.Response(200, json={"status": "ok", "path": path})

    def last(self):
        request = self.requests[-1]
        return request.method, request.url.path, json.loads(request.content) if request.content else None


def studio_server(tmp_path, fake):
    client = httpx.Client(transport=httpx.MockTransport(fake))
    return build_server(projects_dir=tmp_path / "projects", studio_url=STUDIO, studio_client=client), client


def test_model_backed_features_forward_exact_studio_requests(tmp_path):
    fake = FakeStudio()
    server, http = studio_server(tmp_path, fake)

    async def flow():
        async with Client(server, mode="legacy") as client:
            await call(client, "generate_chapters", {"project": "harbor_lights", "chapter_count": -1, "pacing": "fast"})
            assert fake.last() == ("POST", "/api/project/harbor_lights/generate",
                                   {"chapter_count": -1, "pacing": "fast", "model": ""})
            await call(client, "generate_chapters", {"project": "harbor_lights", "chapter_title": "Storm",
                                                     "scene_briefs": ["Mira wakes.", "The lamp fails."]})
            assert fake.last()[1:] == ("/api/project/harbor_lights/generate/manual", {
                "chapter_title": "Storm", "scenes": ["Mira wakes.", "The lamp fails."], "scene_count": 2,
                "pacing": "moderate", "model": ""})
            await call(client, "premise_architect", {"action": "generate", "idea": "A lighthouse mystery",
                                                     "target_chapters": 4})
            assert fake.last() == ("POST", "/api/premise/generate", {"idea": "A lighthouse mystery", "mode": "auto",
                                                                     "target_chapters": 4})
            await call(client, "premise_architect", {"action": "refine", "project": "harbor_lights"}, error=True)
            await call(client, "premise_architect", {"action": "expand", "project": "harbor_lights",
                                                     "steps": ["One"], "target_beats": 6})
            assert fake.last()[1:] == ("/api/project/harbor_lights/premise/expand", {"steps": ["One"], "target_beats": 6})
            for action, method, suffix, body in (
                    ("start", "POST", "/generate/manual/start", {"chapter_title": "Storm", "pacing": "moderate", "model": ""}),
                    ("add_scene", "POST", "/generate/manual/scene/typed", {"text": "Typed prose."}),
                    ("update_scene", "PUT", "/generate/manual/scene/0", {"text": "Typed prose."}),
                    ("delete_scene", "DELETE", "/generate/manual/scene/0", None),
                    ("finish", "POST", "/generate/manual/finish", None)):
                await call(client, "manual_session", {"project": "harbor_lights", "action": action,
                                                      "chapter_title": "Storm", "text": "Typed prose.", "index": 0})
                assert fake.last() == (method, "/api/project/harbor_lights" + suffix, body)
            message = await call(client, "manual_session", {"project": "harbor_lights", "action": "write_scene",
                                                            "scene_brief": "x"}, error=True)
            assert "Studio API (404): No active manual session" in message and ".." not in message
            await call(client, "story_feedback", {"project": "harbor_lights", "action": "branch_options", "count": 4})
            assert fake.last()[1:] == ("/api/project/harbor_lights/branch-options", {"count": 4, "direction_hint": ""})
            await call(client, "studio_settings", {"action": "update", "settings": {"GEMINI_API_KEY": "secret"}},
                       error=True)
            assert all(b"secret" not in request.content for request in fake.requests)
            await call(client, "studio_settings", {"action": "switch_model", "model": "groq:llama"})
            assert fake.last() == ("POST", "/api/models/switch", {"model": "groq:llama"})
            await call(client, "manga_storyboard", {"project": "harbor_lights", "chapter": 2, "action": "generate",
                                                    "scene": 1})
            assert fake.last() == ("POST", "/api/project/harbor_lights/manga/chapter/2", {"scene": 1})
            await call(client, "local_manga", {"project": "harbor_lights", "action": "remake", "scope": "scene",
                                               "chapter": 1, "scene": 2})
            assert fake.last()[2] == {"action": "remake", "scope": "scene", "chapter": 1, "scene": 2}

    try:
        run(flow())
    finally:
        http.close()


def test_generation_status_reads_studio_events_and_resumes_after_cursor(tmp_path):
    stream = (
        'data: {"type": "heartbeat"}\n\n'
        'id: s1:1\ndata: {"type": "status", "content": "Planning chapter 2"}\n\n'
        'id: s1:2\ndata: {"type": "done", "content": "", "payload": {"text": "' + "x" * 5000 + '"}}\n\n'
        'id: s1:3\ndata: {"type": "status", "content": "never read after done"}\n\n'
    )
    fake = FakeStudio(stream)
    server, http = studio_server(tmp_path, fake)

    async def flow():
        async with Client(server, mode="legacy") as client:
            status = await call(client, "generation_status", {"project": "harbor_lights", "after_event_id": "s1:0",
                                                               "wait_seconds": 2})
            events = status["stream"]
            assert [event["type"] for event in events["events"]] == ["status", "done"]
            assert events["finished"] is True and events["last_event_id"] == "s1:2"
            assert len(events["events"][1]["payload"]["text"]) < 700
            assert status["job"]["status"] == "running"
            stream_request = next(r for r in fake.requests if r.url.path.endswith("/generate/stream"))
            assert stream_request.headers["Last-Event-ID"] == "s1:0"

    try:
        run(flow())
    finally:
        http.close()


def test_offline_studio_is_actionable_and_job_status_falls_back_to_saved_state(story):
    server, project, _ = story

    async def flow():
        async with Client(server, mode="legacy") as client:
            message = await call(client, "generate_chapters", {"project": project}, error=True)
            assert "studio_server" in message and "not running" in message
            batch = await call(client, "manga_batch", {"project": project})
            assert batch["studio_running"] is False and batch["batch"]["status"] == "idle"
            prompts = await call(client, "page_prompts", {"project": project, "limit": 1})
            assert prompts["studio_running"] is False and prompts["pages_total"] == 0
            assert (await call(client, "studio_server"))["running"] is False
            await call(client, "studio_server", {"action": "stop"}, error=True)

    run(flow())


def test_studio_start_refuses_a_remote_url(tmp_path, monkeypatch):
    from mcp_studio import ActionError
    from mcp_studio.studio import StudioClient
    monkeypatch.delenv("STORYTELLER_STUDIO_URL", raising=False)
    with httpx.Client(transport=httpx.MockTransport(offline)) as http:
        with pytest.raises(ActionError, match="cannot be started here"):
            StudioClient("http://192.0.2.10:5000", http).start(wait=5)
