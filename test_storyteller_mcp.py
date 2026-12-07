"""The public MCP contract works without importing Story Teller's model stack."""
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import selectors
import subprocess
import sys
import threading
import time

import httpx
import pytest

pytest.importorskip("mcp.server.mcpserver", reason="Install requirements-mcp.txt for adapter tests")
from mcp import Client, StdioServerParameters

from storyteller_mcp import build_server


PROJECT = "harbor_lights"
CONTEXT = {
    "project": PROJECT,
    "state_version": 7,
    "next_chapter": 2,
    "context": "Mira found the brass compass at the harbor.",
    "state": {"metadata": {"title": "Harbor Lights"}, "characters": {"Mira": {}}},
    "recent_chapters": [],
    "matches": [],
}


def response_payload(path):
    if path.endswith("/context"):
        return CONTEXT
    if path == "/api/authoring":
        return {"service": "story-teller-authoring", "model_mode": "host_agent", "api_version": 1}
    if path.endswith("/projects"):
        return {"projects": [{"project": PROJECT, "title": "Harbor Lights"}]}
    if path.endswith("/draft"):
        return {"project": PROJECT, "draft": {"revision": "draft-v2", "base_state_version": 7}}
    if path.endswith("/commit"):
        return {"project": PROJECT, "chapter": 2, "state_version": 8, "request_id": "commit-unique"}
    if path.endswith("/memory"):
        return {"project": PROJECT, "state_version": 8, "state": CONTEXT["state"]}
    if path.endswith("/export"):
        return {"project": PROJECT, "markdown": "# Harbor Lights\n\nThe compass turned."}
    if path.endswith("/chapters/1"):
        return {"project": PROJECT, "chapter": 1, "text": "# Chapter 1: The Compass\n\nMira arrived."}
    if path.endswith("/chapters"):
        return {"project": PROJECT, "chapters": [{"chapter": 1, "title": "The Compass", "words": 2}]}
    return {"project": PROJECT, "state_version": 7, "state": CONTEXT["state"]}


@pytest.fixture
def mcp_contract():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response_payload(request.url.path))

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        yield build_server("http://127.0.0.1:5000", http_client=client), requests


def call(server, name, arguments=None):
    async def invoke():
        async with Client(server, mode="legacy") as client:
            return await client.call_tool(name, arguments or {})

    return asyncio.run(invoke())


def test_registered_tools_advertise_versioned_writes_and_typed_scenes(mcp_contract):
    server, _ = mcp_contract
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert {
        "storyteller_status", "list_projects", "create_project", "get_project",
        "list_chapters", "read_chapter", "get_writing_context", "get_draft",
        "save_draft", "commit_draft", "update_memory", "export_story", "prepare_writing_task",
    } <= tools.keys()
    for name in ("save_draft", "commit_draft", "update_memory"):
        assert "expected_version" in tools[name].input_schema["required"]
    assert {"draft_revision", "request_id"} <= set(tools["commit_draft"].input_schema["required"])
    scene_schema = tools["save_draft"].input_schema["properties"]["scenes"]
    assert scene_schema["type"] == "array"


def test_save_commit_and_memory_forward_concurrency_tokens(mcp_contract):
    server, requests = mcp_contract
    scenes = [{"text": "Mira opened the compass.", "summary": "The compass opens.",
               "location": "Harbor", "characters": ["Mira"]}]
    result = call(server, "save_draft", {
        "project": PROJECT, "title": "Northbound", "scenes": scenes,
        "summary": "Mira discovers a heading.", "expected_version": 7,
        "draft_revision": "draft-v1",
    })
    assert not result.is_error
    assert requests[-1].method == "PUT"
    payload = json.loads(requests[-1].content)
    assert payload["expected_version"] == 7
    assert payload["draft_revision"] == "draft-v1"
    assert payload["scenes"][0]["text"] == scenes[0]["text"]
    assert requests[-1].url.path == f"/api/authoring/projects/{PROJECT}/draft"

    result = call(server, "commit_draft", {
        "project": PROJECT, "expected_version": 7,
        "draft_revision": "draft-v2", "request_id": "commit-unique",
    })
    assert not result.is_error
    assert requests[-1].method == "POST"
    assert json.loads(requests[-1].content) == {
        "expected_version": 7, "draft_revision": "draft-v2", "request_id": "commit-unique",
    }

    result = call(server, "update_memory", {
        "project": PROJECT, "expected_version": 8,
        "updates": {"characters": {"Mira": {"state": {"location": "Harbor"}}}},
    })
    assert not result.is_error
    assert requests[-1].method == "PATCH"
    assert json.loads(requests[-1].content)["expected_version"] == 8


@pytest.mark.parametrize("project", ["../outside", "harbor/lights", "a?x=1", "a#fragment", "a%2Fb", "", "Uppercase"])
def test_invalid_project_never_reaches_http(mcp_contract, project):
    server, requests = mcp_contract
    result = call(server, "get_project", {"project": project})
    assert result.is_error
    assert not requests


def test_search_query_is_encoded_as_data(mcp_contract):
    server, requests = mcp_contract
    query = "compass & chapter=999/#north"
    result = call(server, "get_writing_context", {
        "project": PROJECT, "query": query, "recent_chapters": 1, "max_chars": 3000,
    })
    assert not result.is_error
    assert requests[-1].url.path.endswith("/context")
    assert requests[-1].url.params["query"] == query
    assert requests[-1].url.params["recent_chapters"] == "1"
    assert requests[-1].url.params["max_chars"] == "3000"


def test_api_conflict_is_reported_as_tool_error():
    def stale(request):
        return httpx.Response(409, json={"error": "State changed; reload context before saving."})

    with httpx.Client(transport=httpx.MockTransport(stale)) as client:
        server = build_server(http_client=client)
        result = call(server, "commit_draft", {
            "project": PROJECT, "expected_version": 7,
            "draft_revision": "old", "request_id": "commit-stale",
        })
    assert result.is_error
    message = " ".join(part.text for part in result.content if part.type == "text")
    assert "State changed" in message
    assert "Traceback" not in message


@pytest.mark.parametrize("stage", ["plan", "write", "review", "revise"])
def test_preparing_agent_work_is_read_only_and_preserves_user_instructions(mcp_contract, stage):
    server, requests = mcp_contract
    result = call(server, "prepare_writing_task", {
        "project": PROJECT, "stage": stage,
        "instructions": "Follow the compass; preserve Mira's voice.",
    })
    assert not result.is_error
    task = result.structured_content or json.loads(result.content[0].text)
    assert task["stage"] == stage
    assert task["user_instructions"] == "Follow the compass; preserve Mira's voice."
    assert task["writing_context"]["state_version"] == 7
    assert task["draft"]["revision"] == "draft-v2"
    assert requests and all(request.method == "GET" for request in requests)


def test_current_sdk_client_reads_dynamic_resources_and_prompt_context(mcp_contract):
    server, requests = mcp_contract

    async def read():
        async with Client(server) as client:
            templates = await client.list_resource_templates()
            assert any("{project}" in template.uri_template for template in templates.resource_templates)
            state = await client.read_resource(f"storyteller://projects/{PROJECT}/state")
            state_text = state.contents[0].text
            assert json.loads(state_text)["state_version"] == 7
            chapter = await client.read_resource(f"storyteller://projects/{PROJECT}/chapters/1")
            assert "Mira arrived" in chapter.contents[0].text
            prompt = await client.get_prompt("review_story", {"project": PROJECT, "instructions": "Check continuity."})
            assert "Check continuity" in prompt.messages[0].content.text

    asyncio.run(read())
    assert requests and all(request.method == "GET" for request in requests)


@pytest.mark.parametrize("status,payload", [(200, []), (502, "<html>gateway unavailable</html>")])
def test_invalid_backend_response_is_a_useful_tool_error(status, payload):
    def invalid(request):
        if isinstance(payload, str):
            return httpx.Response(status, text=payload)
        return httpx.Response(status, json=payload)

    with httpx.Client(transport=httpx.MockTransport(invalid)) as client:
        result = call(build_server(http_client=client), "list_projects")
    assert result.is_error
    message = " ".join(part.text for part in result.content if part.type == "text")
    assert "API" in message and "Traceback" not in message


def test_unreachable_app_is_actionable_tool_error():
    def offline(request):
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(offline)) as client:
        server = build_server(http_client=client)
        result = call(server, "list_projects")
    assert result.is_error
    message = " ".join(part.text for part in result.content if part.type == "text")
    assert "Story Teller" in message
    assert "Traceback" not in message


def test_mcp_import_does_not_load_model_stack_or_print_configuration():
    probe = subprocess.run([
        sys.executable, "-c",
        "import sys, storyteller_mcp; "
        "assert not any(k == 'config' or k.startswith(('models.', 'sentence_transformers', 'llama_cpp')) "
        "for k in sys.modules); print('isolated')",
    ], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=15, check=True)
    assert probe.stdout == "isolated\n"


@contextmanager
def authoring_http_fixture():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = response_payload(self.path.partition("?")[0])
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def test_real_stdio_protocol_lists_and_calls_tools_resources_and_prompts():
    """Every emitted stdout line must be JSON-RPC, including on legacy hosts."""
    script = Path(__file__).with_name("storyteller_mcp.py")
    with authoring_http_fixture() as url:
        process = subprocess.Popen(
            [sys.executable, str(script), "--url", url],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd="/tmp", bufsize=0,
        )
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)

        def exchange(request):
            process.stdin.write((json.dumps(request) + "\n").encode())
            process.stdin.flush()
            expected_id = request.get("id")
            if expected_id is None:
                return None
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                assert selector.select(timeout=max(0, deadline - time.monotonic())), "MCP response timed out"
                line = process.stdout.readline()
                assert line, "MCP server exited before answering"
                message = json.loads(line)
                assert message.get("jsonrpc") == "2.0", line
                if message.get("id") == expected_id:
                    assert "error" not in message, message
                    return message["result"]
            pytest.fail("MCP response never arrived")

        try:
            initialized = exchange({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "storyteller-tests", "version": "1"},
            }})
            assert initialized["serverInfo"]["name"]
            exchange({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = exchange({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            assert "commit_draft" in {tool["name"] for tool in tools["tools"]}
            resources = exchange({"jsonrpc": "2.0", "id": 3, "method": "resources/list", "params": {}})
            assert "storyteller://guide" in {resource["uri"] for resource in resources["resources"]}
            prompts = exchange({"jsonrpc": "2.0", "id": 4, "method": "prompts/list", "params": {}})
            assert {"write_story", "review_story"} <= {prompt["name"] for prompt in prompts["prompts"]}
            status = exchange({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "storyteller_status", "arguments": {},
            }})
            assert not status.get("isError")
            guide = exchange({"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {
                "uri": "storyteller://guide",
            }})
            assert guide["contents"][0]["text"]
            prompt = exchange({"jsonrpc": "2.0", "id": 7, "method": "prompts/get", "params": {
                "name": "write_story", "arguments": {"project": PROJECT, "instructions": "Follow the compass."},
            }})
            assert prompt["messages"]
            assert "compass" in json.dumps(prompt).lower()
        finally:
            selector.close()
            process.terminate()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate(timeout=5)


def test_stdio_to_real_app_persists_draft_across_restart_and_publishes_to_reader(tmp_path, monkeypatch):
    """Exercise the real agent → MCP subprocess → HTTP → storage → reader path."""
    monkeypatch.setenv("STORY_AUTO_RESUME", "false")
    monkeypatch.setenv("STORY_ACTIVITY_DB", str(tmp_path / "activity.sqlite3"))
    import app as storyteller_app
    import config
    from werkzeug.serving import make_server

    monkeypatch.setattr(config, "PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setattr(config, "GROQ_QUOTA_DB", str(tmp_path / "quotas.sqlite3"))

    def unexpected_model_call(*_args, **_kwargs):
        raise AssertionError("External authoring must never initialize or invoke the model pipeline")

    monkeypatch.setattr(storyteller_app.PipelineOrchestrator, "_init_models", unexpected_model_call)
    monkeypatch.setattr(storyteller_app.PipelineOrchestrator, "generate_chapter", unexpected_model_call)
    web_app = storyteller_app.create_app()
    web_app.testing = True
    web_server = make_server("127.0.0.1", 0, web_app, threaded=True)
    worker = threading.Thread(target=web_server.serve_forever, daemon=True)
    worker.start()
    api_url = f"http://127.0.0.1:{web_server.server_port}"
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("storyteller_mcp.py")), "--url", api_url],
        cwd=tmp_path,
    )
    prose = "Mira unlocked the observatory door. The brass telescope pointed at an empty patch of sky."

    async def invoke(client, name, arguments=None):
        result = await client.call_tool(name, arguments or {})
        assert not result.is_error, result
        return result.structured_content or json.loads(result.content[0].text)

    async def author_story():
        async with Client(parameters, mode="legacy", read_timeout_seconds=15) as client:
            created = await invoke(client, "create_project", {
                "title": "MCP Roundtrip Story", "genre": "mystery",
                "premise": "An astronomer investigates a missing star.",
                "characters": {"Mira": {"description": "An astronomer."}},
            })
            project, version = created["project"], created["state_version"]
            saved = await invoke(client, "save_draft", {
                "project": project, "title": "The Observatory",
                "summary": "Mira enters the observatory and discovers the missing star.",
                "scenes": [{"text": prose, "summary": "Mira enters the observatory.",
                            "location": "Observatory", "characters": ["Mira"]}],
                "expected_version": version,
            })
            revision = saved["draft"]["revision"]

        # A newly launched MCP process must recover the same persisted draft.
        async with Client(parameters, mode="legacy", read_timeout_seconds=15) as client:
            recovered = await invoke(client, "get_draft", {"project": project})
            assert recovered["draft"]["revision"] == revision
            assert recovered["draft"]["scenes"][0]["text"] == prose
            commit_args = {"project": project, "expected_version": version,
                           "draft_revision": revision, "request_id": "roundtrip-commit-001"}
            committed = await invoke(client, "commit_draft", commit_args)
            assert await invoke(client, "commit_draft", commit_args) == committed
            assert committed["chapter"] == 1
            memory = await invoke(client, "update_memory", {
                "project": project, "expected_version": committed["state_version"],
                "updates": {"characters": {"Mira": {"state": {"location": "Observatory"}}}},
            })
            context = await invoke(client, "get_writing_context", {"project": project, "query": "telescope"})
            assert context["state_version"] == memory["state_version"]
            assert context["next_chapter"] == 2 and context["matches"]
            assert "Observatory" in context["context"]
            chapter = await invoke(client, "read_chapter", {"project": project, "chapter": 1})
            assert prose in chapter["text"]
            exported = await invoke(client, "export_story", {"project": project})
            assert prose in exported["markdown"]
            assert (await invoke(client, "get_draft", {"project": project}))["draft"] is None
            return project

    try:
        project = asyncio.run(author_story())
        # The pre-existing Reader endpoints consume the same committed files/state.
        with httpx.Client(base_url=api_url, timeout=10, trust_env=False) as browser:
            chapters = browser.get(f"/api/project/{project}/chapters")
            chapters.raise_for_status()
            assert [(chapter["number"], chapter["status"]) for chapter in chapters.json()["chapters"]] == [(1, "completed")]
            story = browser.get(f"/api/project/{project}")
            story.raise_for_status()
            state = story.json()["state"]
            assert story.json()["info"]["current_chapter"] == 1
            assert state["metadata"]["total_scenes_written"] == 1
            assert state["characters"]["Mira"]["state"]["location"] == "Observatory"
            assert prose in browser.get(f"/api/project/{project}/chapter/1").json()["content"]
        assert len(list((tmp_path / "projects" / project / "chapters").glob("chapter_*.md"))) == 1
    finally:
        web_server.shutdown()
        web_server.server_close()
        worker.join(timeout=5)
