"""A normal MCP client can start and use Story Teller without a web service."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

pytest.importorskip("mcp.server.mcpserver", reason="Install requirements-mcp.txt for MCP tests")
from mcp import Client, StdioServerParameters

from storyteller_mcp import build_server


SCRIPT = Path(__file__).with_name("storyteller_mcp.py").resolve()


def parameters(projects_dir, cwd, *, environment=None):
    return StdioServerParameters(
        command=sys.executable,
        args=[str(SCRIPT), "--projects-dir", str(projects_dir)],
        cwd=cwd,
        env=environment,
    )


async def invoke(client, name, arguments=None):
    result = await client.call_tool(name, arguments or {})
    assert not result.is_error, result
    return result.structured_content or json.loads(result.content[0].text)


def test_stdio_starts_offline_and_recovers_draft_without_a_web_app(tmp_path, monkeypatch):
    """The configured command owns its lifetime and directly persists the story."""
    monkeypatch.delenv("STORYTELLER_URL", raising=False)
    projects_dir = tmp_path / "stories with spaces"
    # Fail any attempted provider/API connection in both MCP subprocesses.
    network_guard = tmp_path / "network_guard"
    network_guard.mkdir()
    (network_guard / "sitecustomize.py").write_text(
        "import socket\n"
        "def no_network(self, *args, **kwargs):\n"
        "    raise AssertionError('Standalone MCP must not open a network connection')\n"
        "socket.socket.connect = no_network\n",
        encoding="utf-8",
    )
    environment = dict(os.environ, PYTHONPATH=str(network_guard))
    command = parameters(projects_dir, tmp_path, environment=environment)
    prose = "Mira lifted the lantern. A second light answered from the abandoned tower."

    async def author_story():
        async with Client(command, mode="legacy", read_timeout_seconds=15) as client:
            status = await invoke(client, "storyteller_status")
            assert status["backend"] == "standalone"
            assert status["projects_dir"] == str(projects_dir)
            assert len((await client.list_tools()).tools) == 41
            assert (await client.read_resource("storyteller://guide")).contents
            created = await invoke(client, "create_project", {
                "title": "The Tower Signal", "genre": "mystery",
                "premise": "A keeper investigates lights in an abandoned tower.",
                "characters": {"Mira": {"description": "A lighthouse keeper.", "pronouns": "she/her"}},
            })
            project, version = created["project"], created["state_version"]
            saved = await invoke(client, "save_draft", {
                "project": project, "title": "An Answering Light",
                "scenes": [{"text": prose, "summary": "Mira sees an answering light.",
                            "location": "Lighthouse", "characters": ["Mira"]}],
                "summary": "A light answers Mira's lantern from the tower.",
                "expected_version": version,
            })
            revision = saved["draft"]["revision"]

        async with Client(command, mode="legacy", read_timeout_seconds=15) as client:
            recovered = await invoke(client, "get_draft", {"project": project})
            assert recovered["draft"]["revision"] == revision
            assert recovered["draft"]["scenes"][0]["text"] == prose
            commit_args = {"project": project, "expected_version": version,
                           "draft_revision": revision, "request_id": "offline-chapter-one"}
            committed = await invoke(client, "commit_draft", commit_args)
            assert await invoke(client, "commit_draft", commit_args) == committed
            memory = await invoke(client, "update_memory", {
                "project": project, "expected_version": committed["state_version"],
                "updates": {"characters": {"Mira": {"state": {"location": "Lighthouse"}}}},
            })
            context = await invoke(client, "get_writing_context", {"project": project, "query": "light"})
            assert context["state_version"] == memory["state_version"]
            assert context["next_chapter"] == 2
            assert "Lighthouse" in context["context"]
            chapter = await invoke(client, "read_chapter", {"project": project, "chapter": 1})
            assert prose in chapter["text"]
            assert prose in (await invoke(client, "export_story", {"project": project}))["markdown"]
            assert (await invoke(client, "get_draft", {"project": project}))["draft"] is None
            return project

    project = asyncio.run(author_story())
    directory = projects_dir / project
    assert len(list((directory / "chapters").glob("chapter_*.md"))) == 1
    assert json.loads((directory / "state.json").read_text())["metadata"]["current_chapter"] == 1


def test_local_tools_do_not_use_an_http_client(tmp_path, monkeypatch):
    def no_http(*_args, **_kwargs):
        raise AssertionError("Local authoring must not use HTTP")

    monkeypatch.setattr(httpx.Client, "request", no_http)
    server = build_server(projects_dir=tmp_path / "stories")

    async def local_flow():
        async with Client(server, mode="legacy") as client:
            created = await invoke(client, "create_project", {
                "title": "A Local Story", "genre": "fiction", "premise": "A letter arrives.",
            })
            projects = await invoke(client, "list_projects")
            assert projects["projects"][0]["project"] == created["project"]
            assert (await invoke(client, "storyteller_status"))["backend"] == "standalone"

    asyncio.run(local_flow())


def test_local_startup_imports_no_web_model_or_embedding_stack(tmp_path):
    probe_code = """
import asyncio
import sys
from mcp import Client
from storyteller_mcp import build_server

async def verify():
    async with Client(build_server(projects_dir=sys.argv[1]), mode="legacy") as client:
        result = await client.call_tool("create_project", {
            "title": "Isolated", "genre": "fiction", "premise": "No model is loaded."
        })
        assert not result.is_error, result
        context = await client.call_tool("get_writing_context", {"project": "isolated"})
        assert not context.is_error, context

asyncio.run(verify())
forbidden = ("flask", "config", "models", "faiss", "sentence_transformers", "llama_cpp")
unexpected = [name for name in sys.modules
              if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)]
assert not unexpected, unexpected
print("standalone-isolated")
"""
    probe = subprocess.run([
        sys.executable, "-c", probe_code, str(tmp_path / "stories"),
    ], cwd=SCRIPT.parent, capture_output=True, text=True, timeout=15, check=True)
    assert probe.stdout == "standalone-isolated\n"


def test_printed_config_launches_standalone_from_a_foreign_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("STORYTELLER_URL", raising=False)
    projects_dir = tmp_path / "stories"
    printed = subprocess.run([
        sys.executable, str(SCRIPT), "--projects-dir", str(projects_dir), "--print-config",
    ], cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
    config = json.loads(printed.stdout)["mcpServers"]["storyteller"]
    assert Path(config["command"]).is_absolute()
    assert "--url" not in config["args"]
    assert "--projects-dir" in config["args"]
    assert str(projects_dir) in config["args"]
    command = StdioServerParameters(command=config["command"], args=config["args"], cwd=tmp_path)

    async def launch_printed_config():
        async with Client(command, mode="legacy", read_timeout_seconds=15) as client:
            status = await invoke(client, "storyteller_status")
            assert status["backend"] == "standalone"
            assert status["projects_dir"] == str(projects_dir)

    asyncio.run(launch_printed_config())
    checked = subprocess.run([
        sys.executable, str(SCRIPT), "--projects-dir", str(projects_dir), "--check",
    ], cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
    assert json.loads(checked.stdout)["backend"] == "standalone"


def test_two_mcp_processes_reject_stale_concurrent_memory_updates(tmp_path, monkeypatch):
    monkeypatch.delenv("STORYTELLER_URL", raising=False)
    projects_dir = tmp_path / "stories"
    command = parameters(projects_dir, tmp_path)

    async def race():
        async with Client(command, mode="legacy", read_timeout_seconds=15) as first:
            async with Client(command, mode="legacy", read_timeout_seconds=15) as second:
                created = await invoke(first, "create_project", {
                    "title": "One Canon", "genre": "fiction", "premise": "Only one update may win.",
                })
                project, version = created["project"], created["state_version"]
                observed = await invoke(second, "get_project", {"project": project})
                assert observed["state_version"] == version
                results = await asyncio.gather(*(
                    client.call_tool("update_memory", {
                        "project": project, "expected_version": version,
                        "updates": {"world": {"locations": {name: name + " description"}}},
                    }) for client, name in ((first, "Harbor"), (second, "Tower"))
                ))
                assert sorted(result.is_error for result in results) == [False, True]
                successful = next(result for result in results if not result.is_error)
                written = successful.structured_content or json.loads(successful.content[0].text)
                final = await invoke(first, "get_project", {"project": project})
                # StateManager may also register a new location entity on load;
                # compare the returned version and count the logical write.
                assert final["state_version"] == written["state_version"] > version
                assert len(final["state"]["world"]["locations"]) == 1
                history = [json.loads(line) for line in
                           (projects_dir / project / "state_history.jsonl").read_text().splitlines()]
                assert sum(entry["action"] == "agent_update_memory" for entry in history) == 1

    asyncio.run(race())
