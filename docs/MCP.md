# Story Teller MCP

Connect Story Teller to an MCP agent and use that agent's selected model for
planning, writing, review and editing. Switching the agent or its model requires
no changes to Story Teller's model settings or API keys.

Your MCP client starts the server directly, and the server reads and writes your
story projects itself. No browser, separate web server, local model or writing
API key is required. Existing local and cloud generation remain available in the
optional studio.

## Start

From the repository root, print the client configuration:

```bash
./start_mcp.sh --print-config
```

Copy the printed `mcpServers.storyteller` entry into your agent's MCP server
configuration and enable it. The client starts and stops Story Teller like
other stdio MCP servers. You do not run `start.sh` or keep another terminal open.

The launcher uses the existing project environment when its MCP dependencies
are installed. Otherwise it uses `uv` to install the small script environment
automatically. If neither is available, install [uv](https://docs.astral.sh/uv/)
or manually install `requirements-mcp.txt` into the project's `venv`.

Generated paths are absolute and work from any agent working directory. The
default storage is this checkout's `projects` folder, including existing stories.
Use `--projects-dir /absolute/path/to/projects` to select another folder.

You can also use the launcher directly in a client's command/arguments fields.
The configuration has this shape; `--print-config` fills in the actual paths:

```json
{
  "mcpServers": {
    "storyteller": {
      "command": "/absolute/path/to/story teller/start_mcp.sh",
      "args": []
    }
  }
}
```

For a client with separate command and arguments fields, use the same values.
For a client with TOML configuration, use:

```toml
[mcp_servers.storyteller]
command = "/absolute/path/to/story teller/start_mcp.sh"
args = []
```

Check the local storage configuration without starting a persistent server:

```bash
./start_mcp.sh --check
```

## Write through any MCP host

Try this in the connected agent:

> Use Story Teller to list my projects. Open my selected story, read its continuity
> and latest chapter, and help me plan and write the next chapter with your model.
> Save the draft, review it, and commit the chapter when it is ready.

For a new story:

> Use Story Teller to create a mystery titled The Last Lighthouse, set on a remote
> island. Help me establish the cast and premise, then write and save chapter one.

The server supplies its workflow as MCP instructions and `storyteller://guide`.
It exposes 41 tools: 13 core authoring tools plus 28 tools that cover every
studio feature.

### Core authoring (your agent's model)

| Tool | Purpose |
| --- | --- |
| `storyteller_status` | Check the storage, server mode and studio URL |
| `list_projects`, `create_project`, `get_project` | Open or establish a story and its canonical facts |
| `list_chapters`, `read_chapter` | Read committed prose |
| `get_writing_context` | Get continuity, recent prose and optional text-search matches |
| `prepare_writing_task` | Prepare `plan`, `write`, `review`, `revise`, `premise` or `branches` instructions for the host agent |
| `get_draft`, `save_draft` | Recover or revise the persistent next-chapter draft |
| `commit_draft` | Append the approved draft and advance chapter memory |
| `update_memory` | Merge explicit facts established in prose or supplied by the user |
| `export_story` | Return all committed chapters as Markdown, or write `md`/`txt`/`epub`/`all` files |

### Studio features

Each tool groups one studio area; an `action` argument selects the operation.
**Local** tools work on project storage without the web app or any model.
**Studio** tools use Story Teller's own models or background workers, so they
need the studio web app running (see below). Several steps offer
`prepare` → `save` actions instead: your agent's model does the work with
Story Teller's exact prompts, and the result is validated and stored exactly as
the studio would store it.

| Tool | Runs | Purpose |
| --- | --- | --- |
| `update_project_state` | local | Story Bible editor: metadata, characters (optionally replace the roster), world, plot |
| `edit_chapter` | local | Replace a committed chapter's text; later memory is re-synchronized |
| `delete_project_data` | local | Delete chapters from N, all generated content, or the whole project (needs `confirm` = slug) |
| `continuity_report` | local | Threads, seeds, character statuses, motifs and warnings |
| `world_bible` | local / studio | Read or build the World Bible (regex locally, `use_llm` in the studio) |
| `polished_versions` | local | List, read, rename or delete Combine & Polish results |
| `premise_architect` | studio / local | Premise Architect `generate`/`refine`/`expand`; `save` stores numbered beats |
| `generate_chapters` | studio | Durable background writing: N chapters, the entire premise (`-1`), or one chapter from scene briefs |
| `generation_status` | studio | Active jobs, manual session and live pipeline events (resumable with `after_event_id`) |
| `cancel_generation` | studio | Stop a running writing job or scene |
| `manual_session` | studio | Scene-by-scene Manual mode: start, write/add/update/delete/regenerate scenes, finish, resume |
| `story_feedback` | studio | Scene quality scores and next-chapter branch options |
| `polish_story` | studio | Gemini Combine & Polish (`polish` or `whole`) with progress events |
| `scene_image_prompts` | local / studio | 1–3 highlight prompts per chapter or polished story: `prepare`/`save` with your model, or `generate` |
| `manga_setup` | local | Cast sheet (identity, tags, LoRA), reference images, art and ComfyUI style |
| `manga_storyboard` | local / studio | Read, hand-edit panels, `prepare`/`save` with your model, or `generate` in the studio |
| `manga_export` | local | Natural/tag prompts per page or panel, a full zip, or a ComfyUI workflow JSON |
| `manga_render` | local | Queue ComfyUI page/panel renders, refresh render status, letter pages, start ComfyUI |
| `manga_batch` | studio | Whole-project manga production (storyboard + render every page) |
| `page_prompts` | studio / local | Whole-story photographic page prompts: start/stop/status, export, characters, clear |
| `page_images` | studio | Render page prompts to images through Image Harness |
| `local_manga` | studio | Groq storyboards rendered by local Qwen/ComfyUI: start/pause/continue/remake/edit/export |
| `manga_pages` | local / studio | Finished page library: list, upload, rename; generate a page through the studio |
| `view_image` | local | Show any image path returned by these tools (downscaled) |
| `studio_server` | — | Studio status, `start` (runs `./start.sh` in the background) or `stop` (only one this server started) |
| `studio_settings` | studio | Settings, models, `switch_model`, key-pool health and rotation (API keys are refused) |
| `activity_log` | local | Activity history, redacted log tails (`app`, `llm`, `error`, `comfyui`, `llama`, `studio`) and durable jobs |
| `vision` | studio | Person-image analysis and image chat |

Background studio jobs return immediately. Poll their status action (or
`generation_status` / `polish_story` with `wait_seconds`) for progress. Job
status reads fall back to the saved state when the studio is not running.
Exports go to `projects/<project>/exports/`; text exports are also returned
inline. Destructive actions require `confirm` set to the project slug and
should only be used when the user asked for them.

The prompts `write_story`, `review_story` and `storyboard_manga` package the
relevant context for clients that support MCP prompts. Tools provide the same
workflow for clients that expose only tools. Resources include project
inventory, project state and committed chapter Markdown. MCP sampling support
is not required.

### The studio web app

Studio tools call the running studio at `STORYTELLER_STUDIO_URL`, `--studio-url`,
`--url`, or `FLASK_HOST`/`FLASK_PORT` from `.env` (default
`http://127.0.0.1:5000`). If it is not running they return an error asking to
start it. An agent can call `studio_server` with `action='start'`; this runs
`./start.sh` detached (logging to `logs/studio.log`), which may also start
llama-server. The studio keeps running after the MCP client exits. Local tools
and the studio share cross-process project leases, so local edits refuse to run
while the studio is writing, storyboarding or rendering the same project.

## Persistence and conflicts

`get_project` and `get_writing_context` return `state_version`. Supply that as
`expected_version` on draft saves, commits and memory updates. A draft save
returns a `draft_revision`; provide that token when revising or committing it.
New drafts omit `draft_revision`. Each save sends the complete ordered scene
list, with records shaped like:

```json
{
  "text": "The lantern flickered as Mira reached the stairwell.",
  "summary": "Mira enters the lighthouse stairwell.",
  "location": "Lighthouse stairwell",
  "characters": ["Mira"]
}
```

Drafts survive agent and MCP process restarts. A conflict means another write
changed the project or draft: reload, reconcile the text, and explicitly save
against the current versions. Busy projects return a conflict while the studio
is generating or performing another claimed operation.

For each commit, choose a unique `request_id`, such as a UUID. Retry a failed
network response using the same request ID, version and draft revision. The
saved receipt returns the original result instead of appending a second chapter.

Commits are append-only. They refuse to overwrite an existing chapter or the
studio's pending WIP checkpoint. They write standard chapter Markdown, summaries,
scene counts, word counts and manga scene outlines. Use the studio's existing
chapter editor for edits to committed history.

The host agent supplies summaries and factual continuity updates. The MCP path
does not run automatic model-based evolution or FAISS embedding. Context includes
structured state, recent prose and text search; use `read_chapter` for complete
older passages and `get_project` for full state when context is marked truncated.
Manga, rendering and every other studio control are also available through
the studio feature tools above. Unfinished legacy studio WIP chapters must be
finalized (for example with `manual_session` `resume` then `finish`) before
appending through MCP.

## Streamable HTTP

For an agent that connects to a local HTTP MCP endpoint:

```bash
./start_mcp.sh --transport streamable-http --port 8765
```

Connect the client to `http://127.0.0.1:8765/mcp`. The listener accepts loopback
hosts. This server also manages projects directly and does not require the web
app. Stdio remains the default and writes only MCP protocol messages to stdout.

## Optional connection through the studio API

If you specifically want the MCP server to use a running Story Teller web app,
pass its URL explicitly:

```bash
./start_mcp.sh --url http://127.0.0.1:5000 --print-config
```

That configuration uses the updated app's authoring API for the core
authoring tools. Set `STORYTELLER_URL` to select the same mode through the
environment (ignored when `--projects-dir` is given). Direct storage remains the
default.

For a manually managed Python 3.11+ environment, `requirements-mcp.txt` is
enough for the core authoring tools. The studio feature tools import Story
Teller's pipeline modules, so run the server with the project's `venv` (as
`start_mcp.sh` does) to use them.

## Verify

```bash
./venv/bin/python -m pytest -q -p no:cacheprovider \
  test_agent_authoring.py test_agent_authoring_routes.py test_storyteller_mcp.py \
  test_storyteller_standalone.py test_storyteller_mcp_studio.py test_story_versions_routes.py
```

The tests use temporary projects and cover model-free authoring, conflicts,
durable drafts, idempotent commits, a real subprocess MCP stdio handshake,
local studio tools, host-agent manga storyboards and scene prompts, and the
exact studio requests and event streams used by studio tools.

## Connected clients on this machine

Every client launches the same `start_mcp.sh`, so new tools appear after a
client restart without config changes:

| Client | Config |
| --- | --- |
| Claude Code | `~/.claude.json` (user scope) |
| Claude Desktop | `~/.config/Claude/claude_desktop_config.json`, `~/.config/Claude-3p/claude_desktop_config.json` |
| Codex CLI and app | `~/.codex/config.toml` (`tool_timeout_sec = 900`) |
| Cursor | `~/.cursor/mcp.json` |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` |
| VS Code (Copilot Chat) | `~/.config/Code/User/mcp.json` |
| GitHub Copilot CLI | `~/.copilot/mcp-config.json` |
| Gemini CLI | `~/.gemini/settings.json` (`timeout` 900000 ms) |
| Antigravity CLI and IDE | `~/.gemini/config/mcp_config.json` |
| Cline | `~/.cline/data/settings/cline_mcp_settings.json`, `~/.cline/mcp.json` (`timeout` 900 s) |
| OpenCode | `~/.config/opencode/opencode.json` |
| Devin | `~/.config/devin/mcp_config.json` |

Studio model calls such as premise generation can take several minutes, so
clients with a configurable tool timeout use 900 seconds.
