# Story Teller

**Story Teller** is a multi-agent AI fiction generation system for writing long-form stories chapter by chapter — with a live-streaming web UI, a CLI, semantic story memory, and pluggable LLM backends.

**Use your own agent/model:** the [Story Teller MCP server](docs/MCP.md) exposes
projects, writing context, persistent drafts, chapter commits and continuity
memory to MCP clients, plus every studio feature (story bible, chapter editing,
premise, generation, polish, manga, page prompts and images, settings, logs).
The connected agent handles planning, writing and review with its selected model.
Your client launches the server directly; the web app is needed only for features
that use Story Teller's own models. Run `./start_mcp.sh --print-config` for a client config.

## Features

- **Multi-agent pipeline** — Architect, Planner, Writer, Consistency Engine, Editor agents collaborate on each chapter
- **Live streaming** — Generation events stream over SSE to the web UI in real time
- **Story memory** — Semantic retrieval (FAISS + sentence-transformers) keeps characters and plot consistent across chapters
- **Multiple backends** — Local GGUF inference (`llama.cpp`), Groq, Gemini, or OpenRouter
- **Manual mode** — Write scenes interactively, scene by scene, with AI assistance
- **Combine & Polish** — Gemini-powered full-story combine, analysis, and polish pass
- **State management** — Editable `state.json` tracks all characters, premise steps, and chapter history
- **CLI** — Full-featured command-line interface for headless generation

## Project Structure

```text
story-teller/
├── app.py                  # Flask REST API + SSE endpoints
├── web_ui.py               # React build serving + classic fallback
├── frontend/               # React + TypeScript views, Vite build, browser tests
├── main.py                 # CLI entry point
├── config.py               # Central configuration and environment defaults
├── start.sh                # Gunicorn production launch script
├── agents/                 # Architect, Planner, Writer, Consistency, Editor, Voice, Pacing
├── pipeline/               # Orchestrator, Gemini combiner, exporter, world bible
├── memory/                 # State manager, retriever, vector store, evolution engine
├── models/                 # LlamaCPP, Groq, Gemini, OpenRouter wrappers
├── static/                 # Compiled React assets + classic JavaScript/CSS
├── templates/              # Classic Jinja2 interface (/classic)
└── projects/               # Generated story projects (gitignored)
```

## Requirements

- Python 3.9+
- `pip` / `venv`
- Node.js 22.12+ and [pnpm](https://pnpm.io) to build the React interface
- For local generation: a `.gguf` model file (e.g. Mistral, LLaMA 3)
- Optional: `GROQ_API_KEY` for Groq cloud backend
- Optional: `GEMINI_API_KEY` for Combine & Polish

## Install

```bash
git clone <repo-url>
cd story-teller
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
bash scripts/build_frontend.sh
```

The main interface now uses **React + TypeScript + Vite**, with separate components
for the library, story details, premise, generation, manual scenes, reader,
polishing, story bible, activity, vision, and settings. Flask still serves the
APIs and existing Python story engine. Existing project files need no migration.

`./start.sh` rebuilds changed frontend sources and serves everything at
`http://localhost:5000`. The build is also available explicitly through
`bash scripts/build_frontend.sh`. Node is not a second production server.
The previous interface remains available at `/classic`; a Python-only checkout
without compiled assets falls back to it automatically.

For frontend development, run the Flask app, then `pnpm --dir frontend run dev`
and open `http://localhost:5173/static/app/`. API requests are proxied to Flask.
Set `STORY_API_URL` when using another backend port.

See [frontend architecture and validation](docs/FRONTEND_MIGRATION.md) for the
component map, test commands, and migration boundaries.

## Configure

```bash
cp .env.example .env
# Edit .env and fill in your API keys and model paths
```

Key environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `BACKEND_MODE` | `local` | Active backend: `local` \| `groq` \| `gemini` \| `openrouter` \| `hybrid` |
| `LLAMA_MODEL_PATH` | — | Path to your `.gguf` model file |
| `LLAMA_PROMPT_TEMPLATE` | `chatml` | Prompt format: `mistral` \| `llama3` \| `chatml` |
| `LLAMA_N_GPU_LAYERS` | `999` | GPU offload layers for llama.cpp |
| `LLAMA_EXTRA_MODEL_DIRS` | — | Extra comma-separated directories scanned for `.gguf` files |
| `LLAMA_SERVER_URL` | `http://127.0.0.1:8080` | llama-server endpoint, preferred over in-process inference when reachable |
| `LLAMA_SERVER_BIN` | `llama-server` | Binary (absolute path or on `PATH`) used by `./start.sh` / `scripts/run_llama_server.sh` |
| `AUTOSTART_LLAMA_SERVER` | `true` | Let `./start.sh` launch llama-server in local/hybrid mode |
| `GROQ_API_KEY` | — | Enables Groq API backend |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model ID |
| `GROQ_TPM_LIMIT` | `6000` | Set to the selected model's actual organization TPM limit in Groq Console |
| `GEMINI_API_KEY` | — | Enables Combine & Polish |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for polishing |
| `OPENROUTER_API_KEY` | — | Enables OpenRouter backend |
| `EMBEDDING_LOCAL_FILES_ONLY` | `true` | Keep embedding model offline; set `false` for first-run download |
| `FLASK_DEBUG` | `false` | Never set `true` in production |

See [`.env.example`](.env.example) for the full list of options.

### Quota-aware Groq generation

Qwen remains the prose writer. When the configured Gemini model passes a structured
health check, it handles architecture, scene planning, continuity, editing and
narrative evolution. A working local GGUF takes precedence when hybrid routing is
enabled. Support-provider outages open a short circuit breaker; necessary work
falls back through the same Groq admission path.

Every Groq request, including streaming and JSON repairs, reserves complete input
and output allowance atomically in `runtime/quotas.sqlite3`. Successful and error
headers update the ledger. Normal and terminal streamed usage reconcile charges;
missing usage and possibly dispatched failures retain conservative charges.
Credentials share one workload budget. There is no account quota stacking.

Set `GROQ_RPM_LIMIT`, `GROQ_TPM_LIMIT`, `GROQ_RPD_LIMIT`, `GROQ_TPD_LIMIT` to the
actual Console ceilings; optional `GROQ_ITPM_LIMIT`/`GROQ_OTPM_LIMIT` use zero when
not applicable. Header ceilings can lower configured limits. Defaults keep 20%
headroom and learn a more conservative input estimate after underestimation.
The terminal reports waiting, provider switches and token usage. Capacity and
external usage can still cause waits; this system cannot guarantee uninterrupted
cloud inference. `/api/keys/status` exposes safe quota telemetry.

Scene generation gets one draft plus `SCENE_REPAIR_CALLS=2` shared repair/polish
calls. Exact cited passages are patched first. Exhaustion preserves the latest
full draft and marks it for review. Known missing premise beats and character
introduction evidence are repaired before prose without a corrective model call.

Exact input/state checkpoints save completed model responses and interrupted
stream drafts. Normal and batch-manual jobs persist their target chapter with a
lease; `./start.sh` enables recovery after a restart and bounded retries after
outages. Completed chapters are never repeated. Interactive manual sessions keep
their existing WIP resume flow. Stop cancels persisted jobs. `/api/jobs` reports
job status. Private runtime data is excluded from version control. Restart the
running server and refresh the browser after upgrading.

Validation and observed limitations are recorded in
[the optimization plan](docs/RATE_LIMIT_OPTIMIZATION_PLAN.md).

### Optional rotating proxy for OpenCode

This repository includes a small localhost-only HTTP proxy that rotates through
upstream HTTP proxies once per client connection (including HTTPS `CONNECT`).
It is independent of the story application and can be used by OpenCode or any
client that honors standard proxy environment variables:

```bash
export ROTATING_PROXY_URLS='http://user:password@proxy1.example:3128,http://proxy2.example:3128'
python proxy_rotator.py --listen-port 8080
```

In the shell that launches OpenCode:

```bash
export HTTP_PROXY=http://127.0.0.1:8080
export HTTPS_PROXY=http://127.0.0.1:8080
opencode
```

Use `NO_PROXY=127.0.0.1,localhost` so local services are not sent through the
upstream pool. The proxy list must contain reachable HTTP/HTTPS proxy URLs;
this tool does not create proxy IPs or bypass provider limits.

## Local Model Setup (llama.cpp)

Place a `.gguf` file under `models/` and point `LLAMA_MODEL_PATH` to it.
Quote paths containing spaces in `.env` (the Settings page does this for you).

**Recommended: llama-server.** If a [llama.cpp](https://github.com/ggml-org/llama.cpp)
`llama-server` binary is on `PATH` (or set `LLAMA_SERVER_BIN`), `./start.sh`
starts it automatically, and all local calls go through it with a shared prompt
cache and grammar-constrained JSON. Run it manually with
`bash scripts/run_llama_server.sh` (`--daemon`, `--stop`, `--restart`). When it
is unreachable, Story Teller falls back to in-process `llama-cpp-python`; a
server failure *during* a generation is reported instead of loading a second
copy of the model.

In-process fallback:

CPU install:

```bash
pip install llama-cpp-python
```

CUDA (GPU) build:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install --force-reinstall llama-cpp-python
```

## Running

**Web UI** (default at `http://127.0.0.1:5000`):

```bash
# Development
python app.py

# Production (Gunicorn)
./start.sh
```

**CLI**:

```bash
python main.py new                                          # Create a project
python main.py generate <project_name> --chapters 1        # Generate chapters
python main.py list                                         # List all projects
python main.py status <project_name>                        # Project status
python main.py read <project_name> [chapter_number]        # Read a chapter
python main.py delete-chapters <project_name> <from> --yes # Delete from chapter N
python main.py serve                                        # Start web server
```

## Web UI Workflow

1. Create a project — set title, genre, premise, setting, themes, and characters
2. Select a backend/model from the header model selector
3. Generate chapters (1–10 at a time) and watch live token/agent output stream
4. Use **Manual Page** for interactive scene-by-scene chapter writing
5. Read, edit, or resume chapters; delete from chapter N to rewind state
6. Inspect and edit story state in the **State** panel
7. Run **Combine & Polish** (requires Gemini API key) and download the polished story

## API Overview

| Group | Routes |
|---|---|
| Models | `GET /api/models` · `POST /api/models/switch` |
| Projects | `GET /api/projects` · `POST /api/project/create` · `GET/DELETE /api/project/<name>` |
| State | `GET/PUT /api/project/<name>/state` |
| Chapters | List · Read · Update · Delete |
| Generation | Auto · Manual · Interactive manual session · SSE stream · Cancel |
| Combine | Start · SSE progress · Download artifacts |

Notable SSE endpoints:
- `GET /api/project/<name>/generate/stream`
- `GET /api/project/<name>/combine/stream`

## Project Data Layout

Each project lives under `projects/<name>/` (gitignored):

```text
projects/<name>/
├── state.json                    # Authoritative story state
├── state_history.jsonl           # Full state change history
├── chapters/
│   └── chapter_NNN.md
├── logs/
│   ├── chapter_NNN.json
│   └── chapter_NNN_trace.jsonl
├── vector_index/                 # FAISS semantic memory
├── chapter_NNN_wip.json          # In-progress checkpoints
├── combined_original.md          # Raw combined story
├── combined_polished.md          # Gemini-polished story
└── story_analysis.md             # Gemini story analysis
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `GGUF model file not found` | Set `LLAMA_MODEL_PATH` or place model in `LLAMA_MODELS_DIR` |
| Groq errors | Check internet, `GROQ_API_KEY`, and the model's availability in Groq Console |
| Groq rate limit | Check the model's RPM, RPD, TPM and TPD limits in Groq Console; set `GROQ_TPM_LIMIT` accordingly. Keys in one organization share capacity. Daily exhaustion requires waiting for reset or increasing the plan limit. |
| Gemini combine fails | Set `GEMINI_API_KEY` |
| Port 5000 in use | Run `./start.sh` (auto-kills existing) or change `FLASK_PORT` |
| Slow local inference | Lower `LLAMA_N_GPU_LAYERS`, reduce batch/context size, or use smaller model |
| Semantic memory offline | Set `EMBEDDING_LOCAL_FILES_ONLY=false` for a first-run model download |

## License

MIT


## Scene image prompts

Completed automatic chapters, finalized manual chapters, and polished/whole stories
now produce up to three visual highlights using the configured text model. Open
**Reader** or a saved polished story to find **Scene image prompts** above the prose.
Copy one prompt, copy all, download a text file, or generate/regenerate prompts
for existing stories. Attach the named character references in your external image
tool. Story Teller generates prompt text only; character likeness depends on that
tool's reference support. Stories in an adult genre (erotica, adult, smut,
explicit, nsfw), and any scene whose prose itself describes a sex scene, are
depicted as written, matching the prose writer. Other stories keep non-explicit
adaptations. A minor or an uncertain age is always depicted nonsexually.

Prompt generation uses additional language-model tokens and completes before the
completion notification. Failures keep the story saved and offer a retry. Results
are cached by final prose under the project's `image_prompts/` directory; edited
prose requires new prompts, and renamed saved versions reuse matching results.
Very long stories use beginning, middle, and end excerpts for highlight selection.

## Whole-story photographic page prompts

Open a project and choose **Page prompts**, then **Generate whole story prompts**.
This separate pass adapts every saved chapter, scene by scene, into sequential
comic pages made of cinematic photographs with realistic people. Choose color or
black-and-white photography, reading order, page shape and approximate panel count.
Use **Manga → Cast sheet** to add the character reference images shared by this view.

The **Prompt model** control can use the selected story model or the saved Groq
connection for this project's page prompts. Groq selection is saved per project;
the story writer keeps its own model selection. Progress shows model preparation,
scene generation, validation and saving. Missing local model weights produce an
actionable error, and stopping during model loading cancels the wait. Status
refreshes preserve the visible page content and retry interrupted connections.

This pass makes a non-explicit visual adaptation while preserving the source's
narrative and relationship development. A brief scene-level visual plan selects
source-supported panels individually: visible interactions, expressions, meaningful
hand gestures, setting details, transitions, or an aftermath already in the story.
There is no fixed panel sequence or default blanket, curtain or conversation.
Explicit physical activity is elided, rather than reenacted behind framing or objects.

Each panel records its narrative beat and camera focus. A character's visible region
can be a face, hands, upper body or full figure. Face and hand shots do not require
outfits or bedding, and hidden clothing is omitted from the image prompt. Known
wardrobe remains in continuity metadata for later wider views. Body-inclusive shots
use the actual visible setup; an unsuitable shot is reframed instead of being
supplied with invented covering. Bedding remains an option only when the source
and composition support it. Timing, locations and later conversations are not
invented to fill a transition. Age and coercion safeguards continue to apply.

Source-reviewed wardrobe plans live in `story_pages/wardrobe_plan.json`. Each rule
is bound to the source scene's SHA-256 and a wardrobe episode. Continuing action
retains exact garments, colors and layers across rooms and camera changes. A
verified dressing action or time change can start a different look; garments worn,
removed, carried and tied at the waist are distinct states. Hidden outfits remain
metadata and do not appear in face or hand prompts. When the prose leaves colors
unspecified, a chosen visual design is recorded separately from source facts.
The same rules drive saved scene data, panel text, exports and the next scene's
ending-state context. Source edits invalidate matching reviewed rules; they never
rewrite the story or cast sheet. The audit and original prompt backups remain in
the project's `story_pages/` folder.

Choose **Generate image** on a saved page to render it directly through your image
MCP. **Generate missing page images** renders the saved pages in sequence and reuses
images whose prompts, reference pixels and image settings have not changed. The
image model and quality are separate from the story/prompt model. Existing partial
prompt runs can be rendered after their prompt generation is stopped. Finished
pages have a preview and download link; **Regenerate image** explicitly makes a new
version. **Stop after current image** keeps the result in flight and stops before
dispatching another page. Failed pages keep their previous images and can be retried.

The app uses the existing `imgharness` stdio MCP configuration in
`$CODEX_HOME/config.toml` (normally `~/.codex/config.toml`), or the server-side
`IMGHARNESS_MCP_COMMAND` override. It initializes a real MCP session and calls
`edit_image` with available identity references, or `generate_image` when none are
available. Credentials stay in the MCP's own configuration. No image key needs to
be entered into the browser. Provider requests occur only after a render action;
viewing or polling pages does not generate images.

Story Teller sends `moderation: "low"` by default for image generation and edits,
including inserted pages and character references. This selects the image API's
less restrictive filtering mode; the service's content restrictions still apply.
Changing this request default does not regenerate saved images.

The separate **Local manga** project tab uses Groq to storyboard the original
saved chapters and ComfyUI's Qwen Image 2.1 to render character-reference images
locally. It has its own chapter range, settings, progress, storyboards and image
history under `projects/<project>/local_manga/`; it does not consume the Page
prompts adaptation. The planner retains source names, scene order and wardrobe
continuity, with non-explicit visible staging. Character references define
identity; the storyboard defines the current clothing and composition.

Choose **Realistic** or **Cartoon** with the **Art style** selector. Realistic
creates photographic panels; Cartoon creates drawn manga panels with line art
and cel shading. Generate and Remake use the selected style. Continue uses the
saved run's style. Changing the style reuses the scene plans and keeps earlier
image versions available.

Scene clothing follows explicit story outfits and manual storyboard choices.
When clothing is unspecified, Local manga saves concrete garments and colours
for that scene instead of leaving a vague dress code for Qwen to interpret from
the identity images. These costume choices do not change the story or cast.
Older pages with vague outfit instructions show **Needs new image**; Continue
or Remake applies the concrete scene outfit while preserving the earlier art.

Groq chooses each page's panel count and layout from the scene's action, dialogue
and pacing. Brief moments can use a single panel, while longer sequences can span
more panels or pages. There is no fixed panel-count setting.

Choose the Groq model and chapter range, then select **Generate selected chapters**.
If the local ComfyUI server is offline, Local manga starts it automatically using
`COMFYUI_LAUNCHER` and shows **Starting local renderer…** before checking its Qwen
models and planning pages. Continue and Remake start it the same way when needed.
Viewing the tab does not launch ComfyUI. Sampling runs on the local GPU. **Pause after
current page** saves the page in flight and keeps the scene plan and position.
**Continue from saved progress** uses the saved run's settings and unfinished work,
including storyboard edits. Closing or restarting the app leaves that work paused.

Each page offers **Edit storyboard**, **Remake image** and **Remake scene**. The
editor can add, remove or reorder panels and change their visible details and
dialogue. Saving does not start a Groq or Qwen request. Dialogue changes can reuse
saved artwork for new lettering; visual changes mark the image for a remake.
Remake image renders the current storyboard again in Qwen. Remake scene asks Groq
to plan that source scene again and renders its new pages. Previous image versions
and superseded page layouts remain available for review. Edits are revision-checked
so an older editor cannot overwrite newer work. None of these actions rewrites the
story chapters or character canon.

Completed pages can be previewed or downloaded. Viewing this section never starts
a model or render request. Its work appears as **Local manga** in Activity.

Open **Manga pages** in a project's workspace to browse finished pages or read
them in order with previous/next controls and arrow keys. Completed Page prompts
images, Local manga pages and lettered Manga pages are collected automatically in
`projects/<project>/manga_pages/`, with their original render files kept.
You can also save PNG, JPEG or WebP page images directly in that folder, or use
**Add page** to upload one in the studio.

Existing libraries and dropped-in images use label order: `123`, `123_a`, `123_b`,
`124`. **Insert after this page** saves an exact reading position, including
between previously inserted pages, while keeping every existing label. **Add page**
in the reader starts at the current page; in the library it starts after the final
page. The **Insert after page** selector and **Between pages …** summary show the
chosen position for both uploads and generation. Changing the new page's label
does not move that position or change its story context. **Rename page** changes
the label while preserving an explicitly saved position. Labels must be a positive
number with an optional underscore and letters; duplicate labels are rejected.

In **Insert after this page** or **Add page**, choose **Generate with Image Harness**
to create the new page directly. Optionally describe what happens on the page and
choose the image model and quality. The app supplies preceding page artwork,
available source page prompts and character references for continuity, and uses
the immediately following page as a narrative boundary when available. Context
always ends at the selected preceding page. A later generated page or a larger new
label never selects the end of the story. If the selected gap changes before the
request is sent, it is rejected before contacting the image service. Leaving the description
empty asks for a natural continuation. Progress stays visible while the page is
rendering; the finished image is saved at the chosen label and opens in the reader.
Existing pages keep their labels and images. Failed requests keep your instructions
for retry, and interrupted image jobs stay paused after a server restart.

Image-service failures show a specific reason when available: invalid credentials,
access or usage limits, a rejected parameter, provider downtime, or a declined
page. Safe HTTP status, error code, parameter and request ID are preserved through
the MCP and in the saved insertion run. Provider response bodies and credentials
are excluded from these diagnostics. A failed render keeps the selected gap and
all previously saved images.

On the local 6 GB RTX 4050, Local manga automatically uses the verified launch
profile `comfyui --enable-dynamic-vram`. This streams the native text encoder through the
GPU instead of forcing the full encoder onto the CPU. The existing launcher
defaults remain available for other workflows. Running Python/browser test
servers alongside model loading can exhaust RAM; finish those checks before a
live render.

References come from the cast sheet first, then from the project's
`story_pages/charecters/` (or `characters/`) folder. Common filenames such as
`sheikh_rashid.png` and `assistant.png` map to their cast names. Age-specific images
such as `sara_4.png` and `sara_18.png` are selected only when the page explicitly
identifies the corresponding age; otherwise the page reports the unresolved
reference. Before rendering a page, missing character images are created through
the same image MCP and then attached in the correct order. A saved description
keeps each design stable: neutral supported story attributes and creative visual
choices are recorded separately in `story_pages/charecters/characters.json`.
Descriptions are saved before the image request, and the resulting reference PNGs
are kept in that folder's `generated/` directory. These render-only designs never
rewrite story canon or invalidate saved story adaptations.

The **Character references** library shows each saved description and marks images
as **Provided reference** or **Auto-generated**. A generated reference is reused
on every later page and after app restarts. Existing user images take precedence
and are preserved. Character-age variants remain separate; the source scene's
explicit age can select a variant when a prompt omits it. Unresolved age variants
are reported instead of silently replacing a child with an adult.

Reference generation runs only as part of an explicit render action. Viewing the
library does not generate images. Progress names the character being created, and
Stop saves the current reference before submitting another image. If a required
reference fails, its description is kept and the page is not rendered with an
unattached random identity. The same failed character request is not retried for
every page in the batch; a new user-started job can retry it. Reference costumes
and backgrounds do not replace the visible scene setup.

Image progress, input snapshots, reference snapshots and versioned PNGs live under
`projects/<name>/story_pages/images/`. Results survive app restarts, and Activity
shows each page being rendered, saved or failed. Page-specific failures allow the
batch to continue; a broken MCP connection or credential problem stops new dispatches.
There are no automatic paid retries. Each requested page is dispatched at most once
per run. You can also copy prompts or download the available text, JSON and ZIP
exports to use an image generator manually.

**Stop after current scene** saves completed work. **Resume page prompts** reuses
saved scene adaptations after a stop, failure or app restart. Progress and scene
caches live in `projects/<name>/story_pages/`. Story or cast edits mark old results
out of date; update the prompts before copying or exporting them. Source chapters,
character facts and the original manga storyboards stay unchanged. Exports contain
adapted scene data and prompts, without original source prose or unrestricted cast
notes. Incomplete storyboard fields are repaired before asking the model to rewrite.
If a full rewrite still fails validation, the pass requests a smaller source-matched
sequence, or retains a whole validated frame from an adapted draft. It never invents
an unrelated placeholder. The activity view shows repairs, simplification and
automatic retries; simplified pages are marked in the page list. Adaptation failures
and temporary provider outages retry automatically with a short increasing delay,
and Stop cancels that wait. Configuration, authentication and storage errors remain
actionable failures. Empty chapters are reported and skipped; every chapter with
story text is still processed.

The chapter selector lists every source chapter, including those without pages
yet. **Chapter coverage** shows completed, in-progress, pending and empty chapters
with their source-scene and page counts. Choosing a pending chapter explains its
state. Resume keeps the validated saved prefix visible while restoring continuity;
it does not reset counts or temporarily remove saved page text files. Both `.md`
and `.txt` source chapters are supported, with `.md` preferred for duplicate chapter
numbers. Chapters added during a run keep the result pending/out of date until
they are adapted.

When `STORY_AUTO_RESUME=true` (the default in `start.sh`), interrupted **running
text-prompt** jobs resume automatically after a server restart. An explicit Stop
remains paused. Per-project process locks prevent duplicate text workers. Image
jobs are not automatically restarted because an interrupted image request may
already have been charged.

Source identity bindings keep named actors separate from narration and people
who are only mentioned. A reviewed `story_pages/identity_map.json` can bind the
story's point of view, scoped roles and exact scene participants. Pronouns such as
`Him` never become global character aliases, and names are not fuzzily matched.
Names absent from the state cast can be included when a reviewed name actually
occurs in the source, or a supplied named reference verifies it. These are
render-only entries, not guessed additions to story canon. Unapproved actors and
speakers trigger a rewrite before prompts are saved. Identity-map changes are
part of cache freshness, and source-hashed scene bindings stop applying when
their source scene changes.

The final copyable prompts are saved automatically in that project folder after
each completed scene and when generation finishes, stops or fails:

- `story_pages/page_prompts.txt` — all available prompts with reference-image mappings.
- `story_pages/page_prompts.json` — the same page data, progress, warnings and freshness status shown in the studio.
- `story_pages/pages/page_0001.txt`, `page_0002.txt`, … — one prompt per page.

Every page prompt includes a scene setup: continuation/new-scene status, the area,
time context when known, and frame-appropriate visible appearance, expressions,
positions and actions. Clothing is described only where it is visible. Continued pages restate the concrete details so they can be
used independently. The next scene receives the previous scene's final visible
outfits, positions and actions. New model outputs explicitly identify scene
transitions; older cached scenes retain their known details without guessing an
unrecorded transition. Clothing changes shown in a panel carry forward on later
pages of that scene. Refreshing saved prompts updates this context without changing
chapters or character identity facts.

Each file is replaced atomically. Partial runs keep the pages completed so far;
resuming expands the saved files. Opening Page prompts or exporting refreshes the
saved copies after cast/reference changes and creates them for older cached runs,
without another model call. Out-of-date copies include a freshness warning until
the story is adapted again. `run.json` and `scenes/` remain the resumable scene data.

**Clear all saved prompts** removes the saved page prompts, resumable run and cached
scene adaptations so the next generation starts fresh. It keeps your chapters,
character references, saved page images, manga files, selected page-prompt settings and unrelated
files. Stop active project work before clearing. The API is
`DELETE /api/project/<name>/page-prompts`; it returns the empty idle state with
`has_saved_data: false`. Clearing does not regenerate files on the next view.

## System activity

**System activity** in the main navigation and **Activity** inside a project now
show the same system-wide feed. It includes story-generation steps, page prompts,
manga storyboards and batch progress, image renders, model calls and retries,
vision, premise/polish work, memory operations, API requests, warnings and errors.
Background work keeps reporting even when its original view is closed.

The view shows running operations and their last reported step, with source,
project, level and text filters. Event details include error tracebacks and useful
model/progress metadata. Live updates can be paused; older history can be paged
through and the latest 5,000 matching events downloaded as JSON. Diagnostic files
show the latest 400 lines of application, model, error, ComfyUI or llama-server
output, including output written before the structured feed was installed.

Structured history is stored in `logs/activity.sqlite3` (ignored by Git), with the
latest 100,000 events retained. `STORY_ACTIVITY_DB` can select another location.
Known credential formats and secret fields are redacted before events are stored
or diagnostic text is returned. Request bodies and generated token streams are not
recorded. Browser refreshes preserve history; jobs whose application process exited
are marked interrupted instead of remaining active. External render records remain
observable across web-process restarts. ComfyUI and llama-server file lines use
collection time in the event feed; their original output is preserved in details
and the diagnostic viewer. Processes started without those log files can still
report their application-level model/render events.
