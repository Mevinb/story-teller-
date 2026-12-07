# Story Teller — agent notes

## Verify changes
```bash
source venv/bin/activate
python -m pytest -q -p no:cacheprovider          # full suite (~60s)
python -m pyflakes app.py config.py web agents pipeline models memory vision storyteller_mcp.py mcp_studio | grep -v "imported but unused"
bash -n start.sh scripts/run_llama_server.sh && bash -c 'set -a; source .env'   # .env must stay bash-sourceable
cd frontend && pnpm typecheck && pnpm format:check
cd frontend && pnpm test                          # Playwright; fixture server on :5017
```
If Playwright reports a missing `chromium_headless_shell-<N>`, run
`pnpm --dir frontend exec playwright install chromium`.

## Layout
- `app.py`: module-level state + helpers, `create_app()`. Routes live in
  `web/routes_*.py` as `register(app, server)`; they read shared state through
  `server.<name>` (the `app` module) so tests can patch `app.*`.
- `web/env_store.py`: the only writer of `.env` (shell-safe quoting, 0600, atomic).
- `pipeline/orchestrator.py`: `PipelineOrchestrator` composed of mixins in
  `pipeline/{text_sanitize,persistence,premise_guard,character_guard,manual_mode}.py`;
  shared constants in `pipeline/orchestrator_shared.py`.
- Manga prompts: `pipeline/manga.py` (cast sheet + reference images, style,
  scene split on `* * *`, per-scene LLM storyboard + validation, cache in
  `projects/<p>/manga/`), `pipeline/manga_render.py` (deterministic prompt
  rendering; no LLM), routes in `web/routes_manga.py`, UI in
  `frontend/src/views/Manga.tsx`. Identity (face/body) comes only from the
  user's reference image/cast sheet; the storyboard picks clothing and poses.
  Chapter saves also write `logs/chapter_NNN_scenes.json` (planner notes).
  Adult content follows the story genre (`state.json` `metadata.genre`, same
  words as the prose writer: erotic/erotica/adult/smut/explicit/nsfw) or a scene
  whose prose itself describes a sex scene. `manga.read_style` attaches the
  genre and it is never saved into `style.json`. Other stories keep the
  non-explicit adaptation. A minor or an uncertain age anywhere on a page forces
  a nonsexual depiction regardless of genre.
- ComfyUI renders: `pipeline/manga_comfy.py` builds API-format workflows for
  two engines (`style.comfy.engine`): NoobAI-XL from core nodes (per-character
  LoRAs from the cast sheet) or Qwen Image 2.1 (`TextEncodeQwenImage21` with
  cast reference images as `images.image_N` / `<imageN>`; `.gguf` unets use
  ComfyUI-GGUF's `UnetLoaderGGUF`; references are uploaded via `/upload/image`
  as `storyteller-<project>-<file>`). Pages are composited with `EmptyImage` +
  `ImageCompositeMasked`; render jobs live in `projects/<p>/manga/renders/`.
  `pipeline/comfy_client.py` talks to `COMFYUI_URL` (default
  `http://127.0.0.1:8188`). Local ComfyUI launcher:
  `~/.local/bin/comfyui --port 8188` (models under `~/Data/ComfyUI`).
- Qwen Image 2.1 on the local RTX 4050 (6 GB): ~4-6 s/step, ~2.5 min per panel,
  ~10 min per page; transient OOMs happen (re-render usually succeeds). Qwen treats
  `<image1>` as the image being edited, so prompts must say "new illustration",
  name each outfit next to its slot, and avoid >2.3:1 panels (it pads them with
  blank wall). Debug one panel at the front of the queue with
  `POST /prompt {"prompt": ..., "front": true}`.
- Panel edits (`manga.edit`: update/insert/delete/move/reroll) rewrite the
  cached storyboard in place; a panel `seed` is only set by reroll. Render
  freshness (`source_hash`) ignores dialogue, so lettering edits never stale
  renders.
- Lettering: `pipeline/manga_letter.py` (Pillow) assembles a page from the best
  panel/page renders and draws balloons; line `pos` is the balloon centre as
  panel fractions. Built pages: `renders/<digest>_pNN_lettered.png` plus
  `<digest>.lettered.json` (bubble boxes for the drag editor).
- MCP server: `storyteller_mcp.py` (13 core authoring tools on
  `pipeline/agent_authoring.py`) + `mcp_studio/` (28 studio-feature tools, one per
  area with an `action` argument). `mcp_studio/local.py` = model-free ops on storage
  (same pipeline functions as the routes, `project_guard` where the studio claims a
  project); `mcp_studio/studio.py` = HTTP client for the running studio (models,
  background jobs, SSE event reads, `start.sh` launcher); `mcp_studio/host.py` =
  prepare/save so the host agent's model storyboards manga / writes scene prompts
  (uses `manga.storyboard_request`, `image_prompts.request`/`highlights_from` and a
  replay model). Importing `storyteller_mcp` must not import `config`/`models`
  (test enforced): keep app imports lazy inside tool calls. Tool count is asserted
  in `test_storyteller_standalone.py` and `test_storyteller_mcp_studio.py`.
  Combine & Polish version files live in `pipeline/story_versions.py` (routes + MCP).
  Every harness (Claude Code/Desktop, Codex, Cursor, Windsurf, VS Code, Copilot CLI,
  Gemini, Antigravity, Cline, OpenCode, Devin) launches `start_mcp.sh`; list in
  `docs/MCP.md`. Smoke-test MCP changes on a copy (`--projects-dir /tmp/...`), never
  the real `projects/`; set `STORY_ACTIVITY_DB` to a temp file outside pytest.
- `models/llm.py`: llama-server preferred (cached health probe); in-process
  fallback only when the server is unreachable before the first token.
- Server: the :8080 process is a router (`--models-dir ~/Models` +
  `~/.config/llamacpp/models.ini`, models-max 1). Router requests REQUIRE a
  `model` field — `_server_payload` sends `self.model` minus `.gguf`, which must
  equal the ini preset name. Writer model: `Qwen3.5-9B-Q4_K_M` (preset
  n-gpu-layers 30, `reasoning = off` — the thinking trace must stay off or it
  leaks into prose; 999 ngl OOMs the 6 GB card).

## Conventions
- Frontend package manager is pnpm (`frontend/pnpm-lock.yaml`).
- Never persist guessed character facts from prompt builders.
