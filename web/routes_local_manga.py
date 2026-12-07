"""Separate Groq storyboard -> local Qwen/ComfyUI Manga endpoints."""
import json
from pathlib import Path
import re

from flask import Response, jsonify, request, send_file

import activity
import config
from pipeline import comfy_client
from pipeline.orchestrator import normalize_project_name

_SETTINGS = {"groq_model", "start_chapter", "end_chapter", "steps", "width", "height", "visual_style"}
# Older clients may still send this preference. Scene pacing now determines
# panel counts, so accepting it must never change the planner or render state.
_LEGACY_SETTINGS = {"panels_per_page"}
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,159}")


def _positive_integer(value):
    return type(value) is int and value > 0


def _project(name):
    root = Path(config.PROJECTS_DIR).resolve()
    path = root / normalize_project_name(name)
    if path.is_symlink() or not path.is_dir() or not path.resolve().is_relative_to(root):
        return None
    return str(path)


def _image(project_dir, value):
    """Serving is confined to generated local-Manga PNGs without following links."""
    if not isinstance(value, (str, Path)):
        return None
    root = Path(project_dir) / "local_manga"
    path = Path(value)
    try:
        relative = path.relative_to(root)
        current = root
        if current.is_symlink():
            return None
        for part in relative.parts:
            current /= part
            if part in ("..", ".") or current.is_symlink():
                return None
        if path.suffix.lower() != ".png" or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            return None
        with path.open("rb") as handle:
            return path if handle.read(8) == b"\x89PNG\r\n\x1a\n" else None
    except (OSError, ValueError):
        return None


def register(app, server):
    from pipeline import local_manga

    def failed(exc):
        conflict = getattr(local_manga, "RevisionConflictError", None)
        code = 409 if conflict and isinstance(exc, conflict) else 400
        return jsonify({"error": str(exc)}), code

    def busy():
        return jsonify({"error": "Project is busy. Pause its current work and wait for the current page to finish before changing Local manga."}), 409

    def claim(name):
        key = (name, "local-manga")
        with server._generation_lock:
            if server._project_busy(name):
                return None
            server._prompt_jobs.add(key)

        def finished():
            with server._generation_lock:
                server._prompt_jobs.discard(key)
        return finished

    @app.route("/api/project/<name>/local-manga", methods=["GET", "POST"])
    def local_manga_overview(name):
        name = normalize_project_name(name)
        project_dir = _project(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if request.method == "GET":
            return jsonify(local_manga.status(project_dir, client=comfy_client))
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Send a JSON object with a Local manga action."}), 400
        action = data.get("action", "start")
        if not isinstance(action, str) or action not in ("start", "pause", "stop", "continue", "remake"):
            return jsonify({"error": "action must be start, pause, continue or remake (stop is also supported)."}), 400
        allowed = {"action", "settings"} if action == "start" else {"action", "scope", "page", "chapter", "scene", "settings"} if action == "remake" else {"action"}
        if set(data) - allowed:
            return jsonify({"error": "This Local manga action contains unsupported fields. Continue uses the saved settings."}), 400
        if action in ("stop", "pause"):
            key = (name, "local-manga")
            with server._generation_lock:
                if server._project_busy(name) and key not in server._prompt_jobs:
                    return busy()
                temporary_claim = key not in server._prompt_jobs
                if temporary_claim:
                    server._prompt_jobs.add(key)
            try:
                callback = local_manga.pause if action == "pause" else local_manga.stop
                callback(project_dir, client=comfy_client)
                state = local_manga.status(project_dir, client=comfy_client)
            except ValueError as exc:
                return failed(exc)
            finally:
                if temporary_claim:
                    with server._generation_lock:
                        server._prompt_jobs.discard(key)
            return jsonify(state)
        requested = data.get("settings")
        if requested is not None and not isinstance(requested, dict):
            return jsonify({"error": "settings must be a JSON object"}), 400
        if requested and set(requested) - (_SETTINGS | _LEGACY_SETTINGS):
            return jsonify({"error": "Choose only the supported Local Manga settings."}), 400
        if action == "remake" and requested and set(requested) - {"visual_style"}:
            return jsonify({"error": "A remake can change only its Cartoon or Realistic art style."}), 400
        if requested and "visual_style" in requested and requested["visual_style"] not in ("realistic", "cartoon"):
            return jsonify({"error": "Choose Cartoon or Realistic for the Local manga art style."}), 400
        if requested and "groq_model" in requested and (not isinstance(requested["groq_model"], str) or not _MODEL.fullmatch(requested["groq_model"])):
            return jsonify({"error": "Choose a valid Groq model identifier."}), 400
        saved = local_manga.status(project_dir).get("settings", {})
        options = {key: value for key, value in saved.items() if key in _SETTINGS} if isinstance(saved, dict) else {}
        options.update({key: value for key, value in (requested or {}).items() if key in _SETTINGS})
        selected = options.get("groq_model") or config.GROQ_MODEL
        if not isinstance(selected, str) or not _MODEL.fullmatch(selected):
            return jsonify({"error": "Choose a valid Groq model identifier."}), 400
        options["groq_model"] = selected
        def model_factory():
            return server.GroqModel(model=selected)

        scope = data.get("scope")
        remake_args = {}
        if action == "remake":
            if scope == "page":
                if set(data) - {"action", "scope", "page", "settings"} or not _positive_integer(data.get("page")):
                    return jsonify({"error": "Remaking an image requires its positive integer page number."}), 400
                remake_args = {"scope": scope, "page": data["page"]}
            elif scope == "scene":
                if set(data) - {"action", "scope", "chapter", "scene", "settings"} or not all(_positive_integer(data.get(key)) for key in ("chapter", "scene")):
                    return jsonify({"error": "Remaking a scene requires positive integer chapter and scene numbers."}), 400
                remake_args = {"scope": scope, "chapter": data["chapter"], "scene": data["scene"]}
            else:
                return jsonify({"error": "Choose scope page to remake its image, or scene to make a new storyboard."}), 400
            if requested and "visual_style" in requested:
                remake_args["visual_style"] = requested["visual_style"]
        finished = claim(name)
        if finished is None:
            return busy()
        try:
            if action == "continue":
                state = local_manga.continue_run(name, project_dir, model_factory, comfy_client, finished=finished)
            elif action == "remake":
                state = local_manga.remake(name, project_dir, model_factory, comfy_client, **remake_args, finished=finished)
            else:
                state = local_manga.start(name, project_dir, model_factory, comfy_client, options=options, finished=finished)
        except ValueError as exc:
            finished()
            return failed(exc)
        except LookupError as exc:
            finished()
            return jsonify({"error": str(exc)}), 404
        except comfy_client.ComfyError as exc:
            finished()
            return jsonify({"error": activity.redact(exc)[:400]}), 503
        except Exception:
            finished()
            raise
        return jsonify(state), 202

    @app.patch("/api/project/<name>/local-manga/pages/<int:number>")
    def local_manga_edit_page(name, number):
        name = normalize_project_name(name)
        project_dir = _project(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        data = request.get_json(silent=True)
        if not _positive_integer(number) or not isinstance(data, dict) or set(data) != {"revision", "script"}:
            return jsonify({"error": "Send the page's current revision and its edited script."}), 400
        script = data["script"]
        if (not _positive_integer(data["revision"]) or not isinstance(script, dict)
                or set(script) - {"panels", "page_turn_hook"} or not isinstance(script.get("panels"), list)
                or not 1 <= len(script["panels"]) <= 8 or any(not isinstance(panel, dict) for panel in script["panels"])
                or ("page_turn_hook" in script and not isinstance(script["page_turn_hook"], str))):
            return jsonify({"error": "Use a positive integer revision and a script containing one to eight panel objects and an optional page-turn hook."}), 400
        finished = claim(name)
        if finished is None:
            return busy()
        try:
            state = local_manga.edit_page(project_dir, number, data, client=comfy_client)
        except ValueError as exc:
            return failed(exc)
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        finally:
            finished()
        return jsonify(state)

    @app.get("/api/project/<name>/local-manga/images/<int:number>")
    def local_manga_image(name, number):
        project_dir = _project(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if number < 1:
            return jsonify({"error": "Page number must be positive"}), 400
        versions = request.args.getlist("version")
        if versions and (len(versions) != 1 or not re.fullmatch(r"[1-9]\d{0,8}", versions[0])):
            return jsonify({"error": "Image version must be one positive integer identifier."}), 400
        version = int(versions[0]) if versions else None
        path = _image(project_dir, local_manga.image_path(project_dir, number, version=version))
        if path is None:
            return jsonify({"error": "No saved local Manga image for this page"}), 404
        return send_file(path, mimetype="image/png", max_age=0,
                         as_attachment=request.args.get("download") == "1",
                         download_name=f"local_manga_page_{number:04d}" + (f"_v{version}" if version else "") + ".png")

    @app.get("/api/project/<name>/local-manga/export")
    def local_manga_export(name):
        name = normalize_project_name(name)
        project_dir = _project(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        fmt = request.args.get("format", "json")
        if fmt not in ("json", "text"):
            return jsonify({"error": "format must be json or text"}), 400
        data = local_manga.status(project_dir)
        pages = data.get("pages", [])
        if not pages:
            return jsonify({"error": "Generate local Manga storyboards first."}), 404
        if fmt == "json":
            body, mime, extension = json.dumps(data, ensure_ascii=False, indent=2), "application/json", "json"
        else:
            lines = ["Local Qwen Manga", f"Status: {data.get('status', 'idle')}."]
            for page in pages:
                lines.extend([f"=== Page {page['number']} / Chapter {page['chapter']} / Scene {page['scene']} ===",
                              f"Status: {page.get('status', 'queued')}.", str(page.get("prompt", ""))])
            body, mime, extension = "\n\n".join(lines), "text/plain; charset=utf-8", "txt"
        return Response(body, content_type=mime,
                        headers={"Content-Disposition": f'attachment; filename="{name}_local_manga.{extension}"'})
