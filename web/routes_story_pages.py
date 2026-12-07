"""Photographic page prompts and image rendering through the configured MCP."""
import json
import os

from flask import Response, jsonify, request, send_file

import config
from pipeline import story_pages, story_page_images
from pipeline.orchestrator import normalize_project_name


class PagePromptBusyError(ValueError):
    """The shared project lock is owned by another operation."""


def start_page_prompts(server, name, project_dir, options=None, recover=False):
    """Launch text adaptation identically from HTTP or durable startup recovery."""
    name = normalize_project_name(name)
    options = story_pages.settings(options if options is not None else story_pages.status(project_dir).get("settings"))
    key = (name, "page-prompts")

    def finished():
        with server._generation_lock:
            server._prompt_jobs.discard(key)

    def model_factory():
        if options.get("model_backend") == "groq":
            return server.GroqModel(model=options.get("groq_model") or config.GROQ_MODEL)
        pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
        return pipeline.cloud_model if pipeline._cloud_available else pipeline.local_model

    with server._generation_lock:
        if server._project_busy(name):
            raise PagePromptBusyError("Project is busy. Retry when generation finishes.")
        server._prompt_jobs.add(key)
        try:
            return story_pages.start(project_dir, model_factory, options, finished, recover=recover)
        except Exception:
            server._prompt_jobs.discard(key)
            raise


def register(app, server):
    def directory(name):
        path = os.path.join(config.PROJECTS_DIR, normalize_project_name(name))
        return path if os.path.isdir(path) else None

    @app.route("/api/project/<name>/page-prompts", methods=["GET", "POST", "DELETE"])
    def page_prompts(name):
        name = normalize_project_name(name)
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if request.method == "GET":
            return jsonify(story_pages.payload(project_dir))
        if request.method == "DELETE":
            with server._generation_lock:
                if server._project_busy(name):
                    return jsonify({"error": "Project is busy. Stop active work and wait for it to finish before clearing page prompts."}), 409
                try:
                    return jsonify(story_pages.clear(project_dir))
                except story_pages.StoragePathError as exc:
                    return jsonify({"error": str(exc)}), 400
                except ValueError as exc:
                    return jsonify({"error": str(exc)}), 409
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Send a JSON object with action start or stop."}), 400
        if data.get("action") == "stop":
            story_pages.stop(project_dir)
            return jsonify(story_pages.payload(project_dir))
        if data.get("action", "start") != "start":
            return jsonify({"error": "action must be start or stop"}), 400
        options = data.get("settings")
        if options is not None and not isinstance(options, dict):
            return jsonify({"error": "settings must be a JSON object"}), 400
        try:
            start_page_prompts(server, name, project_dir, options)
        except PagePromptBusyError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(story_pages.payload(project_dir)), 202

    @app.route("/api/project/<name>/page-prompts/images", methods=["GET", "POST"])
    def page_images(name):
        name = normalize_project_name(name)
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if request.method == "GET":
            return jsonify(story_page_images.status(project_dir))
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Send a JSON object with action start or stop."}), 400
        if data.get("action") == "stop":
            return jsonify(story_page_images.stop(project_dir))
        if data.get("action", "start") != "start":
            return jsonify({"error": "action must be start or stop"}), 400
        if data.get("settings") is not None and not isinstance(data["settings"], dict):
            return jsonify({"error": "settings must be a JSON object"}), 400
        if not isinstance(data.get("force", False), bool):
            return jsonify({"error": "force must be true or false"}), 400
        key = (name, "page-images")

        def finished():
            with server._generation_lock:
                server._prompt_jobs.discard(key)

        with server._generation_lock:
            if server._project_busy(name):
                return jsonify({"error": "Project is busy. Finish or stop its current work before rendering page images."}), 409
            server._prompt_jobs.add(key)
            try:
                story_page_images.start(project_dir, pages=data.get("pages"), options=data.get("settings"),
                                        force=data.get("force", False), finished=finished)
            except ValueError as exc:
                server._prompt_jobs.discard(key)
                return jsonify({"error": str(exc)}), 400
            except Exception:
                server._prompt_jobs.discard(key)
                raise
        return jsonify(story_page_images.status(project_dir)), 202

    @app.get("/api/project/<name>/page-prompts/images/<int:number>")
    def page_image(name, number):
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        path = story_page_images.image_path(project_dir, number)
        if not path:
            return jsonify({"error": "No saved image for this page"}), 404
        return send_file(path, mimetype="image/png", max_age=0,
                         as_attachment=request.args.get("download") == "1", download_name=f"page_{number:04d}.png")

    @app.get("/api/project/<name>/page-prompts/characters")
    def page_characters(name):
        from pipeline import story_page_characters
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        try:
            pages = story_pages.payload(project_dir).get("pages", [])
            characters = story_page_characters.list_characters(project_dir, pages)
            return jsonify({"characters": characters})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/project/<name>/page-prompts/characters/<profile_id>/image")
    def page_character_image(name, profile_id):
        from pipeline import story_page_characters
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        path = story_page_characters.image_path(project_dir, profile_id)
        if not path:
            return jsonify({"error": "No saved reference for this character"}), 404
        return send_file(path, max_age=0, as_attachment=request.args.get("download") == "1")

    @app.route("/api/project/<name>/page-prompts/export", methods=["GET"])
    def page_prompts_export(name):
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        data = story_pages.payload(project_dir)
        if not data["pages"]:
            return jsonify({"error": "Generate page prompts first."}), 404
        if data["stale"]:
            return jsonify({"error": "The story, cast or prompt-planning rules changed. Update page prompts before exporting."}), 409
        fmt = request.args.get("format", "text")
        if fmt == "text":
            body, mime, extension = story_pages.export_text(data), "text/plain; charset=utf-8", "txt"
        elif fmt == "json":
            body, mime, extension = json.dumps(data, ensure_ascii=False, indent=2), "application/json", "json"
        elif fmt == "zip":
            body, mime, extension = story_pages.export_zip(project_dir, data), "application/zip", "zip"
        else:
            return jsonify({"error": "format must be text, json or zip"}), 400
        filename = f"{normalize_project_name(name)}_page_prompts.{extension}"
        return Response(body, content_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
