"""Separate whole-story photographic prompt adaptation, with no image API calls."""
import json
import os

from flask import Response, jsonify, request

import config
from pipeline import story_pages
from pipeline.orchestrator import normalize_project_name


def register(app, server):
    def directory(name):
        path = os.path.join(config.PROJECTS_DIR, normalize_project_name(name))
        return path if os.path.isdir(path) else None

    @app.route("/api/project/<name>/page-prompts", methods=["GET", "POST"])
    def page_prompts(name):
        name = normalize_project_name(name)
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if request.method == "GET":
            return jsonify(story_pages.payload(project_dir))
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
        key = (name, "page-prompts")

        def finished():
            with server._generation_lock:
                server._prompt_jobs.discard(key)

        def model_factory():
            pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
            return pipeline.cloud_model if pipeline._cloud_available else pipeline.local_model

        with server._generation_lock:
            if server._project_busy(name):
                return jsonify({"error": "Project is busy. Retry when generation finishes."}), 409
            server._prompt_jobs.add(key)
            try:
                story_pages.start(project_dir, model_factory, options, finished)
            except ValueError as exc:
                server._prompt_jobs.discard(key)
                return jsonify({"error": str(exc)}), 400
            except Exception:
                server._prompt_jobs.discard(key)
                raise
        return jsonify(story_pages.payload(project_dir)), 202

    @app.route("/api/project/<name>/page-prompts/export", methods=["GET"])
    def page_prompts_export(name):
        project_dir = directory(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        data = story_pages.payload(project_dir)
        if not data["pages"]:
            return jsonify({"error": "Generate page prompts first."}), 404
        if data["stale"]:
            return jsonify({"error": "The story or cast changed. Resume generation before exporting."}), 409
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
