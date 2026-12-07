"""Browse finished pages and explicitly generate new pages through Image Harness."""
from pathlib import Path

from flask import jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

import config
from pipeline import manga_library
from pipeline.orchestrator import normalize_project_name


def register(app, server):
    def directory(name):
        root = Path(config.PROJECTS_DIR).resolve()
        path = root / normalize_project_name(name)
        if path.is_symlink() or not path.is_dir():
            return None
        return path

    def failure(exc):
        if isinstance(exc, manga_library.PageConflictError):
            code = 409
        elif isinstance(exc, FileNotFoundError):
            code = 404
        elif isinstance(exc, RequestEntityTooLarge):
            return jsonify({"error": "Page images must be smaller than 50 MB."}), 413
        else:
            code = 400
        return jsonify({"error": str(exc)}), code

    @app.route("/api/project/<name>/manga-pages/generation", methods=["GET"])
    def manga_page_generation_status(name):
        from pipeline import manga_page_generation
        project_dir = directory(name)
        if project_dir is None:
            return jsonify({"error": "Project not found"}), 404
        try:
            return jsonify(manga_page_generation.status(project_dir))
        except (ValueError, OSError) as exc:
            return failure(exc)

    @app.route("/api/project/<name>/manga-pages/generate", methods=["POST"])
    def manga_page_generate(name):
        from pipeline import manga_page_generation
        project_dir = directory(name)
        if project_dir is None:
            return jsonify({"error": "Project not found"}), 404
        request.max_content_length = 64 * 1024
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) - {"label", "after", "before", "prompt", "options"}:
            return jsonify({"error": "Send a JSON object with label, after, optional before, prompt and image options."}), 400
        key = (normalize_project_name(name), "manga-page-generation")
        if server is not None:
            with server._generation_lock:
                if server._project_busy(key[0]):
                    return jsonify({"error": "Project is busy. Wait for its current work to finish before generating a page."}), 409
                server._prompt_jobs.add(key)

        def finished():
            if server is not None:
                with server._generation_lock:
                    server._prompt_jobs.discard(key)

        try:
            state = manga_page_generation.start(project_dir, data.get("label"), after=data.get("after"),
                                                prompt=data.get("prompt", ""), options=data.get("options"), finished=finished,
                                                **({"before": data["before"]} if "before" in data else {}))
            return jsonify(state), 202
        except (ValueError, OSError) as exc:
            finished()
            return failure(exc)
        except Exception:
            finished()
            raise

    @app.route("/api/project/<name>/manga-pages", methods=["GET", "POST"])
    def manga_page_library(name):
        project_dir = directory(name)
        if project_dir is None:
            return jsonify({"error": "Project not found"}), 404
        try:
            if request.method == "GET":
                return jsonify(manga_library.payload(project_dir))
            request.max_content_length = manga_library.MAX_IMAGE_BYTES + 1024 * 1024
            image = request.files.get("image")
            if image is None:
                return jsonify({"error": "Choose a PNG, JPEG or WebP page image."}), 400
            data = image.stream.read(manga_library.MAX_IMAGE_BYTES + 1)
            if len(data) > manga_library.MAX_IMAGE_BYTES:
                return jsonify({"error": "Page images must be smaller than 50 MB."}), 413
            position = {"after": request.form["after"]} if "after" in request.form else {}
            if "before" in request.form:
                position["before"] = request.form["before"] or None
            return jsonify(manga_library.upload(project_dir, request.form.get("label"), data, **position)), 201
        except (ValueError, OSError, RequestEntityTooLarge) as exc:
            return failure(exc)

    @app.route("/api/project/<name>/manga-pages/<label>", methods=["PATCH"])
    def manga_page_label(name, label):
        project_dir = directory(name)
        if project_dir is None:
            return jsonify({"error": "Project not found"}), 404
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Send a JSON object with the new page label."}), 400
        try:
            return jsonify(manga_library.rename(project_dir, label, data.get("label")))
        except (ValueError, OSError) as exc:
            return failure(exc)

    @app.route("/api/project/<name>/manga-pages/<label>/image", methods=["GET"])
    def manga_library_image(name, label):
        project_dir = directory(name)
        if project_dir is None:
            return jsonify({"error": "Project not found"}), 404
        try:
            path = manga_library.image_path(project_dir, label)
            if path is None:
                return jsonify({"error": "Manga page not found"}), 404
            return send_file(path, max_age=0, as_attachment=request.args.get("download") == "1")
        except (ValueError, OSError) as exc:
            return failure(exc)
