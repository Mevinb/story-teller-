"""Manga page prompts: cast sheet with reference images, style, storyboards and exports.

Shared state and helpers are read through ``server`` (the ``app`` module) at request
time, so runtime changes and test patches of ``app.*`` keep applying.
"""
import json
import os
import threading
import activity

from flask import Response, jsonify, request, send_file
import config
import logger as sys_logger
from pipeline import comfy_client, manga, manga_batch, manga_comfy, manga_render
from pipeline.orchestrator import normalize_project_name

logger = sys_logger.get_logger("api")


def _project_dir(name):
    path = os.path.join(config.PROJECTS_DIR, normalize_project_name(name))
    return path if os.path.isdir(path) else None


def _chapter_text(project_dir, number):
    try:
        with open(os.path.join(project_dir, "chapters", f"chapter_{number:03d}.md"), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


def chapter_payload(project_dir, text, storyboard, generating):
    rendered = manga_render.render(storyboard, manga.read_cast(project_dir), manga.read_style(project_dir))
    return {
        "status": "generating" if generating else storyboard["status"],
        "error": storyboard.get("error", ""),
        "title": storyboard.get("title", ""),
        "scene_count": len(manga.split_scenes(text)[1]),
        "scenes": [{"index": s.get("index", i), "excerpt": s.get("excerpt", ""), "pages": len(s.get("pages") or [])}
                   for i, s in enumerate(storyboard.get("scenes") or [])],
        **rendered,
    }


def register(app, server):
    @app.route("/api/project/<name>/manga", methods=["GET"])
    def manga_overview(name):
        project_dir = _project_dir(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        style = manga.stored_style(project_dir)
        return jsonify({"cast": list(manga.read_cast(project_dir).values()), "style": style})

    @app.route("/api/project/<name>/manga/style", methods=["PUT"])
    def manga_style(name):
        project_dir = _project_dir(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        saved = manga.save_style(project_dir, request.get_json(silent=True) or {})
        saved.pop("genre", None)
        return jsonify({"style": saved})

    @app.route("/api/project/<name>/manga/cast/<character>", methods=["PUT", "DELETE"])
    def manga_cast_entry(name, character):
        project_dir = _project_dir(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if not manga.valid_name(character):
            return jsonify({"error": "Invalid character name"}), 400
        if request.method == "DELETE":
            manga.delete_cast_entry(project_dir, character)
            return jsonify({"status": "ok"})
        return jsonify({"entry": manga.update_cast_entry(project_dir, character, request.get_json(silent=True) or {})})

    @app.route("/api/project/<name>/manga/cast/<character>/reference", methods=["GET", "POST"])
    def manga_reference(name, character):
        project_dir = _project_dir(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if not manga.valid_name(character):
            return jsonify({"error": "Invalid character name"}), 400
        if request.method == "GET":
            path = manga.reference_path(project_dir, character)
            if not path or not os.path.isfile(path):
                return jsonify({"error": "No reference image"}), 404
            return send_file(path, max_age=0)
        upload = request.files.get("image")
        if not upload:
            return jsonify({"error": "Attach an image file as 'image'"}), 400
        mode = request.form.get("mode")
        try:
            entry, warning = manga.set_reference(
                project_dir, character, upload.read(manga.MAX_REFERENCE_BYTES + 1),
                mode=mode if mode in ("auto", "local", "cloud") else None)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"entry": entry, "warning": warning})

    @app.route("/api/project/<name>/manga/chapter/<int:number>", methods=["GET", "POST"])
    def manga_chapter(name, number):
        name = normalize_project_name(name)
        project_dir = _project_dir(name)
        text = _chapter_text(project_dir, number) if project_dir and number > 0 else None
        if text is None:
            return jsonify({"error": "Chapter not found"}), 404
        key = (name, f"manga:{number}")
        if request.method == "GET":
            return jsonify(chapter_payload(project_dir, text, manga.read(project_dir, text), key in server._prompt_jobs))
        scene = (request.get_json(silent=True) or {}).get("scene")
        if scene is not None:
            stored = manga.read(project_dir, text).get("scenes") or []
            if not isinstance(scene, int) or isinstance(scene, bool) or not 0 <= scene < len(stored) \
                    or len(stored) != len(manga.split_scenes(text)[1]):
                return jsonify({"error": "Storyboard the whole chapter before regenerating a scene."}), 400
        with server._generation_lock:
            if server._project_busy(name):
                return jsonify({"error": "Project is busy. Retry when generation finishes."}), 409
            server._prompt_jobs.add(key)
        manga.prune(project_dir)

        def run():
            try:
                pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
                model = pipeline.cloud_model if pipeline._cloud_available else pipeline.local_model
                return manga.generate(project_dir, text, model, force=True, scene=scene,
                               outline=manga.scene_outline(project_dir, number, text))
            except Exception as exc:
                manga.fail(project_dir, text, exc)
                activity.progress("Manga storyboard failed", status="failed", details={"error": str(exc)})
                logger.exception("Manga storyboard failed")
            finally:
                with server._generation_lock:
                    server._prompt_jobs.discard(key)
        threading.Thread(target=activity.task(run, source="manga", project=name, title=f"Storyboard chapter {number}"), daemon=True).start()
        return jsonify({"status": "generating"}), 202

    @app.route("/api/project/<name>/manga/batch", methods=["GET", "POST"])
    def manga_batch_route(name):
        name = normalize_project_name(name)
        project_dir = _project_dir(name)
        if not project_dir:
            return jsonify({"error": "Project not found"}), 404
        if request.method == "GET":
            return jsonify({"batch": manga_batch.status(project_dir)})
        action = (request.get_json(silent=True) or {}).get("action")
        if action == "stop":
            return jsonify({"batch": manga_batch.stop(project_dir)})
        if action != "start":
            return jsonify({"error": "action must be start or stop"}), 400

        def storyboard_chapter(number, text):
            key = (name, f"manga:{number}")
            with server._generation_lock:
                if server._project_busy(name):
                    raise RuntimeError("the project is busy writing or storyboarding; run Start again later")
                server._prompt_jobs.add(key)
            try:
                pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
                model = pipeline.cloud_model if pipeline._cloud_available else pipeline.local_model
                return manga.generate(project_dir, text, model, outline=manga.scene_outline(project_dir, number, text))
            finally:
                with server._generation_lock:
                    server._prompt_jobs.discard(key)

        try:
            state = manga_batch.start(name, project_dir, storyboard_chapter, comfy_client,
                                      os.path.join(sys_logger.LOGS_DIR, "comfyui.log"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify({"batch": state}), 202

    @app.route("/api/project/<name>/manga/chapter/<int:number>/edit", methods=["POST"])
    def manga_edit(name, number):
        name = normalize_project_name(name)
        project_dir = _project_dir(name)
        text = _chapter_text(project_dir, number) if project_dir and number > 0 else None
        if text is None:
            return jsonify({"error": "Chapter not found"}), 404
        if (name, f"manga:{number}") in server._prompt_jobs:
            return jsonify({"error": "Wait for the storyboard to finish before editing panels."}), 409
        data = request.get_json(silent=True) or {}
        try:
            storyboard = manga.edit(project_dir, text, data.get("op"), data.get("page"), data.get("panel"), data)
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(chapter_payload(project_dir, text, storyboard, False))

    @app.route("/api/project/<name>/manga/chapter/<int:number>/export", methods=["GET"])
    def manga_export(name, number):
        name = normalize_project_name(name)
        project_dir = _project_dir(name)
        text = _chapter_text(project_dir, number) if project_dir and number > 0 else None
        if text is None:
            return jsonify({"error": "Chapter not found"}), 404
        storyboard = manga.read(project_dir, text)
        if not storyboard.get("scenes"):
            return jsonify({"error": "Generate manga pages for this chapter first"}), 404
        cast, style = manga.read_cast(project_dir), manga.read_style(project_dir)
        rendered = manga_render.render(storyboard, cast, style)
        fmt, unit = request.args.get("format", "natural"), request.args.get("unit", "page")
        base = f"{name}_chapter_{number:03d}_manga"
        if fmt == "zip":
            manga_dir = os.path.join(project_dir, "manga")
            files = manga_comfy.workflow_files(storyboard, cast, style, name, number)
            if style["comfy"]["engine"] == "qwen":
                for character, file in manga_comfy.reference_names(name, cast).items():
                    path = os.path.join(manga_dir, cast[character]["reference"])
                    if os.path.isfile(path):
                        with open(path, "rb") as f:
                            files[f"comfyui/input/{file}"] = f.read()
            for record in manga_comfy.read_lettered(project_dir, text).values():
                path = os.path.join(manga_dir, "renders", record["file"])
                if os.path.isfile(path):
                    with open(path, "rb") as f:
                        files[f"lettered/page_{record['page']:02d}.png"] = f.read()
            body = manga_render.export_zip(rendered, storyboard, manga_dir, files)
            mime, filename = "application/zip", base + ".zip"
        elif fmt in ("natural", "tags") and unit in ("page", "panel"):
            body, mime, filename = manga_render.export_text(rendered, fmt, unit), "text/plain; charset=utf-8", f"{base}_{fmt}_{unit}s.txt"
        else:
            return jsonify({"error": "format must be natural, tags or zip; unit must be page or panel"}), 400
        return Response(body, mimetype=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    # ─── ComfyUI (NoobAI-XL / Qwen Image 2.1) and lettering ─────────
    def storyboard_for(name, number):
        project_dir = _project_dir(name)
        text = _chapter_text(project_dir, number) if project_dir and number > 0 else None
        if text is None:
            return None, (jsonify({"error": "Chapter not found"}), 404)
        storyboard = manga.read(project_dir, text)
        if not storyboard.get("scenes"):
            return None, (jsonify({"error": "Generate manga pages for this chapter first"}), 404)
        return (project_dir, text, storyboard), None

    def target(storyboard, data):
        page_no, panel_no = data.get("page"), data.get("panel")
        try:
            page_no = int(page_no)
            panel_no = int(panel_no) if panel_no not in (None, "") else None
        except (TypeError, ValueError):
            return None, None, None
        page = manga_comfy.find_page(storyboard, page_no)
        if not page or (panel_no is not None and not 1 <= panel_no <= len(page["panels"])):
            return None, None, None
        return page, page_no, panel_no

    def render_url(name, number, file, version):
        return f"/api/project/{name}/manga/chapter/{number}/render/{file}?v={int(version or 0)}" if file else ""

    @app.route("/api/manga/comfy/status", methods=["GET"])
    def comfy_status():
        try:
            return jsonify({"reachable": True, "url": comfy_client.base_url(), "error": "", **comfy_client.options()})
        except (OSError, ValueError, comfy_client.ComfyError) as exc:
            return jsonify({"reachable": False, "url": config.COMFYUI_URL, "error": str(exc)[:200],
                            "checkpoints": [], "loras": [], "unets": [], "clips": [], "vaes": [],
                            "samplers": [], "schedulers": [], "nodes": []})

    @app.route("/api/project/<name>/manga/chapter/<int:number>/workflow", methods=["GET"])
    def manga_workflow(name, number):
        name = normalize_project_name(name)
        found, error = storyboard_for(name, number)
        if error:
            return error
        project_dir, _, storyboard = found
        page, page_no, panel_no = target(storyboard, request.args)
        if not page:
            return jsonify({"error": "Unknown page or panel"}), 400
        workflow = manga_comfy.build_workflow(name, number, page, panel_no, manga.read_cast(project_dir),
                                              manga.read_style(project_dir))
        filename = f"{name}_ch{number:03d}_page_{page_no:02d}" + (f"_panel_{panel_no}" if panel_no else "") + ".json"
        return Response(json.dumps(workflow, indent=2, ensure_ascii=False), mimetype="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.route("/api/project/<name>/manga/chapter/<int:number>/render", methods=["GET", "POST"])
    def manga_render_jobs(name, number):
        name = normalize_project_name(name)
        found, error = storyboard_for(name, number)
        if error:
            return error
        project_dir, text, storyboard = found
        if request.method == "GET":
            jobs, reachable = manga_comfy.refresh_jobs(project_dir, text, comfy_client)
            style = manga.read_style(project_dir)
            listed = []
            for job in sorted(jobs.values(), key=lambda j: j["key"]):
                page = manga_comfy.find_page(storyboard, job["page"])
                fresh = page and (not job["panel"] or job["panel"] <= len(page["panels"])) \
                    and manga_comfy.source_hash(page, job["panel"]) == job["source"]
                listed.append(dict(job, stale=not fresh, url=render_url(name, number, job["file"], job.get("finished_at"))))
            lettered = []
            for record in sorted(manga_comfy.read_lettered(project_dir, text).values(), key=lambda r: r["page"]):
                page = manga_comfy.find_page(storyboard, record["page"])
                stale = not page or manga_comfy.lettered_stale(project_dir, text, page, style, record, jobs)
                lettered.append(dict(record, stale=stale, url=render_url(name, number, record["file"], record["built_at"])))
            return jsonify({"reachable": reachable, "jobs": listed, "lettered": lettered})
        if (name, f"manga:{number}") in server._prompt_jobs:
            return jsonify({"error": "Wait for the storyboard to finish before rendering."}), 409
        page, _, panel_no = target(storyboard, request.get_json(silent=True) or {})
        if not page:
            return jsonify({"error": "Unknown page or panel"}), 400
        try:
            job = manga_comfy.queue_render(name, project_dir, text, number, page, panel_no, comfy_client)
        except comfy_client.ComfyError as exc:
            return jsonify({"error": str(exc)}), 400
        except (OSError, ValueError):
            return jsonify({"error": f"ComfyUI is not reachable at {config.COMFYUI_URL}. Start ComfyUI and try again."}), 503
        return jsonify({"job": job}), 202

    @app.route("/api/project/<name>/manga/chapter/<int:number>/lettered", methods=["POST"])
    def manga_lettered(name, number):
        name = normalize_project_name(name)
        found, error = storyboard_for(name, number)
        if error:
            return error
        project_dir, text, storyboard = found
        page, _, panel_no = target(storyboard, request.get_json(silent=True) or {})
        if not page or panel_no:
            return jsonify({"error": "Unknown page"}), 400
        manga_comfy.refresh_jobs(project_dir, text, comfy_client)
        try:
            record = manga_comfy.build_lettered(project_dir, text, page, manga.read_style(project_dir))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"lettered": dict(record, stale=False,
                                         url=render_url(name, number, record["file"], record["built_at"]))})

    @app.route("/api/project/<name>/manga/chapter/<int:number>/render/<filename>", methods=["GET"])
    def manga_render_file(name, number, filename):
        project_dir = _project_dir(name)
        path = os.path.join(project_dir, "manga", "renders", filename) if project_dir else ""
        if not manga_comfy.render_file_ok(filename) or not os.path.isfile(path):
            return jsonify({"error": "Render not found"}), 404
        return send_file(path, max_age=0)
