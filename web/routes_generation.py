"""Automatic and manual chapter generation, live SSE progress and cancellation.

Routes are registered on the Flask app directly (endpoint names are unchanged).
Shared state and helpers are read through ``server`` (the ``app`` module) at
request time, so runtime changes and test patches of ``app.*`` keep applying.
"""
import json
import threading
import activity
import queue

from flask import request, jsonify, Response
import config
import logger as sys_logger
from pipeline.orchestrator import normalize_project_name
from pipeline.errors import PipelineCancelledError

logger = sys_logger.get_logger("api")


def register(app, server):
    @app.route("/api/project/<name>/generate", methods=["POST"])
    def start_generation(name):
        name = normalize_project_name(name)
        data = request.json or {}
        pacing = data.get("pacing", "moderate")
        try:
            chapter_count = int(data.get("chapter_count", 1))
        except (TypeError, ValueError):
            chapter_count = 1
        if chapter_count not in (-1, -2):
            chapter_count = max(1, min(chapter_count, 20))  # Clamp 1-20
        requested_model = (data.get("model", "") or "").strip()
        pipeline_kwargs, err_resp, err_code = server._resolve_generation_pipeline_kwargs(requested_model)
        if err_resp is not None:
            return err_resp, err_code

        return server.launch_durable_job(name, pacing, chapter_count, pipeline_kwargs, requested_model)

    @app.route("/api/project/<name>/generate/manual", methods=["POST"])
    def start_manual_generation(name):
        name = normalize_project_name(name)
        data = request.json or {}
        pacing = data.get("pacing", "moderate")
        chapter_title = (data.get("chapter_title", "") or "").strip()[:220]
        try:
            scene_count = int(data.get("scene_count", 1))
        except (TypeError, ValueError):
            scene_count = 1
        scene_count = max(1, min(scene_count, 20))

        raw_scenes = data.get("scenes", [])
        if not isinstance(raw_scenes, list):
            return jsonify({"error": "scenes must be a list of scene briefs"}), 400
        scenes = [str(scene).strip() for scene in raw_scenes if str(scene).strip()]

        if not chapter_title:
            return jsonify({"error": "chapter_title is required"}), 400
        if len(scenes) < scene_count:
            return jsonify({
                "error": f"Provide {scene_count} non-empty scene briefs before generating.",
            }), 400

        requested_model = (data.get("model", "") or "").strip()
        pipeline_kwargs, err_resp, err_code = server._resolve_generation_pipeline_kwargs(requested_model)
        if err_resp is not None:
            return err_resp, err_code

        return server.launch_durable_job(name, pacing, 1, pipeline_kwargs, requested_model,
                                  {"chapter_title": chapter_title, "scene_briefs": scenes[:scene_count]})

    # ─── API: Interactive Manual Generation (Scene-by-Scene) ──────
    @app.route("/api/project/<name>/generate/manual/start", methods=["POST"])
    def start_manual_session_api(name):
        """Start an interactive manual chapter session."""
        name = normalize_project_name(name)
        data = request.json or {}
        chapter_title = (data.get("chapter_title", "") or "").strip()[:220]
        pacing = data.get("pacing", "moderate")

        if not chapter_title:
            return jsonify({"error": "chapter_title is required"}), 400

        requested_model = (data.get("model", "") or "").strip()
        pipeline_kwargs, err_resp, err_code = server._resolve_generation_pipeline_kwargs(requested_model)
        if err_resp is not None:
            return err_resp, err_code

        with server._generation_lock:
            if name in server._manual_sessions:
                return jsonify({"error": "A manual session is already active for this project"}), 409
            if server._project_busy(name):
                return jsonify({"error": "Generation already active"}), 409
            # Reserve synchronously: pipeline construction below is slow and
            # must not let a second request slip past this check.
            server._manual_sessions[name] = None

        try:
            eq = server._EventChannel(maxsize=config.SSE_QUEUE_MAXSIZE)

            def progress_cb(event, data=None, **kwargs):
                msg = server._normalize_event(event, data)
                if not server._queue_event(eq, msg):
                    logger.warning(f"SSE queue full for manual session '{name}'.")

            pipeline = server.PipelineOrchestrator(name, progress_cb, **pipeline_kwargs)
            pipeline.load_project()
            session = pipeline.start_manual_session(
                chapter_title=chapter_title,
                pacing=pacing,
            )

            with server._generation_lock:
                server._manual_sessions[name] = {
                    "pipeline": pipeline,
                    "session": session,
                    "eq": eq,
                    "progress_cb": progress_cb,
                }
                server._event_queues[name] = eq

            return jsonify({
                "status": "started",
                "chapter_num": session["chapter_num"],
                "chapter_title": session["chapter_title"],
            })
        except Exception as e:
            with server._generation_lock:
                # Release the reservation; keep a fully registered session.
                if server._manual_sessions.get(name) is None:
                    server._manual_sessions.pop(name, None)
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/generate/manual/scene", methods=["POST"])
    def generate_manual_scene_api(name):
        """Generate the next scene in the interactive manual session."""
        name = normalize_project_name(name)
        data = request.json or {}
        scene_brief = (data.get("scene_brief", "") or "").strip()

        if not scene_brief:
            return jsonify({"error": "scene_brief is required"}), 400

        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session. Call /manual/start first."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409
            pipeline = ms["pipeline"]
            session = ms["session"]
            eq = ms["eq"]
            eq.clear()
            server._cancel_requests.discard(name)
            server._active_pipelines[name] = pipeline

        def run_scene():
            try:
                result = pipeline.generate_manual_scene(
                    session=session,
                    scene_brief=scene_brief,
                )
                server._queue_event(eq, server._normalize_event("manual_scene_done", result), force=True)
            except PipelineCancelledError:
                server._queue_event(eq, server._normalize_event("manual_scene_done", {
                    "status": "cancelled",
                    "scene_number": session.get("scene_counter", 0) + 1,
                    "scenes_completed": session.get("scene_counter", 0),
                    "completed_scenes": session.get("completed_scenes", []),
                }), force=True)
            except Exception as e:
                server._queue_event(eq, server._normalize_event("manual_scene_done", {
                    "status": "error",
                    "error": str(e),
                    "scene_number": session.get("scene_counter", 0) + 1,
                    "scenes_completed": session.get("scene_counter", 0),
                    "completed_scenes": session.get("completed_scenes", []),
                }), force=True)
            finally:
                with server._generation_lock:
                    server._active_pipelines.pop(name, None)

        thread = threading.Thread(target=activity.task(run_scene, source="generation", project=name, title="Manual scene generation"), daemon=True)
        thread.start()

        scene_number = session["scene_counter"] + 1
        return jsonify({"status": "started", "scene_number": scene_number})

    @app.route("/api/project/<name>/generate/manual/scene/typed", methods=["POST"])
    def add_typed_scene_api(name):
        """Add a user-typed scene directly to the manual session (no AI generation)."""
        name = normalize_project_name(name)
        data = request.json or {}
        text = (data.get("text", "") or "").strip()

        if not text:
            return jsonify({"error": "text is required and cannot be empty"}), 400

        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session. Call /manual/start first."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409

        pipeline = ms["pipeline"]
        session = ms["session"]

        try:
            pipeline.add_typed_scene(session, text)
            words = len(text.split())
            return jsonify({
                "status": "added",
                "scene_number": session["scene_counter"],
                "words": words,
                "scenes_completed": session["scene_counter"],
                "completed_scenes": session["completed_scenes"],
            })
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": str(e)}), 400

    @app.route("/api/project/<name>/generate/manual/cancel_scene", methods=["POST"])
    def cancel_manual_scene_api(name):
        """Cancel only the currently generating scene."""
        name = normalize_project_name(name)
        with server._generation_lock:
            pipeline = server._active_pipelines.get(name)
            if pipeline:
                pipeline.cancel_scene()
                server._cancel_requests.add(name)
                return jsonify({"status": "cancelling"})
            ms = server._manual_sessions.get(name)
            if ms and ms.get("pipeline"):
                ms["pipeline"].cancel_scene()
                server._cancel_requests.add(name)
                return jsonify({"status": "cancel_requested"})
            return jsonify({"status": "not_generating"})

    @app.route("/api/project/<name>/chapter/<int:num>/resume", methods=["POST"])
    def resume_manual_chapter_api(name, num):
        """Resume a saved chapter by turning it back into an active manual session."""
        name = normalize_project_name(name)
        with server._generation_lock:
            if name in server._active_pipelines:
                return jsonify({"error": "Generation in progress"}), 409
            if name in server._manual_sessions:
                return jsonify({"error": "A manual session is already active for this project"}), 409
            # Reserve synchronously; construction happens outside the lock so
            # model init doesn't stall every other generation endpoint.
            server._manual_sessions[name] = None

        try:
            eq = server._EventChannel(maxsize=config.SSE_QUEUE_MAXSIZE)

            def progress_cb(event, data=None, **kwargs):
                msg = server._normalize_event(event, data)
                if not server._queue_event(eq, msg):
                    logger.warning(f"SSE queue full for manual session '{name}'.")

            pipeline = server.PipelineOrchestrator(name, progress_cb, **server._current_pipeline_kwargs())
            session = pipeline.resume_manual_chapter(num)

            with server._generation_lock:
                server._manual_sessions[name] = {
                    "pipeline": pipeline,
                    "session": session,
                    "eq": eq,
                    "progress_cb": progress_cb,
                }
                server._event_queues[name] = eq

            return jsonify({
                "status": "resumed",
                "chapter_num": session["chapter_num"],
                "chapter_title": session["chapter_title"],
                "scenes_completed": session["scene_counter"],
                "completed_scenes": session["completed_scenes"]
            })
        except Exception as e:
            with server._generation_lock:
                # Release the reservation; keep a fully registered session.
                if server._manual_sessions.get(name) is None:
                    server._manual_sessions.pop(name, None)
            logger.error("Failed to resume chapter %s for '%s'", num, name, exc_info=True)
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/generate/manual/finish", methods=["POST"])
    def finish_manual_chapter_api(name):
        """Finalize the interactive manual chapter."""
        name = normalize_project_name(name)

        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409
            pipeline = ms["pipeline"]
            session = ms["session"]
            eq = ms["eq"]
            eq.clear()
            server._active_pipelines[name] = pipeline

        def run_finish():
            success = False
            try:
                result = pipeline.finish_manual_chapter(session=session)
                success = True
                server._queue_event(eq, server._normalize_event("done", result), force=True)
            except Exception as e:
                server._queue_event(eq, server._normalize_event("error", {"error": str(e)}), force=True)
            finally:
                with server._generation_lock:
                    server._active_pipelines.pop(name, None)
                    if success:
                        server._manual_sessions.pop(name, None)

        thread = threading.Thread(target=activity.task(run_finish, source="generation", project=name, title="Finish manual chapter"), daemon=True)
        thread.start()

        return jsonify({"status": "finishing", "scenes_count": len(session["completed_scenes"])})

    @app.route("/api/project/<name>/generate/manual/abort", methods=["POST"])
    def abort_manual_session_api(name):
        """Abandon the in-memory manual session while preserving its WIP checkpoint."""
        name = normalize_project_name(name)
        with server._generation_lock:
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently running; stop it first"}), 409
            session = server._manual_sessions.pop(name, None)
            server._event_queues.pop(name, None)
            server._cancel_requests.discard(name)
        return jsonify({"status": "aborted", "had_session": bool(session)})

    @app.route("/api/project/<name>/generate/manual/scene/<int:index>", methods=["DELETE"])
    def delete_manual_scene_api(name, index):
        """Delete a generated scene from the active manual session."""
        name = normalize_project_name(name)
        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409
            
            pipeline = ms["pipeline"]
            session = ms["session"]
            try:
                pipeline.delete_manual_scene(session, index)
                return jsonify({
                    "status": "deleted",
                    "scenes_completed": session["scene_counter"],
                    "completed_scenes": session["completed_scenes"]
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({"error": str(e)}), 400

    @app.route("/api/project/<name>/generate/manual/scene/<int:index>", methods=["PUT"])
    def update_manual_scene_api(name, index):
        """Update the text of a scene in the active manual session."""
        name = normalize_project_name(name)
        data = request.json or {}
        new_text = (data.get("text", "") or "").strip()
        if not new_text:
            return jsonify({"error": "text is required and cannot be empty"}), 400

        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409

            pipeline = ms["pipeline"]
            session = ms["session"]
            try:
                pipeline.update_manual_scene(session, index, new_text)
                return jsonify({
                    "status": "updated",
                    "scene_index": index,
                    "words": len(new_text.split()),
                    "scenes_completed": session["scene_counter"],
                    "completed_scenes": session["completed_scenes"],
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({"error": str(e)}), 400

    @app.route("/api/project/<name>/generate/manual/status", methods=["GET"])
    def manual_session_status(name):
        """Get the current state of the manual session."""
        name = normalize_project_name(name)
        ms = server._manual_sessions.get(name)
        if not ms:
            return jsonify({"active": False})
        session = ms["session"]
        return jsonify({
            "active": True,
            "chapter_num": session["chapter_num"],
            "chapter_title": session["chapter_title"],
            "scenes_completed": session["scene_counter"],
            "completed_scenes": session["completed_scenes"],
            "is_generating": name in server._active_pipelines,
        })

    @app.route("/api/project/<name>/generate/stream", methods=["GET"])
    def stream_generation(name):
        name = normalize_project_name(name)
        last_event_id = request.headers.get("Last-Event-ID")
        def event_stream():
            eq = server._event_queues.get(name)
            if not eq:
                yield f"data: {json.dumps(server._normalize_event('error', {'error': 'No active generation'}))}\n\n"
                return
            subscription = eq.subscribe(last_event_id)
            try:
                while True:
                    try:
                        msg = subscription.get(timeout=15)
                        yield f"id: {eq._stream_id}:{subscription.cursor}\ndata: {json.dumps(msg)}\n\n"
                        if msg.get("type") in ("done", "error"):
                            break
                    except queue.Empty:
                        yield f"data: {json.dumps(server._normalize_event('heartbeat', {}))}\n\n"
            finally:
                pass

        return Response(
            event_stream(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.route("/api/project/<name>/generate/cancel", methods=["POST"])
    def cancel_generation(name):
        name = normalize_project_name(name)
        from pipeline.job_store import JobStore
        JobStore().cancel(name)
        with server._generation_lock:
            server._cancel_requests.add(name)
            pipeline = server._active_pipelines.get(name)
            ms = server._manual_sessions.get(name)
            if pipeline:
                pipeline.cancel()
                pipeline.cancel_scene()
            elif ms and ms.get("pipeline"):
                ms["pipeline"].cancel()
                ms["pipeline"].cancel_scene()
            eq = server._event_queues.get(name)
            if eq:
                server._queue_event(eq, server._normalize_event("status", "Cancellation requested"))
            status = "cancelling" if pipeline or ms or eq else "cancel_requested"
        return jsonify({"status": status})

    # ─── Phase C: Manual Scene Regeneration API ────────────────────────
    @app.route("/api/project/<name>/generate/manual/scene/<int:index>/regenerate", methods=["POST"])
    def regenerate_manual_scene_api(name, index):
        """
        Delete the last scene of the active manual session and regenerate it.
        Body: {"scene_brief": "..."} (optional — falls back to the original plan)
        Streams results via the manual_scene_done SSE event, like /manual/scene.
        """
        name = normalize_project_name(name)
        data = request.json or {}
        scene_brief = str(data.get("scene_brief", "") or "").strip()

        with server._generation_lock:
            ms = server._manual_sessions.get(name)
            if not ms:
                return jsonify({"error": "No active manual session. Call /manual/start first."}), 404
            if name in server._active_pipelines:
                return jsonify({"error": "A scene is currently being generated. Wait for it to finish."}), 409

            pipeline = ms["pipeline"]
            session = ms["session"]
            eq = ms["eq"]

            try:
                recovered_brief = pipeline.prepare_manual_scene_regeneration(
                    session, index, scene_brief=scene_brief,
                )
            except (IndexError, ValueError) as e:
                return jsonify({"error": str(e)}), 400
            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({"error": str(e)}), 500

            eq.clear()
            server._cancel_requests.discard(name)
            server._active_pipelines[name] = pipeline

        def run_scene():
            try:
                result = pipeline.generate_manual_scene(
                    session=session,
                    scene_brief=recovered_brief,
                )
                server._queue_event(eq, server._normalize_event("manual_scene_done", result), force=True)
            except PipelineCancelledError:
                server._queue_event(eq, server._normalize_event("manual_scene_done", {
                    "status": "cancelled",
                    "scene_number": session.get("scene_counter", 0) + 1,
                    "scenes_completed": session.get("scene_counter", 0),
                    "completed_scenes": session.get("completed_scenes", []),
                }), force=True)
            except Exception as e:
                server._queue_event(eq, server._normalize_event("manual_scene_done", {
                    "status": "error",
                    "error": str(e),
                    "scene_number": session.get("scene_counter", 0) + 1,
                    "scenes_completed": session.get("scene_counter", 0),
                    "completed_scenes": session.get("completed_scenes", []),
                }), force=True)
            finally:
                with server._generation_lock:
                    server._active_pipelines.pop(name, None)

        thread = threading.Thread(target=activity.task(run_scene, source="generation", project=name, title="Generate branch scene"), daemon=True)
        thread.start()

        scene_number = session["scene_counter"] + 1
        return jsonify({"status": "started", "scene_number": scene_number})
