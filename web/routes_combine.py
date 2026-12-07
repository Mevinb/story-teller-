"""Combine & Polish, saved story versions, downloads and scene image prompts.

Routes are registered on the Flask app directly (endpoint names are unchanged).
Shared state and helpers are read through ``server`` (the ``app`` module) at
request time, so runtime changes and test patches of ``app.*`` keep applying.
"""
import os
import json
import threading
import queue
import re
import time
import activity

from flask import request, jsonify, Response
import config
import logger as sys_logger
from pipeline import story_versions
from pipeline.orchestrator import normalize_project_name

logger = sys_logger.get_logger("api")


def register(app, server):
    @app.route("/api/project/<name>/image-prompts", methods=["GET", "POST"])
    def image_prompts_api(name):
        from pipeline.image_prompts import read, generate, fail
        name = normalize_project_name(name)
        data = (request.get_json(silent=True) or {}) if request.method == "POST" else request.args
        source = str(data.get("source", ""))
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        if re.fullmatch(r"chapter:[1-9][0-9]*", source):
            path = os.path.join(project_dir, "chapters", f"chapter_{int(source.split(':')[1]):03d}.md")
        elif re.fullmatch(r"story:[A-Za-z0-9_-]+", source):
            suffix = source.split(":", 1)[1]
            path = os.path.join(project_dir, "combined_polished" + ("" if suffix == "latest" else "_" + suffix) + ".md")
        else:
            return jsonify({"error": "Invalid prompt source"}), 400
        try:
            with open(path, encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return jsonify({"error": "Story source not found"}), 404
        key = (name, source)
        if request.method == "GET":
            result = read(project_dir, text)
            if key in server._prompt_jobs:
                result["status"] = "generating"
            return jsonify(dict(result, source=source))
        with server._generation_lock:
            if server._project_busy(name):
                return jsonify({"error": "Project is busy. Retry when generation finishes."}), 409
            server._prompt_jobs.add(key)
        def run():
            try:
                pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
                model = pipeline.cloud_model if pipeline._cloud_available else pipeline.local_model
                from pipeline.manga import project_genre
                return generate(project_dir, text, model, force=True, genre=project_genre(project_dir))
            except Exception as exc:
                fail(project_dir, text, exc)
                activity.progress("Scene prompt generation failed", status="failed", details={"error": str(exc)})
                logger.exception("Unable to initialize scene prompt model")
            finally:
                with server._generation_lock:
                    server._prompt_jobs.discard(key)
        threading.Thread(target=activity.task(run, source="page-prompts", project=name, title="Scene prompt generation"), daemon=True).start()
        return jsonify({"status": "generating", "source": source}), 202

    # ─── API: Combine & Polish (Gemini) ─────────────────────────────
    @app.route("/api/project/<name>/combine", methods=["POST"])
    def start_combine(name):
        """Combine all chapters and send to Gemini for continuity polish."""
        name = normalize_project_name(name)

        if not config.GEMINI_API_KEY:
            return jsonify({
                "error": "GEMINI_API_KEY is not set. Add it to your .env file.",
            }), 400

        data = request.json or {}
        requested_model = data.get("model")
        mode = data.get("mode", "whole" if data.get("whole_story") else "polish")
        if mode not in {"polish", "whole"}:
            return jsonify({"error": "mode must be 'polish' or 'whole'"}), 400

        with server._generation_lock:
            if server._project_busy(name):
                return jsonify({"error": "Combine already in progress"}), 409
            # Claim synchronously so concurrent requests can't double-start.
            server._active_combines[name] = True
            eq = server._EventChannel(maxsize=100)
            server._combine_queues[name] = eq
            server._combine_cancel_requests.discard(name)

        def progress_cb(event, data=None, **kwargs):
            msg = server._normalize_event(event, data)
            server._queue_event(eq, msg)

        def run_combine():
            try:
                pipeline = server._storage_pipeline(name)
                pipeline.load_project()
                state = pipeline.get_state()
                metadata = state.get("metadata", {})
                chapters_dir = os.path.join(config.PROJECTS_DIR, name, "chapters")
                output_dir = os.path.join(config.PROJECTS_DIR, name)

                # Archive old files
                try:
                    timestamp = int(time.time())
                    for fname in ["combined_original.md", "combined_polished.md", "story_analysis.md"]:
                        path = os.path.join(output_dir, fname)
                        if os.path.exists(path):
                            base, ext = os.path.splitext(fname)
                            archive_path = os.path.join(output_dir, f"{base}_{timestamp}{ext}")
                            os.rename(path, archive_path)
                except Exception as e:
                    logger.warning("Could not archive old combine files: %s", e)

                # Step 1: Combine chapters
                server._queue_event(eq, server._normalize_event("combine_status", {
                    "step": "Combining chapters into a single document...",
                }))
                combined = ""
                try:
                    combined = server.combine_chapters(chapters_dir, metadata)
                except RuntimeError:
                    if mode != "whole":
                        raise
                    combined = ""

                # Save original combined file
                original_path = os.path.join(output_dir, "combined_original.md")
                with open(original_path, "w", encoding="utf-8") as f:
                    f.write(combined)

                server._queue_event(eq, server._normalize_event("combine_status", {
                    "step": f"Combined {len(combined)} characters. Sending to Gemini...",
                }))

                # Step 2: Analyze and polish with Gemini, or generate the whole
                # story in a single call.
                # Pass the premise and full state so Gemini can use canonical
                # character/world data as ground truth.
                story_premise = metadata.get("premise", "")
                if mode == "whole":
                    result = server.generate_whole_story(
                        combined, progress_cb, premise=story_premise, model_name=requested_model,
                        is_cancelled=lambda: name in server._combine_cancel_requests,
                        state=state,
                    )
                else:
                    result = server.analyze_and_polish(
                        combined, progress_cb, premise=story_premise, model_name=requested_model,
                        is_cancelled=lambda: name in server._combine_cancel_requests,
                        state=state,
                    )

                # Save polished file
                polished_path = os.path.join(output_dir, "combined_polished.md")
                with open(polished_path, "w", encoding="utf-8") as f:
                    f.write(result["final_story"])

                # Save analysis
                analysis_path = os.path.join(output_dir, "story_analysis.md")
                with open(analysis_path, "w", encoding="utf-8") as f:
                    f.write(result["analysis"])

                from pipeline.image_prompts import generate as generate_image_prompts
                try:
                    server._queue_event(eq, server._normalize_event("combine_status", {"step": "Writing scene image prompts..."}))
                    generate_image_prompts(output_dir, result["final_story"], server.GeminiModel(model=requested_model),
                                           genre=metadata.get("genre", ""))
                except Exception:
                    logger.exception("Scene prompts failed; polished story retained")

                server._combine_results[name] = {
                    "analysis": result["analysis"],
                    "model": result["model"],
                    "original_chars": len(combined),
                    "revised_chars": len(result["final_story"]),
                    "coverage_gaps": result.get("coverage_gaps", []),
                    "inserted_sections": result.get("inserted_sections", []),
                }

                server._queue_event(eq, server._normalize_event("combine_done", {
                    "analysis": result["analysis"],
                    "revised": result["final_story"],
                    "model": result["model"],
                    "original_chars": len(combined),
                    "revised_chars": len(result["final_story"]),
                    "coverage_gaps": result.get("coverage_gaps", []),
                    "inserted_sections": result.get("inserted_sections", []),
                }), force=True)

            except Exception as e:
                logger.error("Combine failed for %s: %s", name, e, exc_info=True)
                server._queue_event(eq, server._normalize_event("combine_error", {
                    "error": str(e),
                }), force=True)
            finally:
                with server._generation_lock:
                    server._active_combines.pop(name, None)
                    server._combine_cancel_requests.discard(name)

        thread = threading.Thread(target=activity.task(run_combine, source="polish", project=name, title="Polish story"), daemon=True)
        thread.start()
        return jsonify({"status": "started"})

    @app.route("/api/project/<name>/combine/cancel", methods=["POST"])
    def cancel_combine(name):
        """Cancel the active story combination process."""
        name = normalize_project_name(name)
        server._combine_cancel_requests.add(name)
        eq = server._combine_queues.get(name)
        if eq:
            server._queue_event(eq, server._normalize_event("combine_error", {
                "error": "Cancellation requested by user",
            }), force=True)
        return jsonify({"status": "cancel_requested"})

    @app.route("/api/project/<name>/combine/stream", methods=["GET"])
    def stream_combine(name):
        """SSE stream for combine progress events."""
        name = normalize_project_name(name)
        last_event_id = request.headers.get("Last-Event-ID")

        def event_stream():
            eq = server._combine_queues.get(name)
            if not eq:
                yield f"data: {json.dumps(server._normalize_event('combine_error', {'error': 'No active combine'}))}\n\n"
                return
            subscription = eq.subscribe(last_event_id)
            try:
                while True:
                    try:
                        msg = subscription.get(timeout=15)
                        yield f"id: {eq._stream_id}:{subscription.cursor}\ndata: {json.dumps(msg)}\n\n"
                        if msg.get("type") in ("combine_done", "combine_error"):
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

    @app.route("/api/project/<name>/combine/versions", methods=["GET"])
    def list_combine_versions(name):
        name = normalize_project_name(name)
        try:
            versions = server._list_combine_versions(name)
            return jsonify({"versions": versions})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/version/<suffix>", methods=["GET"])
    def get_combine_version(name, suffix):
        name = normalize_project_name(name)
        try:
            return jsonify(story_versions.read_version(os.path.join(config.PROJECTS_DIR, name), suffix))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/rename", methods=["POST"])
    def rename_combine_version(name):
        name = normalize_project_name(name)
        data = request.json or {}
        try:
            return jsonify(story_versions.rename_version(
                os.path.join(config.PROJECTS_DIR, name), data.get("suffix"), data.get("new_name")))
        except (ValueError, FileExistsError) as e:
            return jsonify({"error": str(e)}), 400
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/delete_version", methods=["POST"])
    def delete_combine_version(name):
        name = normalize_project_name(name)
        data = request.json or {}
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        try:
            deleted = story_versions.delete_version(project_dir, data.get("suffix"))
            from pipeline.image_prompts import prune
            prune(project_dir)
            return jsonify({"status": "ok", "deleted": deleted})
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/download/<file_type>", methods=["GET"])
    def download_combined(name, file_type):
        """Download the combined story file (original or polished)."""
        name = normalize_project_name(name)
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        suffix = request.args.get("suffix", "latest")
        prefixes = {"original": "combined_original", "polished": "combined_polished", "analysis": "story_analysis"}
        if file_type not in prefixes:
            return jsonify({"error": "Invalid file type"}), 400
        try:
            path = story_versions.paths(project_dir, suffix)[prefixes[file_type]]
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        filename = f"{name}_{os.path.basename(path)}"

        if not os.path.exists(path):
            return jsonify({"error": "File not found. Run Combine & Polish first."}), 404

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        return Response(
            content,
            mimetype="text/markdown",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
            },
        )

    @app.route("/api/project/<name>/combine/delete", methods=["POST"])
    def delete_combined(name):
        """Delete the combined story files (original, polished, analysis) including all old archived versions."""
        name = normalize_project_name(name)
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        try:
            deleted = story_versions.delete_all(project_dir)
            from pipeline.image_prompts import prune
            prune(project_dir)
            return jsonify({"status": "ok", "deleted": deleted})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
