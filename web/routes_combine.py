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

from flask import request, jsonify, Response
import config
import logger as sys_logger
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
                generate(project_dir, text, model, force=True, genre=project_genre(project_dir))
            except Exception as exc:
                fail(project_dir, text, exc)
                logger.exception("Unable to initialize scene prompt model")
            finally:
                with server._generation_lock:
                    server._prompt_jobs.discard(key)
        threading.Thread(target=run, daemon=True).start()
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

        thread = threading.Thread(target=run_combine, daemon=True)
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
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        
        s_part = "" if suffix == "latest" else f"_{suffix}"
        polished_path = os.path.join(project_dir, f"combined_polished{s_part}.md")
        analysis_path = os.path.join(project_dir, f"story_analysis{s_part}.md")
        original_path = os.path.join(project_dir, f"combined_original{s_part}.md")
        
        if not os.path.exists(polished_path):
            return jsonify({"error": f"Version {suffix} not found"}), 404
            
        try:
            with open(polished_path, "r", encoding="utf-8") as f:
                revised = f.read()
            
            analysis = ""
            if os.path.exists(analysis_path):
                with open(analysis_path, "r", encoding="utf-8") as f:
                    analysis = f.read()
                    
            original_chars = os.path.getsize(original_path) if os.path.exists(original_path) else 0
            
            if suffix == "latest":
                label = "Latest (Active)"
            else:
                try:
                    timestamp_val = int(suffix)
                    from datetime import datetime
                    dt = datetime.fromtimestamp(timestamp_val)
                    label = dt.strftime("%Y-%m-%d %H:%M:%S")
                except ValueError:
                    label = suffix.replace("_", " ")
                    
            return jsonify({
                "suffix": suffix,
                "label": label,
                "analysis": analysis,
                "revised": revised,
                "original_chars": original_chars,
                "revised_chars": len(revised),
                "model": "Gemini Combined"
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/rename", methods=["POST"])
    def rename_combine_version(name):
        name = normalize_project_name(name)
        data = request.json or {}
        suffix = data.get("suffix")
        new_name = data.get("new_name")
        
        if not suffix or not new_name:
            return jsonify({"error": "suffix and new_name are required"}), 400
            
        import re as re_mod
        new_suffix = re_mod.sub(r"[^\w\s-]", "", new_name).strip()
        new_suffix = re_mod.sub(r"[\s]+", "_", new_suffix)
        
        if not new_suffix:
            return jsonify({"error": "Invalid new name"}), 400
            
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        s_part = "" if suffix == "latest" else f"_{suffix}"
        
        src_original = os.path.join(project_dir, f"combined_original{s_part}.md")
        src_polished = os.path.join(project_dir, f"combined_polished{s_part}.md")
        src_analysis = os.path.join(project_dir, f"story_analysis{s_part}.md")
        
        if not os.path.exists(src_polished):
            return jsonify({"error": f"Version {suffix} not found"}), 404
            
        tgt_original = os.path.join(project_dir, f"combined_original_{new_suffix}.md")
        tgt_polished = os.path.join(project_dir, f"combined_polished_{new_suffix}.md")
        tgt_analysis = os.path.join(project_dir, f"story_analysis_{new_suffix}.md")
        
        if os.path.exists(tgt_polished) and new_suffix != suffix:
            return jsonify({"error": f"Version with name '{new_name}' already exists"}), 400
            
        try:
            if os.path.exists(src_original):
                os.rename(src_original, tgt_original)
            if os.path.exists(src_polished):
                os.rename(src_polished, tgt_polished)
            if os.path.exists(src_analysis):
                os.rename(src_analysis, tgt_analysis)
                
            return jsonify({"status": "ok", "new_suffix": new_suffix, "new_label": new_name})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/delete_version", methods=["POST"])
    def delete_combine_version(name):
        name = normalize_project_name(name)
        data = request.json or {}
        suffix = data.get("suffix")
        
        if not suffix:
            return jsonify({"error": "suffix is required"}), 400
            
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        s_part = "" if suffix == "latest" else f"_{suffix}"
        
        files = [
            os.path.join(project_dir, f"combined_original{s_part}.md"),
            os.path.join(project_dir, f"combined_polished{s_part}.md"),
            os.path.join(project_dir, f"story_analysis{s_part}.md")
        ]
        
        deleted = False
        try:
            for f in files:
                if os.path.exists(f):
                    os.remove(f)
                    deleted = True
            from pipeline.image_prompts import prune
            prune(project_dir)
            return jsonify({"status": "ok", "deleted": deleted})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/combine/download/<file_type>", methods=["GET"])
    def download_combined(name, file_type):
        """Download the combined story file (original or polished)."""
        name = normalize_project_name(name)
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        suffix = request.args.get("suffix", "latest")

        s_part = "" if suffix == "latest" else f"_{suffix}"

        if file_type == "original":
            path = os.path.join(project_dir, f"combined_original{s_part}.md")
            filename = f"{name}_combined_original{s_part}.md"
        elif file_type == "polished":
            path = os.path.join(project_dir, f"combined_polished{s_part}.md")
            filename = f"{name}_combined_polished{s_part}.md"
        elif file_type == "analysis":
            path = os.path.join(project_dir, f"story_analysis{s_part}.md")
            filename = f"{name}_story_analysis{s_part}.md"
        else:
            return jsonify({"error": "Invalid file type"}), 400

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
        
        prefixes = [
            "combined_original",
            "combined_polished",
            "story_analysis"
        ]
        
        deleted = False
        try:
            if os.path.exists(project_dir):
                for fname in os.listdir(project_dir):
                    if any(fname.startswith(prefix) for prefix in prefixes) and fname.endswith(".md"):
                        path = os.path.join(project_dir, fname)
                        os.remove(path)
                        deleted = True
            
            from pipeline.image_prompts import prune
            prune(project_dir)
            return jsonify({"status": "ok", "deleted": deleted})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
