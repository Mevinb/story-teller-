"""Projects, story state, premise, chapters, world bible, exports and analysis.

Routes are registered on the Flask app directly (endpoint names are unchanged).
Shared state and helpers are read through ``server`` (the ``app`` module) at
request time, so runtime changes and test patches of ``app.*`` keep applying.
"""
import os
import json
import re

from flask import request, jsonify, Response
import config
import logger as sys_logger
from pipeline.orchestrator import normalize_project_name
from pipeline.project_lock import ProjectBusy, project_guard

logger = sys_logger.get_logger("api")


def register(app, server):
    @app.get("/api/project/<name>/activity")
    def project_activity(name):
        """Allow a refreshed browser to reconnect without starting another job."""
        name = normalize_project_name(name)
        with server._generation_lock:
            return jsonify({
                "generation": name in server._active_pipelines,
                "combine": name in server._active_combines,
                "manual": name in server._manual_sessions,
            })

    # ─── API: Projects ────────────────────────────────────────────
    @app.route("/api/projects", methods=["GET"])
    def list_projects():
        projects = []
        if os.path.exists(config.PROJECTS_DIR):
            for name in sorted(os.listdir(config.PROJECTS_DIR)):
                state_path = os.path.join(config.PROJECTS_DIR, name, "state.json")
                if os.path.exists(state_path):
                    try:
                        with open(state_path, encoding="utf-8") as f:
                            state = json.load(f)
                    except (OSError, json.JSONDecodeError):
                        logger.warning("Skipping unreadable project state: %s", state_path)
                        continue
                    meta = state.get("metadata", {})
                    # Calculate total chapters and word count from disk and state
                    chap_dir = os.path.join(config.PROJECTS_DIR, name, "chapters")
                    chap_files = []
                    if os.path.exists(chap_dir):
                        chap_files = [f for f in os.listdir(chap_dir) if f.startswith("chapter_") and (f.endswith(".md") or f.endswith(".txt"))]

                    committed_chapters = int(meta.get("current_chapter", 0) or 0)
                    total_chapters = min(len(chap_files), committed_chapters) if chap_files else committed_chapters
                    word_cnt = meta.get("word_count", 0)
                    if not word_cnt and os.path.exists(chap_dir):
                        for f in chap_files:
                            try:
                                with open(os.path.join(chap_dir, f), encoding="utf-8") as cf:
                                    word_cnt += len(cf.read().split())
                            except Exception:
                                pass

                    projects.append({
                        "name": name,
                        "title": meta.get("title") or name.replace("_", " ").title(),
                        "genre": meta.get("genre", "Fiction"),
                        "premise": meta.get("premise", ""),
                        "setting": meta.get("setting", ""),
                        "themes": meta.get("themes", []),
                        "current_chapter": meta.get("current_chapter", total_chapters),
                        "total_chapters": total_chapters,
                        "total_scenes": meta.get("total_scenes_written", 0),
                        "characters": list(state.get("characters", {}).keys()),
                        "word_count": word_cnt,
                        "created_at": meta.get("created_at", ""),
                    })
        return jsonify({"projects": projects, "total": len(projects)})

    @app.route("/api/project/create", methods=["POST"])
    def create_project():
        data = request.json or {}
        title = (data.get("title", "Untitled") or "Untitled").strip()[:120]
        genre = data.get("genre", "fiction")
        premise = (data.get("premise", "") or "").strip()[:250000]
        characters = data.get("characters", {})
        themes = data.get("themes", [])
        setting = (data.get("setting", "") or "").strip()[:10000]

        project_name = normalize_project_name(title)
        try:
            # Check and initialize under the shared operation lock so two
            # simultaneous requests cannot both reset the same project.
            with server._generation_lock, project_guard(config.PROJECTS_DIR, project_name):
                state_path = os.path.join(config.PROJECTS_DIR, project_name, "state.json")
                if os.path.exists(os.path.dirname(state_path)):
                    return jsonify({
                        "status": "error",
                        "error": f"A project named '{project_name}' already exists",
                    }), 409
                pipeline = server._storage_pipeline(project_name)
                state = pipeline.create_project(
                    title=title, genre=genre, premise=premise,
                    characters=characters, themes=themes, setting=setting,
                )
                from pipeline import manga_library
                manga_library.publish_generated(os.path.dirname(state_path))
            return jsonify({"status": "ok", "project": project_name, "state": state})
        except ProjectBusy as e:
            return jsonify({"status": "error", "error": str(e)}), 409
        except Exception as e:
            return jsonify({"status": "error", "error": str(e)}), 500

    @app.route("/api/project/<name>", methods=["GET"])
    def get_project(name):
        name = normalize_project_name(name)
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        state_path = os.path.join(project_dir, "state.json")

        if not os.path.exists(state_path):
            return jsonify({"error": f"Project '{name}' not found"}), 404

        try:
            with open(state_path, encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            return jsonify({"error": f"Cannot read project state: {e}"}), 500

        meta = state.get("metadata", {})
        info = {
            "name": name,
            "title": meta.get("title", name),
            "genre": meta.get("genre", ""),
            "current_chapter": meta.get("current_chapter", 0),
            "total_scenes": meta.get("total_scenes_written", 0),
        }

        combine_data = None
        polished_path = os.path.join(project_dir, "combined_polished.md")
        analysis_path = os.path.join(project_dir, "story_analysis.md")
        original_path = os.path.join(project_dir, "combined_original.md")

        if os.path.exists(polished_path) and os.path.exists(analysis_path):
            try:
                with open(polished_path, "r", encoding="utf-8") as f:
                    polished_text = f.read()
                with open(analysis_path, "r", encoding="utf-8") as f:
                    analysis_text = f.read()
                original_chars = os.path.getsize(original_path) if os.path.exists(original_path) else 0

                combine_data = {
                    "analysis": analysis_text,
                    "revised": polished_text,
                    "original_chars": original_chars,
                    "revised_chars": len(polished_text),
                    "model": "Previously Combined"
                }
            except Exception as e:
                logger.warning("Could not read combine data for %s: %s", name, e)

        return jsonify({"info": info, "state": state, "combine_data": combine_data})

    @app.route("/api/project/<name>/state", methods=["GET"])
    def get_project_state(name):
        name = normalize_project_name(name)
        state_path = os.path.join(config.PROJECTS_DIR, name, "state.json")
        if not os.path.exists(state_path):
            return jsonify({"error": f"Project '{name}' not found"}), 404
        try:
            with open(state_path, encoding="utf-8") as f:
                state = json.load(f)
            return jsonify({"state": state})
        except (OSError, json.JSONDecodeError) as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/state", methods=["PUT"])
    def update_project_state(name):
        name = normalize_project_name(name)
        if not server._claim_maintenance(name):
            return server._busy_response(name)
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            updates = request.json or {}
            pipeline.state_manager.apply_state_update(
                updates,
                replace_characters="characters" in updates,
            )
            return jsonify({"status": "ok", "state": pipeline.get_state()})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            server._release_maintenance(name)

    @app.route("/api/premise/generate", methods=["POST"])
    def generate_premise_standalone():
        """
        Standalone premise generator for creating new stories from drafts/notes
        before a project is created.
        """
        try:
            data = request.json or {}
            idea = data.get("idea", data.get("idea_text", ""))
            requested_model = data.get("model")
            mode = data.get("mode", "auto")
            target_chapters = data.get("target_chapters")
            target_beats = data.get("target_beats")
            characters = data.get("characters", {})
            setting = data.get("setting", "")
            themes = data.get("themes", [])

            if target_beats and str(target_beats).lower() not in ("auto", "0", "none", "null", ""):
                try:
                    target_beats = int(target_beats)
                except (ValueError, TypeError):
                    target_beats = None
            else:
                target_beats = None

            if not target_beats and target_chapters:
                try:
                    if str(target_chapters).lower() not in ("auto", "0", "none", "null", ""):
                        target_beats = int(target_chapters) * config.PREMISE_STEPS_PER_CHAPTER
                except (ValueError, TypeError):
                    target_beats = None

            logger.info(
                "Standalone premise request: model=%s, idea_chars=%d, mode=%s, chapters=%s, beats=%s",
                requested_model, len(idea), mode, target_chapters, target_beats
            )
            llm = server._get_llm_for_premise(requested_model)

            result = server.PremiseArchitect.generate(
                idea_text=idea,
                mode=mode,
                target_beats=target_beats,
                characters=characters,
                setting=setting,
                themes=themes,
                llm=llm,
            )
            logger.info(
                "Standalone premise success: title=%r, beats=%d, characters=%d, genre=%s",
                result.get("title", ""),
                len(result.get("steps", [])),
                len(result.get("characters", {})),
                result.get("genre", ""),
            )
            return jsonify(result)
        except Exception as e:
            return server._handle_llm_exception(e, "Error in generate_premise_standalone")

    @app.route("/api/project/<name>/premise/generate", methods=["POST"])
    def generate_premise(name):
        name = normalize_project_name(name)
        try:
            data = request.json or {}
            characters, setting, themes = server._premise_request_context(name, data)
            idea = data.get("idea", data.get("idea_text", ""))
            requested_model = data.get("model")
            mode = data.get("mode", "auto")
            target_chapters = data.get("target_chapters")
            target_beats = data.get("target_beats")
            if target_beats and str(target_beats).lower() not in ("auto", "0", "none", "null", ""):
                try:
                    target_beats = int(target_beats)
                except (ValueError, TypeError):
                    target_beats = None
            else:
                target_beats = None

            if not target_beats and target_chapters:
                try:
                    if str(target_chapters).lower() not in ("auto", "0", "none", "null", ""):
                        target_beats = int(target_chapters) * config.PREMISE_STEPS_PER_CHAPTER
                except (ValueError, TypeError):
                    target_beats = None

            logger.info(
                "Project premise request [%s]: model=%s, idea_chars=%d, mode=%s",
                name, requested_model, len(idea), mode
            )
            llm = server._get_llm_for_premise(requested_model)

            result = server.PremiseArchitect.generate(
                idea_text=idea,
                mode=mode,
                target_beats=target_beats,
                characters=characters,
                setting=setting,
                themes=themes,
                llm=llm,
            )
            logger.info(
                "Project premise success [%s]: title=%r, beats=%d, characters=%d",
                name,
                result.get("title", ""),
                len(result.get("steps", [])),
                len(result.get("characters", {})),
            )

            # Auto-apply extracted lore if requested or if Story Bible is currently empty
            if data.get("apply_to_bible"):
                try:
                    pipeline = server._storage_pipeline(name)
                    pipeline.load_project()
                    updates = {}
                    if result.get("characters"):
                        updates["characters"] = result["characters"]
                    meta_updates = {}
                    if result.get("setting"):
                        meta_updates["setting"] = result["setting"]
                    if result.get("themes"):
                        meta_updates["themes"] = result["themes"]
                    if meta_updates:
                        updates["metadata"] = meta_updates
                    if updates:
                        pipeline.state_manager.apply_state_update(updates, replace_characters=False)
                except Exception as ex:
                    logger.warning(f"Could not auto-apply extracted lore to state: {ex}")

            return jsonify(result)
        except Exception as e:
            return server._handle_llm_exception(e, f"Error in generate_premise [{name}]")

    @app.route("/api/project/<name>/premise/refine", methods=["POST"])
    def refine_premise(name):
        name = normalize_project_name(name)
        try:
            data = request.json or {}
            steps = data.get("steps", [])
            characters, setting, themes = server._premise_request_context(name, data)
            requested_model = data.get("model")

            llm = server._get_llm_for_premise(requested_model)
            refined_steps = server.PremiseArchitect.refine(
                steps=steps,
                characters=characters,
                setting=setting,
                themes=themes,
                llm=llm,
            )
            return jsonify({"status": "ok", "steps": refined_steps})
        except Exception as e:
            return server._handle_llm_exception(e, f"Error in refine_premise [{name}]")

    @app.route("/api/project/<name>/premise/expand", methods=["POST"])
    def expand_premise(name):
        name = normalize_project_name(name)
        try:
            data = request.json or {}
            steps = data.get("steps", [])
            characters, setting, themes = server._premise_request_context(name, data)
            requested_model = data.get("model")
            target_beats = data.get("target_beats")

            llm = server._get_llm_for_premise(requested_model)
            expanded_steps = server.PremiseArchitect.expand(
                steps=steps,
                characters=characters,
                setting=setting,
                themes=themes,
                target_beats=target_beats,
                llm=llm,
            )
            return jsonify({"status": "ok", "steps": expanded_steps})
        except Exception as e:
            return server._handle_llm_exception(e, f"Error in expand_premise [{name}]")

    # ─── API: Chapters ────────────────────────────────────────────
    @app.route("/api/project/<name>/chapters", methods=["GET"])
    def list_chapters(name):
        name = normalize_project_name(name)
        chapters_dir = os.path.join(config.PROJECTS_DIR, name, "chapters")
        chapters = []
        committed_chapter = 0
        state_path = os.path.join(config.PROJECTS_DIR, name, "state.json")
        try:
            with open(state_path, encoding="utf-8") as state_file:
                committed_chapter = int(
                    json.load(state_file).get("metadata", {}).get("current_chapter", 0)
                )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
        
        # Track which chapters we've already seen as completed
        seen_nums = set()
        
        if os.path.exists(chapters_dir):
            # 1. Completed chapters
            for f in sorted(os.listdir(chapters_dir)):
                match = server._CHAPTER_FILE_RE.match(f)
                if not match:
                    continue
                num = int(match.group(1))
                if num > committed_chapter:
                    continue
                seen_nums.add(num)
                path = os.path.join(chapters_dir, f)
                with open(path, encoding="utf-8") as fh:
                    content = fh.read()
                words = len(content.split())
                chapters.append({
                    "number": num,
                    "num": num,
                    "title": f"Chapter {num}",
                    "filename": f,
                    "words": words,
                    "status": "completed"
                })
            
            # 2. WIP chapters
            wip_re = re.compile(r"^\.wip_chapter_(\d{3,})\.json$")
            for f in sorted(os.listdir(chapters_dir)):
                match = wip_re.match(f)
                if not match:
                    continue
                num = int(match.group(1))
                if num in seen_nums and num <= committed_chapter:
                    continue
                
                path = os.path.join(chapters_dir, f)
                try:
                    with open(path, encoding="utf-8") as fh:
                        wip_data = json.load(fh)
                    scenes = wip_data.get("completed_scenes", [])
                    words = sum(len(s.get("text", "").split()) for s in scenes)
                    chapters.append({
                        "number": num,
                        "num": num,
                        "title": f"Chapter {num} (In Progress)",
                        "filename": f,
                        "words": words,
                        "status": "writing",
                        "scenes_completed": len(scenes),
                        "scenes_total": len(wip_data.get("scene_plans", []))
                    })
                except Exception:
                    continue

        # Sort by number
        chapters.sort(key=lambda x: x["number"])
        return jsonify({"chapters": chapters})

    @app.route("/api/project/<name>/chapter/<int:num>", methods=["GET"])
    def read_chapter(name, num):
        name = normalize_project_name(name)
        chapters_dir = os.path.join(config.PROJECTS_DIR, name, "chapters")
        chapter_path = os.path.join(chapters_dir, f"chapter_{num:03d}.md")
        if not os.path.exists(chapter_path):
            chapter_path = os.path.join(chapters_dir, f"chapter_{num:03d}.txt")
        if not os.path.exists(chapter_path):
            wip_path = os.path.join(chapters_dir, f".wip_chapter_{num:03d}.json")
            if not os.path.exists(wip_path):
                return jsonify({"error": "Chapter not found"}), 404
            try:
                with open(wip_path, encoding="utf-8") as handle:
                    wip = json.load(handle)
                title = wip.get("chapter_plan", {}).get("chapter_title", f"Chapter {num}")
                scenes = wip.get("completed_scenes", [])
                text = "\n\n* * *\n\n".join(
                    str(scene.get("text", "")) if isinstance(scene, dict) else str(scene)
                    for scene in scenes
                )
                return jsonify({
                    "chapter": num,
                    "content": f"# Chapter {num}: {title}\n\n{text}".strip(),
                    "title": f"{title} (In Progress)",
                    "status": "writing",
                })
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                return jsonify({"error": f"Cannot read chapter checkpoint: {error}"}), 500
        try:
            with open(chapter_path, encoding="utf-8") as f:
                text = f.read()
            return jsonify({"chapter": num, "content": text, "title": f"Chapter {num}"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/chapter/<int:num>", methods=["PUT"])
    def update_chapter(name, num):
        """Update the content of a chapter (direct text editing from reader)."""
        name = normalize_project_name(name)
        data = request.json or {}
        content = (data.get("content", "") or "").strip()
        if not content:
            return jsonify({"error": "content is required and cannot be empty"}), 400
        if not server._claim_maintenance(name):
            return server._busy_response(name)
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            result = pipeline.update_chapter_content(num, content)
            from pipeline.image_prompts import prune
            from pipeline.manga import prune as prune_manga
            prune(pipeline.project_dir)
            prune_manga(pipeline.project_dir)
            return jsonify({"status": "ok", **result})
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 404
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            server._release_maintenance(name)

    @app.route("/api/project/<name>/chapters/delete", methods=["POST"])
    def delete_chapters(name):
        """
        Delete chapter N and all later chapters, then sync state/WIP/vector memory.
        Body: {"from_chapter": <int>} (alias: "chapter")
        """
        name = normalize_project_name(name)
        data = request.json or {}
        from_chapter = data.get("from_chapter", data.get("chapter"))
        try:
            from_chapter = int(from_chapter)
        except (TypeError, ValueError):
            return jsonify({"error": "from_chapter must be an integer >= 1"}), 400
        if from_chapter < 1:
            return jsonify({"error": "from_chapter must be >= 1"}), 400
        if not server._claim_maintenance(name):
            return server._busy_response(name)

        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            result = pipeline.delete_chapters_from(from_chapter)
            from pipeline.image_prompts import prune
            from pipeline.manga import prune as prune_manga
            prune(pipeline.project_dir)
            prune_manga(pipeline.project_dir)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            server._release_maintenance(name)

    # ─── API: Project Management ──────────────────────────────────
    @app.route("/api/project/<name>/delete", methods=["POST"])
    def delete_project(name):
        name = normalize_project_name(name)
        if not server._claim_maintenance(name):
            return server._busy_response(name)
        try:
            deleted = server.PipelineOrchestrator.delete_project(name)
            if deleted:
                return jsonify({"status": "ok"})
            return jsonify({"error": "Project not found"}), 404
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            server._release_maintenance(name)

    @app.route("/api/project/<name>/reset", methods=["POST"])
    def reset_project(name):
        """Reset generated content (chapters, plot, vectors) while keeping user data."""
        name = normalize_project_name(name)
        if not server._claim_maintenance(name):
            return server._busy_response(name)
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            pipeline.state_manager.reset_generated()
            pipeline.vector_store.prune_chapters(0)
            # Chapters are gone, so every prose-keyed cache is now stale.
            # User manga data (cast sheet, reference images, style) survives.
            from pipeline.image_prompts import prune
            from pipeline.manga import prune as prune_manga
            prune(pipeline.project_dir)
            prune_manga(pipeline.project_dir)
            batch_path = os.path.join(pipeline.project_dir, "manga", "batch.json")
            if os.path.isfile(batch_path):
                os.remove(batch_path)
            return jsonify({"status": "ok", "message": "Generated content cleared"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            server._release_maintenance(name)

    @app.route("/api/project/<name>/export", methods=["GET"])
    def export_project(name):
        name = normalize_project_name(name)
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            content = pipeline.export_full_story()
            return Response(
                content,
                mimetype="text/markdown",
                headers={
                    "Content-Disposition": f"attachment; filename={name}_full_story.md",
                },
            )
        except Exception as e:
            return jsonify({"error": str(e)}), 404

    # ─── Phase 5: World Bible API ──────────────────────────────────────
    @app.route("/api/project/<name>/world-bible", methods=["POST"])
    def generate_world_bible(name):
        """Generate or regenerate the World Bible for a project."""
        name = normalize_project_name(name)
        data = request.json or {}
        use_llm = bool(data.get("use_llm", False))
        max_chapters = int(data.get("max_chapters", 999))
        try:
            pipeline = (
                server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
                if use_llm else server._storage_pipeline(name)
            )
            pipeline.load_project()
            result = pipeline.generate_world_bible(
                use_llm=use_llm,
                max_chapters=max_chapters,
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/world-bible", methods=["GET"])
    def get_world_bible(name):
        """Read an existing World Bible for a project (JSON index)."""
        name = normalize_project_name(name)
        project_dir = os.path.join(config.PROJECTS_DIR, name)
        json_path = os.path.join(project_dir, "world_bible.json")
        md_path = os.path.join(project_dir, "world_bible.md")
        if not os.path.exists(json_path):
            return jsonify({"error": "World Bible not generated yet. POST to /world-bible first."}), 404
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            md_content = ""
            if os.path.exists(md_path):
                with open(md_path, encoding="utf-8") as f:
                    md_content = f.read()
            return jsonify({"world_bible": data, "markdown": md_content})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ─── Phase 5: Story Export API ─────────────────────────────────────
    @app.route("/api/project/<name>/export-story", methods=["POST"])
    def export_story(name):
        """Export the story to a distributable format (md, txt, epub, all)."""
        name = normalize_project_name(name)
        data = request.json or {}
        fmt = str(data.get("format", "md")).lower()
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            result = pipeline.export_story(fmt=fmt)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/project/<name>/export/download", methods=["GET"])
    def download_export(name):
        """
        Download a file produced by /export-story.
        Query: ?file=<basename> — restricted to .md/.txt/.epub inside the project dir.
        """
        name = normalize_project_name(name)
        file_name = request.args.get("file", "")
        # Only bare filenames, no traversal
        if not file_name or os.path.basename(file_name) != file_name:
            return jsonify({"error": "Invalid file name"}), 400
        if not file_name.lower().endswith((".md", ".txt", ".epub")):
            return jsonify({"error": "Invalid file type"}), 400

        project_dir = os.path.join(config.PROJECTS_DIR, name)
        path = os.path.join(project_dir, file_name)
        if not os.path.isfile(path):
            return jsonify({"error": "File not found. Run the export first."}), 404

        mimetypes = {
            ".md": "text/markdown",
            ".txt": "text/plain",
            ".epub": "application/epub+zip",
        }
        ext = file_name.lower().rsplit(".", 1)[-1]
        with open(path, "rb") as f:
            content = f.read()
        return Response(
            content,
            mimetype=mimetypes[f".{ext}"],
            headers={"Content-Disposition": f"attachment; filename={file_name}"},
        )

    # ─── Phase 3: Scene Quality Score API ──────────────────────────────
    @app.route("/api/project/<name>/score-scene", methods=["POST"])
    def score_scene(name):
        """
        Score a scene text across coherence, pacing, voice, and temporal dimensions.
        Body: {"scene_text": "...", "scene": {...}, "previous_ending": "..."}
        """
        name = normalize_project_name(name)
        data = request.json or {}
        scene_text = str(data.get("scene_text", ""))
        scene = data.get("scene", {})
        previous_ending = str(data.get("previous_ending", ""))
        if not scene_text:
            return jsonify({"error": "scene_text is required"}), 400
        try:
            pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
            pipeline.load_project()
            result = pipeline.score_scene(
                scene_text=scene_text,
                scene=scene,
                previous_ending=previous_ending,
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ─── Phase C: Branch Options API ───────────────────────────────────
    @app.route("/api/project/<name>/branch-options", methods=["POST"])
    def branch_options(name):
        """
        Propose distinct directions for the NEXT chapter.
        Body: {"count": 3, "direction_hint": "..."} (both optional)
        """
        name = normalize_project_name(name)
        data = request.json or {}
        count = int(data.get("count", 3))
        direction_hint = str(data.get("direction_hint", "") or "")
        try:
            pipeline = server.PipelineOrchestrator(name, **server._current_pipeline_kwargs())
            pipeline.load_project()
            result = pipeline.generate_branch_options(
                count=count,
                direction_hint=direction_hint,
            )
            code = 200 if result.get("status") == "ok" else 502
            return jsonify(result), code
        except Exception as e:
            logger.exception("Error in branch_options")
            return jsonify({"error": str(e)}), 500

    # ─── Phase C: Continuity Report API ────────────────────────────────
    @app.route("/api/project/<name>/continuity", methods=["GET"])
    def continuity_report(name):
        """
        Deterministic continuity overview: threads, seeds, characters,
        motifs, and warnings. No LLM involved.
        """
        name = normalize_project_name(name)
        try:
            pipeline = server._storage_pipeline(name)
            pipeline.load_project()
            return jsonify(pipeline.continuity_report())
        except Exception as e:
            logger.exception("Error in continuity_report")
            return jsonify({"error": str(e)}), 500
