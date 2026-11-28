"""Manual (scene-by-scene) chapter writing sessions.

Mixin for :class:`pipeline.orchestrator.PipelineOrchestrator`; relies on its
attributes (state_manager, project_dir, models, agents, _emit/_log).
"""
import os
import logging
import shutil
import re
from datetime import datetime

import config
from memory.evolution_engine import evolve_after_scene
from pipeline.errors import PipelineCancelledError
from pipeline.orchestrator_shared import _CHAPTER_FILE_RE, MANUAL_SCENE_ENHANCER_SYSTEM, MANUAL_SCENE_ENHANCER_PROMPT

# Same logger name as before the split so log filtering is unchanged.
logger = logging.getLogger("pipeline.orchestrator")


class ManualModeMixin:
    @staticmethod
    def _normalize_text_list(value) -> list[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            return [chunk.strip() for chunk in re.split(r"[\n;,]", value) if chunk.strip()]
        return []

    @staticmethod
    def _event_tokens(text: str) -> set[str]:
        return {
            token for token in re.findall(r"[a-z0-9']+", str(text or "").lower())
            if len(token) > 3 and token not in {
                "then", "after", "before", "during", "while", "with", "from", "into",
                "they", "them", "this", "that", "their", "scene", "event", "chapter",
            }
        }

    @classmethod
    def _event_matches_brief(cls, event_text: str, brief_text: str) -> bool:
        event_norm = re.sub(r"\s+", " ", str(event_text or "").strip().lower())
        brief_norm = re.sub(r"\s+", " ", str(brief_text or "").strip().lower())
        if not event_norm or not brief_norm:
            return False
        if event_norm in brief_norm or brief_norm in event_norm:
            return True
        event_tokens = cls._event_tokens(event_norm)
        brief_tokens = cls._event_tokens(brief_norm)
        if not event_tokens or not brief_tokens:
            return False
        return len(event_tokens & brief_tokens) >= 2

    @classmethod
    def _manual_brief_beats(cls, scene_brief: str) -> list[str]:
        """Split a manual scene brief into user-authored beats without inventing structure."""
        brief = str(scene_brief or "").strip()
        if not brief:
            return []

        # Users commonly enter manual scene beats as comma/newline/semicolon-separated phrases.
        # Avoid splitting on plain "and" because character pairs like "Rosna and Royce" matter.
        raw_beats = re.split(r"[\n;,]+|\s+(?:then|after that|afterwards|next)\s+", brief, flags=re.IGNORECASE)
        beats = [re.sub(r"\s+", " ", beat).strip(" .") for beat in raw_beats]
        beats = [beat for beat in beats if beat]
        return beats or [brief]

    @staticmethod
    def _coerce_manual_scene_type(raw_type: str, idx: int, total: int) -> str:
        allowed = {"setup", "build_tension", "peak", "resolution", "transition"}
        candidate = str(raw_type or "").strip().lower().replace(" ", "_")
        if candidate in allowed:
            return candidate
        if idx == 0:
            return "setup"
        if idx >= total - 1:
            return "resolution"
        return "build_tension"

    def _active_planning_model(self):
        if self._backend == "groq" and getattr(self, "architect", None) is not None:
            return self.architect.model
        if self._backend in {"groq", "gemini"} and self.cloud_model:
            return self.cloud_model
        model = self.local_model
        self._install_cancel_hook(model)
        return model

    def _enhance_manual_scene(
        self,
        chapter_title: str,
        scene_number: int,
        scene_brief: str,
        pacing: str,
        context: str,
        character_names: list[str],
        previous_scenes_summary: str = "",
    ) -> dict:
        model = self._active_planning_model()
        prompt = MANUAL_SCENE_ENHANCER_PROMPT.format(
            chapter_title=chapter_title,
            scene_number=scene_number,
            scene_brief=scene_brief,
            pacing=pacing,
            character_names=", ".join(character_names) if character_names else "None specified",
            previous_scenes_summary=previous_scenes_summary or "None (this is the first scene).",
            context=context[:10000],
        )
        schema = {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "summary": {"type": "string"},
                "characters_present": {"type": "array", "items": {"type": "string"}},
                "location": {"type": "string"},
                "mood": {"type": "string"},
                "key_events": {"type": "array", "items": {"type": "string"}},
                "dialogue_notes": {"type": "string"},
                "sensory_details": {"type": "string"},
                "word_target": {"type": "integer"},
            },
            "required": ["summary", "key_events"],
        }
        if self._cancelled or self._scene_cancelled:
            raise PipelineCancelledError("Scene enhancement cancelled by user")
        response = model.generate_with_retry(
            prompt=prompt,
            system=MANUAL_SCENE_ENHANCER_SYSTEM,
            schema=schema,
            temperature=config.AGENT_TEMPERATURES["planner"],
            max_tokens=1200 if self._backend in {"groq", "gemini"} else None,
        )
        if self._cancelled or self._scene_cancelled:
            raise PipelineCancelledError("Scene enhancement cancelled by user")
        parsed = response.as_json() if response else None
        if not isinstance(parsed, dict):
            parsed = {}

        summary = str(parsed.get("summary", "")).strip() or scene_brief
        key_events = self._normalize_text_list(parsed.get("key_events"))
        if not key_events:
            key_events = [summary]
        brief = str(scene_brief or "").strip()
        required_beats = self._manual_brief_beats(brief)
        missing_beats = [
            beat for beat in required_beats
            if not any(self._event_matches_brief(event, beat) for event in key_events)
        ]
        if missing_beats:
            key_events = missing_beats + key_events
        if required_beats:
            # Keep the user's exact beat order at the front so later planning prose cannot
            # accidentally turn an introduction into off-page backstory.
            ordered_events = []
            seen_event_keys = set()
            for event in required_beats + key_events:
                event_key = re.sub(r"[^a-z0-9']+", " ", str(event).lower()).strip()
                if event_key and event_key not in seen_event_keys:
                    ordered_events.append(event)
                    seen_event_keys.add(event_key)
            key_events = ordered_events
        characters_present = self._normalize_text_list(parsed.get("characters_present"))
        if not characters_present and character_names:
            characters_present = character_names[:1]
        location = str(parsed.get("location", "")).strip() or "Primary story location"
        mood = str(parsed.get("mood", "")).strip() or pacing
        dialogue_notes = str(parsed.get("dialogue_notes", "")).strip()
        sensory_details = str(parsed.get("sensory_details", "")).strip()
        try:
            word_target = int(parsed.get("word_target", 0))
        except (TypeError, ValueError):
            word_target = 0
        if word_target <= 0:
            word_target = 600
        word_target = max(config.WORDS_PER_SCENE_MIN, min(word_target, config.WORDS_PER_SCENE_MAX))

        return {
            "scene_number": scene_number,
            "type": str(parsed.get("type", "")),
            "summary": summary,
            "characters_present": characters_present,
            "location": location,
            "mood": mood,
            "key_events": key_events,
            "original_user_brief": brief,
            "required_beats": required_beats,
            "dialogue_notes": dialogue_notes,
            "sensory_details": sensory_details,
            "word_target": word_target,
        }

    def _build_manual_chapter_spec(
        self,
        chapter_num: int,
        chapter_title: str,
        scene_briefs: list[str],
        pacing: str,
        state: dict,
    ) -> dict:
        previous_chapter_ending = self._previous_chapter_ending(chapter_num)
        context = self._append_continuity_anchor(
            self.state_manager.get_context_window(include_premise=False),
            previous_chapter_ending,
        )
        context = self._append_character_introduction_anchor(context, chapter_num, state)
        context = self._append_premise_step_anchor(context, chapter_num, state)

        seen_names = set()
        character_names = []
        for name in state.get("characters", {}).keys():
            key = str(name).lower()
            if key not in seen_names:
                seen_names.add(key)
                character_names.append(name)

        scenes = []
        for idx, brief in enumerate(scene_briefs):
            self._emit("status", f"Enhancing manual scene {idx + 1}/{len(scene_briefs)}...")
            # Build summary of previously enhanced scenes for continuity
            prev_summaries = "\n".join(
                f"Scene {i + 1}: {s.get('summary', '')[:120]}"
                for i, s in enumerate(scenes)
            ) if scenes else ""
            scene = self._enhance_manual_scene(
                chapter_title=chapter_title,
                scene_number=idx + 1,
                scene_brief=brief,
                pacing=pacing,
                context=context,
                character_names=character_names,
                previous_scenes_summary=prev_summaries,
            )
            scene["type"] = self._coerce_manual_scene_type(
                scene.get("type", ""),
                idx,
                len(scene_briefs),
            )
            scenes.append(scene)

        chapter_key_events = [scene.get("summary", "") for scene in scenes if scene.get("summary")]
        chapter_plan = {
            "chapter_number": chapter_num,
            "chapter_title": chapter_title,
            "plot_direction": "Manual chapter plan provided by user scene briefs.",
            "character_arcs": {
                name: f"{name} progresses through user-directed chapter beats."
                for name in character_names
            },
            "key_events": chapter_key_events,
            "constraints": [
                "Manual mode: preserve user-provided scene intent and sequence.",
            ],
            "tone": pacing,
            "estimated_scenes": len(scenes),
            "unresolved_threads_to_address": [],
            "new_threads_to_introduce": [],
        }
        return {"chapter_plan": chapter_plan, "scenes": scenes}

    def generate_chapter_manual(
        self,
        chapter_title: str,
        scene_briefs: list[str],
        pacing: str = "moderate",
    ) -> dict:
        cleaned_title = str(chapter_title or "").strip()
        briefs = [str(scene).strip() for scene in (scene_briefs or []) if str(scene).strip()]
        if not cleaned_title:
            raise ValueError("chapter_title is required for manual generation")
        if not briefs:
            raise ValueError("At least one non-empty scene brief is required")

        state = self.state_manager.load()
        chapter_num = state["metadata"]["current_chapter"] + 1
        manual_spec = self._build_manual_chapter_spec(
            chapter_num=chapter_num,
            chapter_title=cleaned_title,
            scene_briefs=briefs,
            pacing=pacing,
            state=state,
        )
        return self.generate_chapter(pacing=pacing, manual_spec=manual_spec)

    def start_manual_session(
        self,
        chapter_title: str,
        pacing: str = "moderate",
    ) -> dict:
        """
        Start an interactive manual chapter session.
        Returns a session dict that must be passed to generate_manual_scene().
        """
        cleaned_title = str(chapter_title or "").strip()
        if not cleaned_title:
            raise ValueError("chapter_title is required")

        self.state_manager.normalize_character_traits()
        state = self.state_manager.load()
        chapter_num = state["metadata"]["current_chapter"] + 1

        # Build context for the chapter
        previous_chapter_ending = self._previous_chapter_ending(chapter_num)
        context = self._append_continuity_anchor(
            self.state_manager.get_context_window(include_premise=False),
            previous_chapter_ending,
        )
        context = self._append_character_introduction_anchor(context, chapter_num, state)
        context = self._append_premise_step_anchor(context, chapter_num, state)

        # Gather character names
        seen_names = set()
        character_names = []
        for name in state.get("characters", {}).keys():
            key = str(name).lower()
            if key not in seen_names:
                seen_names.add(key)
                character_names.append(name)

        # Set genre on writer/editor
        genre = state.get("metadata", {}).get("genre", "")
        if hasattr(self, "writer"):
            self.writer.set_genre(genre)
        if hasattr(self, "editor"):
            self.editor.set_genre(genre)

        session = {
            "chapter_num": chapter_num,
            "chapter_title": cleaned_title,
            "pacing": pacing,
            "context": context,
            "character_names": character_names,
            "previous_ending": previous_chapter_ending or "",
            "completed_scenes": [],
            "completed_scene_plans": [],
            "scene_counter": 0,
            "trace_entries": [],
            "log_entries": [],
            "step_counter": {"steps": 0},
            "estimated_tokens_used": 0,
        }

        self._emit("chapter_start", {"chapter": chapter_num})
        self._log(
            f"═══ Starting Manual Chapter {chapter_num}: \"{cleaned_title}\" ═══",
            level="header",
            details={"pacing": pacing, "project": self.project_name, "mode": "interactive_manual"},
        )

        return session

    def resume_manual_chapter(self, chapter_num: int) -> dict:
        """
        Resume an existing chapter by converting it back into an active manual session.
        This rolls back the story state and vector store to before this chapter was finalized.
        """
        chapter_num = int(chapter_num)
        if chapter_num < 1:
            raise ValueError("Chapter number must be >= 1")

        state = self.state_manager.load()

        # Validate the target before changing state or semantic memory.
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        if not os.path.exists(chapter_path):
            raise FileNotFoundError(f"Chapter {chapter_num} file not found.")
        with open(chapter_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Later chapter files are incompatible with the resumed timeline. Keep
        # them recoverable instead of leaving them to be exported or overwritten.
        future_files = []
        for filename in os.listdir(self.chapters_dir):
            match = _CHAPTER_FILE_RE.match(filename)
            if match and int(match.group(1)) > chapter_num:
                future_files.append(filename)
        if future_files:
            archive_dir = os.path.join(
                self.project_dir,
                "resume_backups",
                datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            )
            os.makedirs(archive_dir, exist_ok=True)
            for filename in future_files:
                shutil.move(
                    os.path.join(self.chapters_dir, filename),
                    os.path.join(archive_dir, filename),
                )
        
        # Calculate total scenes written up to chapter_num - 1
        total_scenes_written = 0
        separator = "\n\n* * *\n\n"
        for i in range(1, chapter_num):
            path = os.path.join(self.chapters_dir, f"chapter_{i:03d}.md")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    total_scenes_written += len(content.split(separator))

        # Roll back the state and vector store
        self.state_manager.prune_after_chapter(chapter_num - 1, total_scenes_written)
        self.vector_store.prune_chapters(chapter_num - 1)

        # Try to extract the title from the heading
        chapter_title = f"Chapter {chapter_num}"
        if content.startswith("# Chapter"):
            heading = content.split("\n", 1)[0]
            if ":" in heading:
                chapter_title = heading.split(":", 1)[1].strip()

        # Remove the chapter heading from the first scene text
        parts = content.split(separator)
        if parts:
            first_part = parts[0]
            if first_part.startswith("# Chapter"):
                first_part_lines = first_part.split("\n", 2)
                if len(first_part_lines) >= 3 and first_part_lines[0].startswith("# Chapter"):
                    parts[0] = first_part_lines[-1].strip()

        completed_scenes = [p.strip() for p in parts if p.strip()]
        completed_scene_plans = [{"summary": f"Recovered scene {i+1}", "type": "continuation"} for i in range(len(completed_scenes))]

        # Refresh state after prune
        self.state_manager.normalize_character_traits()
        state = self.state_manager.load()

        # Build context
        previous_chapter_ending = self._previous_chapter_ending(chapter_num)
        context = self._append_continuity_anchor(
            self.state_manager.get_context_window(include_premise=False),
            previous_chapter_ending,
        )
        context = self._append_character_introduction_anchor(context, chapter_num, state)
        context = self._append_premise_step_anchor(context, chapter_num, state)

        # Gather character names
        seen_names = set()
        character_names = []
        for name in state.get("characters", {}).keys():
            key = str(name).lower()
            if key not in seen_names:
                seen_names.add(key)
                character_names.append(name)

        # Set genre
        genre = state.get("metadata", {}).get("genre", "")
        self.writer.set_genre(genre)
        self.editor.set_genre(genre)

        session = {
            "chapter_num": chapter_num,
            "chapter_title": chapter_title,
            "pacing": "moderate",
            "context": context,
            "character_names": character_names,
            "previous_ending": self._extract_ending(completed_scenes[-1]) if completed_scenes else (previous_chapter_ending or ""),
            "completed_scenes": completed_scenes,
            "completed_scene_plans": completed_scene_plans,
            "scene_counter": len(completed_scenes),
            "trace_entries": [],
            "log_entries": [],
            "step_counter": {"steps": 0},
            "estimated_tokens_used": 0,
        }

        self._emit("chapter_start", {"chapter": chapter_num})
        self._log(
            f"═══ Resuming Manual Chapter {chapter_num}: \"{chapter_title}\" ═══",
            level="header",
            details={"project": self.project_name, "mode": "resume"},
        )

        return session

    def generate_manual_scene(
        self,
        session: dict,
        scene_brief: str,
    ) -> dict:
        """
        Generate a single scene in an interactive manual session.
        Returns the scene result with text, and mutates the session in-place.
        """
        self._scene_cancelled = False
        brief = str(scene_brief or "").strip()
        if not brief:
            raise ValueError("scene_brief cannot be empty")

        try:
            return self._generate_manual_scene_impl(session, brief)
        except PipelineCancelledError:
            self._log("Manual scene cancelled by user", level="warn")
            return {
                "status": "cancelled",
                "scene_number": session.get("scene_counter", 0) + 1,
            }

    def _generate_manual_scene_impl(
        self,
        session: dict,
        brief: str,
    ) -> dict:
        chapter_num = session["chapter_num"]
        chapter_title = session["chapter_title"]
        pacing = session["pacing"]
        base_context = session["context"]
        character_names = session["character_names"]
        previous_ending = session["previous_ending"]
        trace_entries = session["trace_entries"]
        step_counter = session["step_counter"]
        scene_idx = session["scene_counter"]
        scene_number = scene_idx + 1

        self._log(
            f"Manual scene {scene_number}: enhancing user brief...",
            details={"brief": brief[:120]},
        )

        # ── Build rich previous-scenes summary for the enhancer ──────────
        # Include both the plan summary AND the actual ending of each
        # completed scene so the enhancer knows exactly what was written
        # and can avoid generating repeated content.
        prev_summaries = []
        completed_scenes = session.get("completed_scenes", [])
        completed_plans = session.get("completed_scene_plans", [])
        for i in range(max(len(completed_plans), len(completed_scenes))):
            plan_summary = ""
            plan_location = ""
            if i < len(completed_plans):
                plan_summary = completed_plans[i].get("summary", "")[:120]
                plan_location = completed_plans[i].get("location", "")
            loc_str = f" (Location: {plan_location})" if plan_location else ""
            scene_ending = ""
            if i < len(completed_scenes):
                scene_ending = self._extract_ending(completed_scenes[i], max_chars=200)
            if plan_summary and scene_ending:
                prev_summaries.append(
                    f"Scene {i + 1}{loc_str}: {plan_summary}\n  [Ended with]: \"{scene_ending}\""
                )
            elif plan_summary:
                prev_summaries.append(f"Scene {i + 1}{loc_str}: {plan_summary}")
            elif scene_ending:
                prev_summaries.append(f"Scene {i + 1}{loc_str}: [Ended with]: \"{scene_ending}\"")
        previous_scenes_summary = "\n".join(prev_summaries) if prev_summaries else "None (this is the first scene)."

        # ── Enrich context with completed-scene recap ────────────────────
        # The base session context was captured once at session start. We
        # append a recap of what was actually written so the enhancer and
        # writer don't re-generate already-covered events.
        context = base_context
        if completed_scenes:
            recap_parts = []
            for i, scene_text in enumerate(completed_scenes):
                ending = self._extract_ending(scene_text, max_chars=180)
                plan_sum = ""
                plan_loc = ""
                if i < len(completed_plans):
                    plan_sum = completed_plans[i].get("summary", "")[:100]
                    plan_loc = completed_plans[i].get("location", "")
                label = plan_sum or f"Scene {i + 1}"
                loc_label = f" [at {plan_loc}]" if plan_loc else ""
                recap_parts.append(f"  Scene {i + 1}{loc_label} — {label}: ...{ending}")
            recap_block = "\n".join(recap_parts)
            context = (
                f"{context.rstrip()}\n\n"
                "=== ALREADY WRITTEN IN THIS CHAPTER (do NOT repeat these events) ===\n"
                f"{recap_block}\n"
                "=== END OF ALREADY WRITTEN SCENES ===\n"
                "The next scene must continue FROM where the last scene ended. "
                "Do NOT re-introduce, recap, or re-describe events from the scenes above."
            )

        # Enhance the scene brief (lightly — preserving user intent)
        scene = self._enhance_manual_scene(
            chapter_title=chapter_title,
            scene_number=scene_number,
            scene_brief=brief,
            pacing=pacing,
            context=context,
            character_names=character_names,
            previous_scenes_summary=previous_scenes_summary,
        )
        if self._cancelled or self._scene_cancelled:
            return {"status": "cancelled", "scene_number": scene_number}
        total_known = scene_idx + 1  # Only know about current scene count
        scene["type"] = self._coerce_manual_scene_type(
            scene.get("type", ""),
            scene_idx,
            max(total_known, 2),  # Avoid treating scene 1 as 'resolution'
        )

        self._emit("scenes_planned", {
            "count": scene_number,
            "types": [sp.get("type", "?") for sp in session["completed_scene_plans"]] + [scene["type"]],
        })
        self._log(
            f"Scene {scene_number} enhanced: \"{scene.get('summary', '')[:100]}\"",
            level="success",
            details={
                "type": scene["type"],
                "characters": scene.get("characters_present", []),
                "word_target": scene.get("word_target", 600),
            },
        )

        # Inject continuity metadata so the writer can detect location changes
        # Use the actual plan location of the previous scene if available, otherwise fall back to parsing text.
        prev_plans = session.get("completed_scene_plans", [])
        if prev_plans:
            scene["prev_location"] = prev_plans[-1].get("location", "")
        else:
            scene["prev_location"] = self._extract_scene_location(previous_ending)

        if not scene.get("narrative_bridge"):
            if prev_plans:
                prev_s = prev_plans[-1].get("summary", "")
                if prev_s:
                    scene["narrative_bridge"] = (
                        f"This scene follows directly after: {prev_s[:120]}"
                    )

        # Inject character lifecycle profiles so the writer knows ages
        scene["character_profiles"] = self._build_character_profiles(
            scene, chapter_num
        )

        # Retrieve scene-level context
        self._emit("agent_active", {"agent": "Retriever", "step": f"scene {scene_number}"})
        _cloud = self._backend in {"groq", "gemini"}
        scene_context = self.retriever.retrieve_context(
            scene_plan=scene,
            chapter_num=chapter_num,
            previous_ending=previous_ending,
            top_k=config.CLOUD_TOP_K_RETRIEVAL if _cloud else None,
            max_chars=config.CLOUD_CONTEXT_CHARS if _cloud else None,
        )

        # ── Enrich writer context with completed-scene recap ─────────────
        # The retriever returns generic vector-store context. We append a
        # summary of scenes already written in THIS chapter so the writer
        # can avoid repeating them.
        if completed_scenes:
            scene_recap_parts = []
            for i, st in enumerate(completed_scenes):
                plan_label = ""
                plan_loc = ""
                if i < len(completed_plans):
                    plan_label = completed_plans[i].get("summary", "")[:80]
                    plan_loc = completed_plans[i].get("location", "")
                loc_str = f" [at {plan_loc}]" if plan_loc else ""
                ending_snip = self._extract_ending(st, max_chars=150)
                scene_recap_parts.append(
                    f"  Scene {i + 1}{loc_str} ({plan_label}): ...{ending_snip}"
                )
            scene_context = (
                f"{scene_context.rstrip()}\n\n"
                "=== SCENES ALREADY WRITTEN IN THIS CHAPTER ===\n"
                + "\n".join(scene_recap_parts)
                + "\n=== END ===\n"
                "CRITICAL: Do NOT repeat, recap, or re-describe any of the events above. "
                "Continue the story from where Scene " + str(len(completed_scenes)) + " ended."
            )

        # For scene 2+, use a richer previous_ending from the actual last
        # completed scene text (the session cache may be a shorter extract)
        if completed_scenes:
            previous_ending = self._extract_ending(completed_scenes[-1])

        # Inject character voice guidance into scene context (parity with the
        # auto path so manual scenes keep character voices grounded too)
        voice_guidance = self.voice.build_voice_guidance(
            scene.get("characters_present", []),
            self.state_manager.get_characters(),
        )
        if voice_guidance:
            scene_context = f"{scene_context.rstrip()}\n\n{voice_guidance}\n"

        # Run the full scene graph (writer → critic → decision → editor)
        self._emit("scene_start", {
            "scene": scene_number,
            "total": scene_number,  # Dynamic total in interactive mode
            "type": scene["type"],
        })
        self._log(
            f"─── Scene {scene_number} ({scene['type']}) ───",
            level="header",
            details={
                "summary": scene.get("summary", "")[:120],
                "characters": scene.get("characters_present", []),
            },
        )

        scene_result = self._run_scene_graph(
            chapter_num=chapter_num,
            scene=scene,
            scene_context=scene_context,
            previous_ending=previous_ending,
            trace_entries=trace_entries,
            step_counter=step_counter,
        )

        if scene_result.get("status") == "cancelled":
            return {"status": "cancelled", "scene_number": scene_number}
        if self._cancelled or self._scene_cancelled:
            return {"status": "cancelled", "scene_number": scene_number}

        scene_text = self._sanitize_generated_text(scene_result["scene_text"])
        scene_text = self._remove_repeated_reference_sentences(scene_text, previous_ending)
        scene_text = self._resilient_scene_generation(
            scene_text=scene_text,
            scene=scene,
            chapter_num=chapter_num,
            scene_context=scene_context,
            previous_ending=previous_ending,
            trace_entries=trace_entries,
            step_counter=step_counter,
        )
        if self._cancelled or self._scene_cancelled:
            return {"status": "cancelled", "scene_number": scene_number}

        post_edit_words = len(scene_text.split())
        session["estimated_tokens_used"] += int(post_edit_words * 1.35)

        # Update session state
        session["completed_scenes"].append(scene_text)
        session["completed_scene_plans"].append(scene)
        session["previous_ending"] = self._extract_ending(scene_text)
        session["scene_counter"] = scene_idx + 1
        self._ensure_scene_characters_known(scene)

        # Track the chapter's best-scored passage for the style-anchor
        # ring buffer (recorded at finish_manual_chapter).
        qc_scores = scene_result.get("quality_scores") or {}
        qc_overall = qc_scores.get("overall")
        best = session.get("best_passage") or {}
        if qc_overall is not None and qc_overall >= (best.get("score") or -1.0):
            session["best_passage"] = {"score": qc_overall, "text": scene_text}

        # Narrative evolution is intentionally deferred until chapter finish.
        # Manual scenes can be edited, deleted, or regenerated; mutating the
        # canonical state here made those discarded drafts remain in memory.

        self._emit("scene_complete", {
            "scene": scene_number,
            "words": post_edit_words,
            "text": scene_text,
        })
        self._log(
            f"Scene {scene_number} complete: {post_edit_words} words",
            level="success",
        )

        # Save WIP checkpoint
        chapter_plan = self._build_manual_chapter_plan_stub(
            chapter_num, chapter_title, session["completed_scene_plans"], character_names, pacing,
        )
        completed_wip = [{"scene": s + 1, "text": t} for s, t in enumerate(session["completed_scenes"])]
        self._save_wip(chapter_num, completed_wip, chapter_plan, session["completed_scene_plans"])

        # Save chapter file progressively so Reader can preview
        separator = "\n\n* * *\n\n"
        chapter_text = separator.join(session["completed_scenes"])
        full_chapter = self._sanitize_generated_text(
            f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
        )
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(full_chapter)

        return {
            "status": "complete",
            "scene_number": scene_number,
            "words": post_edit_words,
            "scene_text": scene_text,
            "enhanced_summary": scene.get("summary", ""),
        }

    def delete_manual_scene(self, session: dict, index: int) -> dict:
        """
        Delete a scene from the active manual session and recalculate previous_ending.
        """
        if index < 0 or index >= len(session["completed_scenes"]):
            raise IndexError("Scene index out of range.")
        
        session["completed_scenes"].pop(index)
        if index < len(session["completed_scene_plans"]):
            session["completed_scene_plans"].pop(index)
            
        session["scene_counter"] -= 1

        # Recalculate previous_ending for context
        if session["completed_scenes"]:
            session["previous_ending"] = self._extract_ending(session["completed_scenes"][-1])
        else:
            session["previous_ending"] = self._previous_chapter_ending(session["chapter_num"]) or ""

        # Update WIP file since we removed a scene
        chapter_num = session["chapter_num"]
        chapter_title = session["chapter_title"]
        character_names = session["character_names"]
        pacing = session["pacing"]
        
        chapter_plan = self._build_manual_chapter_plan_stub(
            chapter_num, chapter_title, session["completed_scene_plans"], character_names, pacing,
        )
        completed_wip = [{"scene": s + 1, "text": t} for s, t in enumerate(session["completed_scenes"])]
        self._save_wip(chapter_num, completed_wip, chapter_plan, session["completed_scene_plans"])

        # Update the chapter text file as well
        separator = "\n\n* * *\n\n"
        chapter_text = separator.join(session["completed_scenes"])
        full_chapter = self._sanitize_generated_text(
            f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
        )
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(full_chapter)

        self._log(f"Deleted scene {index + 1} from manual session.", level="info")
        return session

    def update_manual_scene(self, session: dict, index: int, new_text: str) -> dict:
        """
        Replace the text of a scene in the active manual session.
        Updates WIP and chapter file on disk.
        """
        if index < 0 or index >= len(session["completed_scenes"]):
            raise IndexError("Scene index out of range.")

        new_text = (new_text or "").strip()
        if not new_text:
            raise ValueError("Scene text cannot be empty.")

        session["completed_scenes"][index] = new_text

        # Recalculate previous_ending if this is the last scene
        if index == len(session["completed_scenes"]) - 1:
            session["previous_ending"] = self._extract_ending(new_text)

        # Update WIP file
        chapter_num = session["chapter_num"]
        chapter_title = session["chapter_title"]
        character_names = session["character_names"]
        pacing = session["pacing"]

        chapter_plan = self._build_manual_chapter_plan_stub(
            chapter_num, chapter_title, session["completed_scene_plans"], character_names, pacing,
        )
        completed_wip = [{"scene": s + 1, "text": t} for s, t in enumerate(session["completed_scenes"])]
        self._save_wip(chapter_num, completed_wip, chapter_plan, session["completed_scene_plans"])

        # Update the chapter text file
        separator = "\n\n* * *\n\n"
        chapter_text = separator.join(session["completed_scenes"])
        full_chapter = self._sanitize_generated_text(
            f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
        )
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(full_chapter)

        self._log(f"Updated scene {index + 1} text in manual session ({len(new_text.split())} words).", level="info")
        self._log(f"Updated scene {index + 1} in manual session.", level="info")
        return session

    def prepare_manual_scene_regeneration(
        self,
        session: dict,
        index: int,
        scene_brief: str = "",
    ) -> str:
        """
        Remove the LAST scene from a manual session and recover the brief
        it was generated from, so it can be regenerated with fresh context.

        Returns the recovered scene brief. The caller then invokes
        ``generate_manual_scene`` as usual.
        """
        scenes = session.get("completed_scenes", [])
        if index < 0 or index >= len(scenes):
            raise IndexError("Scene index out of range.")
        if index != len(scenes) - 1:
            raise ValueError(
                "Only the most recent scene can be regenerated. "
                "Delete later scenes first."
            )

        plans = session.get("completed_scene_plans", [])
        plan = plans[index] if index < len(plans) else {}

        brief = (scene_brief or "").strip()
        if not brief:
            brief = str(plan.get("summary", "")).strip()
        if plan.get("type") == "custom" and not (scene_brief or "").strip():
            raise ValueError(
                "This scene is user-typed content — there is no brief to "
                "regenerate from. Provide an explicit scene_brief."
            )
        if not brief:
            raise ValueError(
                "No scene brief available for regeneration. "
                "Provide an explicit scene_brief."
            )

        self.delete_manual_scene(session, index)
        self._log(f"Prepared regeneration of scene {index + 1}.", level="info")
        return brief

    def add_typed_scene(self, session: dict, text: str) -> dict:
        """
        Add a user-typed scene to the manual session without any AI generation.
        Creates a minimal scene plan stub and updates WIP + chapter file.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Scene text cannot be empty.")

        chapter_num = session["chapter_num"]
        chapter_title = session["chapter_title"]
        character_names = session["character_names"]
        pacing = session["pacing"]
        scene_number = session["scene_counter"] + 1

        # Create a minimal scene plan for the typed scene
        words = len(text.split())
        scene_plan = {
            "scene_number": scene_number,
            "type": "custom",
            "summary": f"[User-typed scene] {text[:120]}...",
            "characters_present": list(character_names),
            "key_events": ["User-provided content"],
            "word_target": words,
            "mood": "custom",
        }

        # Update session state
        session["completed_scenes"].append(text)
        session["completed_scene_plans"].append(scene_plan)
        session["previous_ending"] = self._extract_ending(text)
        session["scene_counter"] = scene_number

        # Save WIP checkpoint
        chapter_plan = self._build_manual_chapter_plan_stub(
            chapter_num, chapter_title, session["completed_scene_plans"], character_names, pacing,
        )
        completed_wip = [{"scene": s + 1, "text": t} for s, t in enumerate(session["completed_scenes"])]
        self._save_wip(chapter_num, completed_wip, chapter_plan, session["completed_scene_plans"])

        # Save chapter file progressively
        separator = "\n\n* * *\n\n"
        chapter_text = separator.join(session["completed_scenes"])
        full_chapter = self._sanitize_generated_text(
            f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
        )
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(full_chapter)

        self._log(
            f"Added typed scene {scene_number} to manual session ({words} words).",
            level="success",
        )
        return session

    def finish_manual_chapter(self, session: dict) -> dict:
        """Finalize a manual chapter with rollback if a later persistence step fails."""
        snapshot = self.state_manager.load()
        previous_chapter = int(snapshot.get("metadata", {}).get("current_chapter", 0))
        chapter_num = int(session["chapter_num"])
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        old_content = None
        if os.path.exists(chapter_path):
            with open(chapter_path, "r", encoding="utf-8") as handle:
                old_content = handle.read()
        try:
            return self._finish_manual_chapter_impl(session)
        except Exception:
            self.state_manager.replace_state(snapshot, action="rollback_failed_manual_finish")
            self.vector_store.prune_chapters(previous_chapter)
            if old_content is None:
                if os.path.exists(chapter_path):
                    os.remove(chapter_path)
            else:
                with open(chapter_path, "w", encoding="utf-8") as handle:
                    handle.write(old_content)
            raise

    def _finish_manual_chapter_impl(self, session: dict) -> dict:
        """
        Finalize an interactive manual chapter: persist state, index vectors, clean up WIP.
        """
        chapter_num = session["chapter_num"]
        chapter_title = session["chapter_title"]
        pacing = session["pacing"]
        character_names = session["character_names"]
        chapter_text_parts = session["completed_scenes"]
        scenes = session["completed_scene_plans"]
        trace_entries = session["trace_entries"]
        step_counter = session["step_counter"]

        if not chapter_text_parts:
            raise RuntimeError("No scenes generated. Generate at least one scene before finishing.")

        # Apply evolution only to the final, user-approved scene list.  The
        # outer transaction restores the entire state if any later step fails.
        self._emit("status", "Analyzing final narrative evolution...")
        for scene_index, (scene_text, scene_plan) in enumerate(
            zip(chapter_text_parts, scenes), start=1
        ):
            before_evolution = self.state_manager.load()
            try:
                evolve_after_scene(
                    scene_text=scene_text,
                    scene_plan=scene_plan,
                    chapter_num=chapter_num,
                    scene_num=scene_index,
                    state_manager=self.state_manager,
                    llm=self._active_planning_model(),
                    compact_mode=(self._backend in {"groq", "gemini"}),
                    progress_callback=lambda msg: self._log(msg, level="info"),
                )
            except PipelineCancelledError:
                raise
            except Exception as evolution_error:
                self.state_manager.replace_state(
                    before_evolution, action="rollback_failed_scene_evolution"
                )
                self._log(
                    f"Evolution engine error for final scene {scene_index} "
                    f"(non-fatal): {evolution_error}",
                    level="warn",
                )

        # Build the chapter plan from what was actually written
        chapter_plan = self._build_manual_chapter_plan_stub(
            chapter_num, chapter_title, scenes, character_names, pacing,
        )

        # Assemble final chapter text
        separator = "\n\n* * *\n\n"
        chapter_text = separator.join(chapter_text_parts)
        full_chapter = self._sanitize_generated_text(
            f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
        )

        # Save chapter file
        self._emit("status", "Saving chapter...")
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        with open(chapter_path, "w", encoding="utf-8") as f:
            f.write(full_chapter)
        self._save_scene_outline(chapter_num, scenes, full_chapter)

        # Generate chapter summary from actual written content
        completed_scene_count = len(chapter_text_parts)
        actual_summary = " ".join(
            part.strip()[:150] + "..." for part in chapter_text_parts[:3]
        )
        plan_summary = chapter_plan.get("plot_direction", "")
        summary = f"{plan_summary} | Written content: {actual_summary[:400]}"
        title = chapter_plan.get("chapter_title", "")
        self.state_manager.add_chapter_summary(chapter_num, summary, title)
        self.state_manager.increment_scene_count(completed_scene_count)

        # Persist the chapter's best-scored passage as a style anchor for
        # future chapters (ring buffer of recent exemplars).
        best_passage = session.get("best_passage") or {}
        if (best_passage.get("text")
                and (best_passage.get("score") or 0.0) >= config.QUALITY_GATE_THRESHOLD):
            try:
                self.state_manager.record_style_exemplar(
                    chapter=chapter_num,
                    score=best_passage["score"],
                    text=best_passage["text"],
                )
                self._log(
                    f"Style anchor recorded (score {best_passage['score']:.2f})",
                    level="info",
                )
            except Exception as exc:
                self._log(f"Style anchor recording failed (non-fatal): {exc}", level="warn")

        # ── Persist the premise step cursor ──────────────────────────────
        # Advance the cursor so the NEXT auto-generated chapter starts from
        # where this manual chapter left off.
        _manual_state = self.state_manager.load()
        _manual_steps = self._premise_steps(
            _manual_state.get("metadata", {}).get("premise", "")
        )
        if _manual_steps:
            _manual_cursor = self._allowed_premise_step_index_from_state(
                chapter_num, _manual_steps, _manual_state
            )
            self.state_manager.set_premise_step_completed(_manual_cursor)
            self._log(
                f"Premise cursor (manual) advanced to step {_manual_cursor + 1}/{len(_manual_steps)}",
                level="info",
            )

        # Add events
        for event in chapter_plan.get("key_events", []):
            self.state_manager.add_event(event, chapter_num)

        # Update character arcs
        for name, arc in chapter_plan.get("character_arcs", {}).items():
            self.state_manager.update_character(name, {"arc_progression": arc})

        # Track threads
        for thread in chapter_plan.get("new_threads_to_introduce", []):
            self.state_manager.add_unresolved_thread(thread)
        # Record planted seeds as foreshadowing (payoff-awareness for later chapters)
        try:
            self.state_manager.add_foreshadowing(
                chapter_plan.get("new_threads_to_introduce", []), chapter_num
            )
        except Exception as exc:
            self._log(f"Foreshadowing recording failed (non-fatal): {exc}", level="warn")

        # Embed into vector store
        self._emit("status", "Embedding chapter into vector memory...")
        self._log("Embedding chapter into FAISS vector memory...")
        total_chunks = 0
        for i, part in enumerate(chapter_text_parts):
            chars = scenes[i].get("characters_present", []) if i < len(scenes) else []
            loc = scenes[i].get("location", "") if i < len(scenes) else ""
            n = self.vector_store.add_text(
                text=part, chapter=chapter_num,
                scene=i + 1, characters=chars, location=loc,
                memory_type="auto",
            )
            total_chunks += n
        self._log(f"Embedded {total_chunks} chunks into vector store", level="success")

        # Save logs and clean up
        self._save_trace(chapter_num, trace_entries)
        self._clear_wip(chapter_num)

        total_words = sum(len(p.split()) for p in chapter_text_parts)
        result = {
            "chapter_number": chapter_num,
            "chapter_title": chapter_title,
            "total_words": total_words,
            "scenes_count": completed_scene_count,
            "file": chapter_path,
            "status": "complete",
            "steps_used": step_counter["steps"],
            "estimated_tokens_used": session["estimated_tokens_used"],
        }

        self._emit("chapter_complete", result)
        self._log(
            f"═══ Chapter {chapter_num} finalized: \"{chapter_title}\" ═══",
            level="success",
            details={
                "total_words": total_words,
                "scenes": completed_scene_count,
                "file": chapter_path,
            },
        )
        return result

    @staticmethod
    def _build_manual_chapter_plan_stub(
        chapter_num: int,
        chapter_title: str,
        scene_plans: list,
        character_names: list,
        pacing: str,
    ) -> dict:
        """Build a chapter plan dict from the accumulated manual scene plans."""
        chapter_key_events = [
            sp.get("summary", "") for sp in scene_plans if sp.get("summary")
        ]
        return {
            "chapter_number": chapter_num,
            "chapter_title": chapter_title,
            "plot_direction": "Manual chapter plan built interactively from user scene briefs.",
            "character_arcs": {
                name: f"{name} progresses through user-directed chapter beats."
                for name in character_names
            },
            "key_events": chapter_key_events,
            "constraints": [
                "Manual mode: preserve user-provided scene intent and sequence.",
            ],
            "tone": pacing,
            "estimated_scenes": len(scene_plans),
            "unresolved_threads_to_address": [],
            "new_threads_to_introduce": [],
        }
