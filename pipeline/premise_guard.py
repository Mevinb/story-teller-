"""Premise-cursor enforcement: allowed/forbidden steps, future-beat detection, continuity anchors.

Mixin for :class:`pipeline.orchestrator.PipelineOrchestrator`; relies on its
attributes (state_manager, project_dir, models, agents, _emit/_log).
"""
import os
import logging
import re

import config
from pipeline.orchestrator_shared import _FUTURE_MARKER_TOKEN_STOPWORDS

# Same logger name as before the split so log filtering is unchanged.
logger = logging.getLogger("pipeline.orchestrator")


class PremiseGuardMixin:
    def _previous_chapter_ending(self, chapter_num: int) -> str:
        if chapter_num <= 1:
            return ""
        prev_chapter_path = os.path.join(
            self.chapters_dir, f"chapter_{(chapter_num - 1):03d}.md"
        )
        if not os.path.exists(prev_chapter_path):
            return ""
        with open(prev_chapter_path, "r", encoding="utf-8") as f:
            return self._extract_ending(f.read())

    @staticmethod
    def _append_continuity_anchor(context: str, previous_ending: str) -> str:
        if not previous_ending:
            return context
        return (
            f"{context.rstrip()}\n\n"
            "=== LAST WRITTEN ENDING (HARD CONTINUITY ANCHOR) ===\n"
            f"{previous_ending}\n"
            "The next chapter must continue from this actual ending. "
            "Do not assume skipped premise events happened off-page."
        )

    @staticmethod
    def _premise_steps(premise: str) -> list[str]:
        """
        Parse premise text into an ordered list of story steps.

        Act/section headings (e.g. "Act One: The Arrival", "Act Two: Marcus") are
        treated as section dividers only — they are NOT added to the steps list.
        This prevents the premise-order validator from treating heading keywords
        as future-violation markers.
        """
        text = premise or ""
        # Strip reasoning blocks if present
        text = re.sub(r"<(?:think|thought|reasoning|analysis)>.*?</(?:think|thought|reasoning|analysis)>", "", text, flags=re.DOTALL | re.IGNORECASE)
        marker = re.search(r"story steps in order\s*:\s*", text, flags=re.IGNORECASE)
        if marker:
            text = text[marker.end():]

        # Match structural section headings regardless of trailing colon
        _HEADING_RE = re.compile(
            r"^(?:act|chapter|part|section|phase)\s+\w",
            flags=re.IGNORECASE,
        )

        steps = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Skip code block fences
            if line.startswith("```"):
                continue
            # Skip section headings — they are structure, not story steps
            if _HEADING_RE.match(line):
                continue
            # Also skip any short line (<=5 words) that ends with a colon
            if line.endswith(":") and len(line.split()) <= 5:
                continue
            from pipeline.premise_architect import normalize_beat_text
            line = normalize_beat_text(line)
            if not line:
                continue
            steps.append(line)
        return steps

    @staticmethod
    def _premise_exhausted(chapter_num: int, steps: list[str]) -> bool:
        if not steps:
            return False
        # A chapter is only truly exhausted when its *start* index is past the
        # end of the steps list (i.e. all steps have been fully covered).
        start_idx = (chapter_num - 1) * config.PREMISE_STEPS_PER_CHAPTER
        return start_idx >= len(steps)

    @staticmethod
    def _premise_exhausted_from_state(steps: list[str], state: dict) -> bool:
        """Return True if all premise steps have already been covered.

        Uses the persisted ``premise_step_completed`` cursor when available so
        that the test stays accurate even when chapters have covered varying
        numbers of steps.  Falls back to the arithmetic estimate for projects
        that pre-date the cursor field (premise_step_completed == -1 means
        'never set; use arithmetic fallback via the chapter number').

        Note: uses strict ``>`` (not ``>=``) so the step at ``completed_idx``
        itself is NOT treated as exhausted — it may still be the *current*
        chapter's last step that hasn't been written yet.  The cursor is only
        advanced *after* a chapter is successfully persisted.
        """
        if not steps:
            return False
        completed_idx = int(
            (state.get("metadata") or {}).get("premise_step_completed", -1)
        )
        if completed_idx < 0:
            # Legacy / fresh project — no cursor yet.  Not exhausted.
            return False
        # All steps covered once we have passed the last valid index.
        # Using strict > means step at completed_idx is still "in window" for
        # the chapter that set it; the NEXT chapter will have completed_idx+1
        # which will then be > len(steps)-1 and trigger post-premise mode.
        return completed_idx > len(steps) - 1

    @staticmethod
    def _allowed_premise_step_index(chapter_num: int, steps: list[str]) -> int:
        """Return the LAST (inclusive) premise-step index this chapter may cover.

        Each chapter is allocated a window of ``config.PREMISE_STEPS_PER_CHAPTER``
        consecutive steps.  Returning the *last* index of that window keeps the
        existing call-sites correct: anything beyond this index is "future" and
        anything at-or-before it is "allowed or completed".

        This is the *arithmetic* fallback used only by legacy / zero-state code
        paths.  Prefer ``_allowed_premise_step_index_from_state`` in the main
        pipeline so the cursor is driven by what was actually written.
        """
        if not steps:
            return -1
        n = config.PREMISE_STEPS_PER_CHAPTER
        # last index in this chapter's window (clamped to list length)
        end_idx = chapter_num * n - 1
        return max(0, min(end_idx, len(steps) - 1))

    @staticmethod
    def _allowed_premise_step_index_from_state(
        chapter_num: int, steps: list[str], state: dict
    ) -> int:
        """Return the LAST (inclusive) premise-step index the current chapter may cover.

        Reads the persisted ``premise_step_completed`` cursor so the window
        always starts exactly where the previous chapter left off, regardless
        of how many steps that chapter actually covered.

        Fallback: if the cursor has never been set (value == -1, i.e. a fresh
        project or one that pre-dates this field), the arithmetic estimate is
        used so old projects keep working.
        """
        if not steps:
            return -1
        n = config.PREMISE_STEPS_PER_CHAPTER
        completed_idx = int(
            (state.get("metadata") or {}).get("premise_step_completed", -1)
        )
        if completed_idx < 0:
            # No cursor yet — use arithmetic estimate (chapter 1 window: steps 0..n-1)
            end_idx = chapter_num * n - 1
        else:
            # Cursor is the LAST step that was covered in the PREVIOUS chapter.
            # This chapter's window starts right after and covers `n` steps.
            end_idx = completed_idx + n
        return max(0, min(end_idx, len(steps) - 1))

    def _append_premise_step_anchor(self, context: str, chapter_num: int, state: dict) -> str:
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        if not steps:
            return context
        if self._premise_exhausted_from_state(steps, state):
            # Build a specific list of the last few completed beats as forbidden repetition ground
            last_beats = steps[-3:] if len(steps) >= 3 else steps
            last_beats_text = "\n".join(f"  - {s}" for s in last_beats)
            return (
                f"{context.rstrip()}\n\n"
                "=== PREMISE COMPLETE — POST-PREMISE ESCALATION REQUIRED ===\n"
                "All original premise steps have been fully covered in prior chapters.\n"
                "FORBIDDEN: Do NOT repeat, re-describe, or revisit any of the following completed beats:\n"
                f"{last_beats_text}\n"
                "REQUIRED: This chapter must introduce NEW consequences, complications, or escalations that\n"
                "arise AFTER the premise events. Develop the emotional aftermath, new conflicts, or resolution\n"
                "threads that were set in motion. Each chapter must move the story meaningfully forward — \n"
                "never restart from the same emotional beat or scene setup as a prior chapter.\n"
                "The story is entering its final arc. Raise the stakes."
            )
        n = config.PREMISE_STEPS_PER_CHAPTER
        allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
        start_idx = max(0, allowed_idx - n + 1)  # first step in this chapter's window
        completed = steps[:start_idx]
        current_steps = steps[start_idx: allowed_idx + 1]  # window for this chapter
        future = steps[allowed_idx + 1: allowed_idx + 4]
        current_block = "\n".join(f"  - {s}" for s in current_steps)
        return (
            f"{context.rstrip()}\n\n"
            "=== PREMISE ORDER CURSOR ===\n"
            f"Completed premise steps: {' | '.join(completed) if completed else 'None yet.'}\n"
            f"This chapter must cover ALL of these premise steps (in order):\n{current_block}\n"
            f"Future steps forbidden for this chapter: {' | '.join(future) if future else 'None.'}\n"
            "Hard rule: do not introduce events, locations, relationships, private contact, or characters "
            "whose first premise appearance belongs to a future step."
        )

    def _append_used_titles_anchor(self, context: str, state: dict) -> str:
        """Inject previously used chapter titles so the Architect cannot repeat them.

        Titles are read from chapter files (``# Chapter N: Title`` heading) because
        ``state.json`` chapter_summaries only store chapter number + summary text.
        Falls back to extracting the title from the summary's first line if the file
        cannot be read.
        """
        _TITLE_RE = re.compile(r"^#+\s+Chapter\s+\d+\s*:\s*(.+)$", re.IGNORECASE)
        used_titles = []

        summaries = state.get("plot", {}).get("chapter_summaries", [])
        for summary_entry in summaries:
            if not isinstance(summary_entry, dict):
                continue
            ch_num = summary_entry.get("chapter")
            if not ch_num:
                continue
            # Try to read the title from the chapter file heading
            chapter_path = os.path.join(self.chapters_dir, f"chapter_{int(ch_num):03d}.md")
            title = ""
            if os.path.exists(chapter_path):
                try:
                    with open(chapter_path, "r", encoding="utf-8") as f:
                        first_line = f.readline().strip()
                    m = _TITLE_RE.match(first_line)
                    if m:
                        title = m.group(1).strip()
                except OSError:
                    pass
            # Fallback: try first sentence of summary
            if not title:
                raw_summary = str(summary_entry.get("summary", ""))
                first_part = re.split(r"[|.\n]", raw_summary)[0].strip()
                if len(first_part) <= 60:
                    title = first_part
            if title:
                used_titles.append((int(ch_num), title))

        if not used_titles:
            return context

        titles_block = "\n".join(f"  - Chapter {n}: {t}" for n, t in sorted(used_titles))
        return (
            f"{context.rstrip()}\n\n"
            "=== USED CHAPTER TITLES (MUST NOT REPEAT) ===\n"
            f"{titles_block}\n"
            "Hard rule: the new chapter_title you choose MUST be completely different from every title above.\n"
            "Do not reuse any title from this list, even partially (e.g. if 'Breaking Point' is used, "
            "do not use 'Breaking Point Again' or any variant)."
        )

    @staticmethod
    def _character_first_premise_steps(character_names: list[str], steps: list[str]) -> dict[str, int]:
        first = {}
        for name in character_names:
            raw = str(name or "").strip()
            cleaned = re.sub(r"\([^)]*\)", "", raw).strip()
            variants = {raw.lower(), cleaned.lower()}
            canonical = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
            if canonical:
                variants.add(canonical)
            for idx, step in enumerate(steps):
                step_lower = (step or "").lower()
                step_canonical = re.sub(r"[^a-z0-9]+", "", step_lower)
                matched = False
                for variant in variants:
                    if not variant:
                        continue
                    if variant == canonical:
                        if canonical and canonical in step_canonical:
                            matched = True
                            break
                    else:
                        if re.search(r"\b" + re.escape(variant) + r"\b", step_lower):
                            matched = True
                            break
                if matched:
                    first[name] = idx
                    break
        return first

    @staticmethod
    def _distinctive_future_markers(step: str) -> set[str]:
        """Extract distinctive n-gram markers from a future premise step.

        Rules to avoid false positives:
        - 3-grams: require total phrase length >= 14 chars.
        - 2-grams: require BOTH tokens to be >= 6 chars (no short connector words)
          AND total phrase length >= 16 chars.
        - Single tokens are never used as markers alone (too generic).
        """
        tokens = PremiseGuardMixin._marker_tokens(step)
        markers = set()
        # 3-word phrases — more specific, lower bar
        for i in range(0, max(0, len(tokens) - 2)):
            phrase = " ".join(tokens[i:i + 3])
            if len(phrase) >= 14:
                markers.add(phrase)
        # 2-word phrases — only when BOTH tokens are substantial (>=6 chars each)
        for i in range(0, max(0, len(tokens) - 1)):
            t1, t2 = tokens[i], tokens[i + 1]
            if len(t1) >= 6 and len(t2) >= 6:
                phrase = f"{t1} {t2}"
                if len(phrase) >= 16:
                    markers.add(phrase)
        return markers

    @staticmethod
    def _marker_tokens(text: str) -> list[str]:
        lowered = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
        return [
            token for token in lowered.split()
            if len(token) > 4 and token not in _FUTURE_MARKER_TOKEN_STOPWORDS
        ]

    @staticmethod
    def _normalized_text_for_marker_checks(text: str) -> str:
        # Normalize with the same token filtering used by marker extraction.
        # This avoids false positives from punctuation/joiner differences like
        # "Arjun/Marcus" vs "Arjun and Marcus".
        return " ".join(PremiseGuardMixin._marker_tokens(text))

    def _future_premise_violations(
        self,
        text: str,
        chapter_num: int,
        state: dict,
        check_character_names: bool = True,
    ) -> list[str]:
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        if not steps:
            return []
        if self._premise_exhausted_from_state(steps, state):
            return []
        allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
        lowered = self._normalized_text_for_marker_checks(text)
        allowed_and_prior = self._normalized_text_for_marker_checks(" ".join(steps[:allowed_idx + 1]))
        violations = []

        if check_character_names:
            char_first = self._character_first_premise_steps(
                list(state.get("characters", {}).keys()),
                steps,
            )
            text_lower_for_names = (text or "").lower()
            for name, first_idx in char_first.items():
                if first_idx <= allowed_idx:
                    continue
                # Use strict word-boundary match to prevent "Kai" matching inside
                # "Lukas" or other names that share a substring.
                name_pattern = r"\b" + re.escape(str(name).strip().lower()) + r"\b"
                if re.search(name_pattern, text_lower_for_names):
                    violations.append(f"{name} belongs to future premise step {first_idx + 1}")

        for idx, step in enumerate(steps[allowed_idx + 1:], start=allowed_idx + 1):
            for marker in self._distinctive_future_markers(step):
                if marker in allowed_and_prior:
                    continue
                if marker in lowered:
                    violations.append(f"'{marker}' belongs to future premise step {idx + 1}")
                    break
        return violations

    def _repair_chapter_plan_to_premise_cursor(
        self,
        chapter_plan: dict,
        chapter_num: int,
        pacing: str,
        state: dict,
    ) -> dict:
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        if not steps or self._premise_exhausted_from_state(steps, state):
            return chapter_plan
        n = config.PREMISE_STEPS_PER_CHAPTER
        allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
        start_idx = max(0, allowed_idx - n + 1)
        # Collect ALL steps in this chapter's window
        window_steps = steps[start_idx: allowed_idx + 1]
        step = steps[allowed_idx]  # last step in window (for compat checks)
        # Build key_events from every step in the window
        key_events = []
        for ws in window_steps:
            key_events.extend(self._sentences_from_step(ws))
        if not key_events:
            key_events = self._sentences_from_step(step)
        names = self._names_in_text(" ".join(window_steps), state)
        if not names:
            all_names = list(state.get("characters", {}).keys())
            char_first = self._character_first_premise_steps(all_names, steps)
            allowed_names = [
                name for name in all_names
                if char_first.get(name, allowed_idx + 1) <= allowed_idx
            ]
            if not allowed_names and all_names:
                allowed_names = [all_names[0]]
            lead = allowed_names[0] if allowed_names else ""
            names = [lead] if lead else []
        arcs = {
            name: f"{name} develops through the allowed premise steps for this chapter."
            for name in names
        }
        window_desc = " → ".join(window_steps)
        repaired = {
            "chapter_number": chapter_num,
            "chapter_title": (
                chapter_plan.get("chapter_title")
                if chapter_plan and not self._future_premise_violations(
                    str(chapter_plan.get("chapter_title", "")),
                    chapter_num,
                    state,
                )
                else f"Chapter {chapter_num}"
            ),
            "plot_direction": window_desc,
            "character_arcs": arcs,
            "key_events": key_events,
            "constraints": [
                f"Cover premise steps {start_idx + 1}–{allowed_idx + 1} in order.",
                "Do not include future premise steps or characters before their first appearance.",
            ],
            "tone": chapter_plan.get("tone", pacing) if isinstance(chapter_plan, dict) else pacing,
            "estimated_scenes": max(config.SCENES_PER_CHAPTER_MIN, min(len(key_events), config.SCENES_PER_CHAPTER_MAX)),
            "unresolved_threads_to_address": [],
            "new_threads_to_introduce": [],
        }
        return self._inject_missing_character_introductions(
            repaired,
            chapter_num,
            state,
        )

    def _repair_scene_plan_to_chapter_plan(self, chapter_plan: dict, chapter_num: int, state: dict) -> list[dict]:
        key_events = self._normalize_text_list(chapter_plan.get("key_events"))
        if not key_events:
            key_events = [str(chapter_plan.get("plot_direction", "Advance the story."))]

        ordered_names = list(state.get("characters", {}).keys())
        all_names = set(ordered_names)
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        premise_active = bool(steps) and not self._premise_exhausted_from_state(steps, state)
        allowed_idx = None
        safe_step = ""
        allowed_names = set(all_names)
        if premise_active:
            allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
            safe_step = steps[allowed_idx]
            char_first = self._character_first_premise_steps(ordered_names, steps)
            allowed_names = {
                name for name in ordered_names
                if char_first.get(name, allowed_idx + 1) <= allowed_idx
            }
            if not allowed_names and ordered_names:
                allowed_names = {ordered_names[0]}

        introduced = set(self._introduced_character_names(chapter_num, state))
        allowed_lead = ""
        for name in ordered_names:
            if name in allowed_names:
                allowed_lead = name
                break

        fallback_text = safe_step or "Advance the story."

        def safe_text(text: str, fallback: str) -> str:
            candidate = str(text).strip() if text is not None else ""
            if not candidate:
                candidate = fallback
            if premise_active and self._future_premise_violations(candidate, chapter_num, state):
                return fallback
            return candidate

        safe_plot_direction = safe_text(chapter_plan.get("plot_direction", ""), fallback_text)

        scenes = []
        for idx, event in enumerate(key_events):
            event_text = safe_text(event, safe_plot_direction)
            event_names = self._names_in_text(event_text, state)
            event_names = [name for name in event_names if name in allowed_names]
            if not event_names and allowed_lead:
                event_names = [allowed_lead]

            summary_text = event_text
            key_event_text = event_text
            intro_lead = allowed_lead or "The protagonist"
            for name in event_names:
                if name not in (all_names - introduced):
                    continue
                if not self._event_introduces_character(f"{summary_text} {key_event_text}", name):
                    if name == allowed_lead and allowed_lead:
                        intro = f"The chapter opens by introducing {name} on-page."
                    else:
                        intro = f"{intro_lead} meets {name} for the first time."
                    summary_text = f"{intro} {event_text}".strip()
                    key_event_text = summary_text
                introduced.add(name)

            # Infer location from the step/event text rather than hardcoding a campus
            scene_location = self._infer_location_from_text(summary_text)
            scene_intimacy = self._infer_intimacy_from_text(summary_text)
            scene = {
                "scene_number": idx + 1,
                "type": "setup" if idx == 0 else "build_tension" if idx < len(key_events) - 1 else "resolution",
                "summary": summary_text,
                "characters_present": event_names,
                "location": scene_location,
                "mood": chapter_plan.get("tone", "intimate"),
                "key_events": [key_event_text],
                "dialogue_notes": "Keep the scene focused on this event only.",
                "sensory_details": "Use vivid, grounded sensory details appropriate to the setting.",
                "intimacy_level": scene_intimacy,
                "word_target": max(config.WORDS_PER_SCENE_MIN, min(600, config.WORDS_PER_SCENE_MAX)),
            }
            if premise_active:
                scene_blob = " ".join(
                    [
                        str(scene.get("summary", "")),
                        str(scene.get("location", "")),
                        " ".join(str(e) for e in scene.get("key_events", []) or []),
                        str(scene.get("dialogue_notes", "")),
                        " ".join(str(c) for c in scene.get("characters_present", []) or []),
                    ]
                )
                if self._future_premise_violations(scene_blob, chapter_num, state):
                    scene["summary"] = safe_plot_direction
                    scene["key_events"] = [safe_plot_direction]
                    scene["characters_present"] = [allowed_lead] if allowed_lead else []
                    scene_blob = " ".join(
                        [
                            str(scene.get("summary", "")),
                            str(scene.get("location", "")),
                            " ".join(str(e) for e in scene.get("key_events", []) or []),
                            str(scene.get("dialogue_notes", "")),
                            " ".join(str(c) for c in scene.get("characters_present", []) or []),
                        ]
                    )
                    if self._future_premise_violations(scene_blob, chapter_num, state):
                        scene["summary"] = "Advance the story."
                        scene["key_events"] = ["Advance the story."]
                        scene["characters_present"] = []
            scenes.append(scene)
        while len(scenes) < config.SCENES_PER_CHAPTER_MIN:
            filler_summary = safe_plot_direction or "Resolve the chapter beat without advancing to future premise steps."
            filler_event = safe_plot_direction or "Resolve the chapter beat."
            filler_location = self._infer_location_from_text(filler_summary)
            filler_intimacy = self._infer_intimacy_from_text(filler_summary)
            scenes.append({
                "scene_number": len(scenes) + 1,
                "type": "resolution",
                "summary": filler_summary,
                "characters_present": [allowed_lead] if allowed_lead else [],
                "location": filler_location,
                "mood": chapter_plan.get("tone", "intimate"),
                "key_events": [filler_event],
                "dialogue_notes": "Do not introduce future premise material.",
                "sensory_details": "Focus on emotional aftermath.",
                "intimacy_level": filler_intimacy,
                "word_target": config.WORDS_PER_SCENE_MIN,
            })
        return scenes

    def _validate_plan_premise_order(self, chapter_plan: dict, chapter_num: int, state: dict) -> None:
        plan_blob = " ".join(
            [
                str(chapter_plan.get("chapter_title", "")),
                str(chapter_plan.get("plot_direction", "")),
                " ".join(str(e) for e in chapter_plan.get("key_events", []) or []),
                " ".join(str(c) for c in chapter_plan.get("constraints", []) or []),
            ]
        )
        violations = self._future_premise_violations(plan_blob, chapter_num, state)
        if violations:
            raise RuntimeError(
                "Chapter plan skipped ahead in the premise order: "
                + "; ".join(violations[:4])
                + ". Planner must follow the premise cursor."
            )

        # Check if it missed the required premise steps
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        premise_active = bool(steps) and not self._premise_exhausted_from_state(steps, state)
        if premise_active:
            n = config.PREMISE_STEPS_PER_CHAPTER
            allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
            start_idx = max(0, allowed_idx - n + 1)
            window_steps = steps[start_idx: allowed_idx + 1]

            key_events = chapter_plan.get("key_events", [])
            if not isinstance(key_events, list):
                key_events = [key_events]
            key_events_lower = [str(e).lower() for e in key_events]

            # Build character name set to filter out of content words
            char_names_lower = {str(name).strip().lower() for name in list(state.get("characters", {}).keys())}
            split_char_names = set()
            for name in char_names_lower:
                split_char_names.update(name.split())
            char_names_lower.update(split_char_names)

            stopwords = {
                'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'arent', 
                'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 
                'cant', 'cannot', 'could', 'couldnt', 'did', 'didnt', 'do', 'does', 'doesnt', 'doing', 'dont', 
                'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadnt', 'has', 'hasnt', 'have', 
                'havent', 'having', 'he', 'hed', 'hell', 'hes', 'her', 'here', 'heres', 'hers', 'herself', 'him', 
                'himself', 'his', 'how', 'hows', 'i', 'id', 'ill', 'im', 'ive', 'if', 'in', 'into', 'is', 'isnt', 
                'it', 'its', 'itself', 'lets', 'me', 'more', 'most', 'mustnt', 'my', 'myself', 'no', 'nor', 'not', 
                'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 
                'own', 'same', 'shant', 'she', 'shed', 'shell', 'shes', 'should', 'shouldnt', 'so', 'some', 'such', 
                'than', 'that', 'thats', 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'theres', 
                'these', 'they', 'theyd', 'theyll', 'theyre', 'theyve', 'this', 'those', 'through', 'to', 'too', 
                'under', 'until', 'up', 'very', 'was', 'wasnt', 'we', 'wed', 'well', 'were', 'weve', 'werent', 
                'what', 'whats', 'when', 'whens', 'where', 'wheres', 'which', 'while', 'who', 'whos', 'whom', 
                'why', 'whys', 'with', 'wont', 'would', 'wouldnt', 'you', 'youd', 'youll', 'youre', 'youve', 
                'your', 'yours', 'yourself', 'yourselves', 'story', 'chapter', 'event', 'character', 'characters'
            }

            for step_idx, step in enumerate(window_steps):
                step_lower = step.strip().lower()
                step_words = [
                    re.sub(r'[^a-z0-9]', '', w)
                    for w in step_lower.split()
                ]
                step_content_words = {
                    w for w in step_words
                    if len(w) > 4 and w not in stopwords and w not in char_names_lower
                }

                # Find a matching key event
                matched = False
                for event in key_events_lower:
                    event_words = [
                        re.sub(r'[^a-z0-9]', '', w)
                        for w in event.split()
                    ]
                    event_content_words = {
                        w for w in event_words
                        if len(w) > 4 and w not in stopwords and w not in char_names_lower
                    }

                    # Match if they share at least one non-trivial content word
                    if step_content_words & event_content_words:
                        matched = True
                        break

                if not matched:
                    raise RuntimeError(
                        f"Chapter plan key_events missed mandatory premise step {start_idx + step_idx + 1}: '{step[:60]}...'"
                    )

    def _validate_scene_premise_order(self, scenes: list, chapter_num: int, state: dict) -> None:
        for scene in scenes or []:
            scene_blob = " ".join(
                [
                    str(scene.get("summary", "")),
                    str(scene.get("location", "")),
                    " ".join(str(e) for e in scene.get("key_events", []) or []),
                    str(scene.get("dialogue_notes", "")),
                    " ".join(str(c) for c in scene.get("characters_present", []) or []),
                ]
            )
            violations = self._future_premise_violations(scene_blob, chapter_num, state)
            if violations:
                raise RuntimeError(
                    f"Scene {scene.get('scene_number', '?')} skipped ahead in premise order: "
                    + "; ".join(violations[:4])
                    + ". Regenerate chapter scenes from the allowed premise step."
                )

        # Check if the scenes missed the required steps
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        premise_active = bool(steps) and not self._premise_exhausted_from_state(steps, state)
        if premise_active:
            n = config.PREMISE_STEPS_PER_CHAPTER
            allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
            start_idx = max(0, allowed_idx - n + 1)
            window_steps = steps[start_idx: allowed_idx + 1]

            # Build character name set to filter out of content words
            char_names_lower = {str(name).strip().lower() for name in list(state.get("characters", {}).keys())}
            split_char_names = set()
            for name in char_names_lower:
                split_char_names.update(name.split())
            char_names_lower.update(split_char_names)

            stopwords = {
                'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'arent', 
                'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 
                'cant', 'cannot', 'could', 'couldnt', 'did', 'didnt', 'do', 'does', 'doesnt', 'doing', 'dont', 
                'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadnt', 'has', 'hasnt', 'have', 
                'havent', 'having', 'he', 'hed', 'hell', 'hes', 'her', 'here', 'heres', 'hers', 'herself', 'him', 
                'himself', 'his', 'how', 'hows', 'i', 'id', 'ill', 'im', 'ive', 'if', 'in', 'into', 'is', 'isnt', 
                'it', 'its', 'itself', 'lets', 'me', 'more', 'most', 'mustnt', 'my', 'myself', 'no', 'nor', 'not', 
                'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 
                'own', 'same', 'shant', 'she', 'shed', 'shell', 'shes', 'should', 'shouldnt', 'so', 'some', 'such', 
                'than', 'that', 'thats', 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'theres', 
                'these', 'they', 'theyd', 'theyll', 'theyre', 'theyve', 'this', 'those', 'through', 'to', 'too', 
                'under', 'until', 'up', 'very', 'was', 'wasnt', 'we', 'wed', 'well', 'were', 'weve', 'werent', 
                'what', 'whats', 'when', 'whens', 'where', 'wheres', 'which', 'while', 'who', 'whos', 'whom', 
                'why', 'whys', 'with', 'wont', 'would', 'wouldnt', 'you', 'youd', 'youll', 'youre', 'youve', 
                'your', 'yours', 'yourself', 'yourselves', 'story', 'chapter', 'event', 'character', 'characters'
            }

            for step_idx, step in enumerate(window_steps):
                step_lower = step.strip().lower()
                step_words = [
                    re.sub(r'[^a-z0-9]', '', w)
                    for w in step_lower.split()
                ]
                step_content_words = {
                    w for w in step_words
                    if len(w) > 4 and w not in stopwords and w not in char_names_lower
                }

                matched = False
                for scene in scenes or []:
                    scene_blob = " ".join([
                        str(scene.get("summary", "")),
                        " ".join(str(e) for e in scene.get("key_events", []) or []),
                    ]).lower()
                    
                    scene_words = [
                        re.sub(r'[^a-z0-9]', '', w)
                        for w in scene_blob.split()
                    ]
                    scene_content_words = {
                        w for w in scene_words
                        if len(w) > 4 and w not in stopwords and w not in char_names_lower
                    }

                    if step_content_words & scene_content_words:
                        matched = True
                        break

                if not matched:
                    raise RuntimeError(
                        f"Scene plan missed required premise step {start_idx + step_idx + 1}: '{step[:60]}...'"
                    )
