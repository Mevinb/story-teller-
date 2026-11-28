"""Character continuity: introductions, name detection, profiles for the writer prompt.

Mixin for :class:`pipeline.orchestrator.PipelineOrchestrator`; relies on its
attributes (state_manager, project_dir, models, agents, _emit/_log).
"""
import os
import json
import logging
import re

import config
from pipeline.orchestrator_shared import _GENERIC_CHARACTER_LABELS, resolve_explicit_pronouns

# Same logger name as before the split so log filtering is unchanged.
logger = logging.getLogger("pipeline.orchestrator")


class CharacterGuardMixin:
    def _names_in_text(self, text: str, state: dict) -> list[str]:
        found = []
        for name in state.get("characters", {}).keys():
            if re.search(r"\b" + re.escape(str(name).lower()) + r"\b", (text or "").lower()):
                found.append(name)
        return found

    @staticmethod
    def _sentences_from_step(step: str) -> list[str]:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", step or "")
            if len(s.strip()) > 8
        ]
        return sentences or [step.strip()]

    @staticmethod
    def _primary_character_name(state: dict) -> str:
        names = list(state.get("characters", {}).keys())
        return names[0] if names else ""

    @staticmethod
    def _infer_location_from_text(text: str) -> str:
        """
        Scan the step/summary text for recognisable location keywords and return
        a human-readable location string.  Falls back to a neutral placeholder so
        the writer is never locked to a wrong hardcoded setting.
        """
        text_lower = (text or "").lower()
        # Ordered longest/most-specific first so multi-word phrases beat
        # their substrings (e.g. "dance floor" beats "club").
        LOCATION_KEYWORDS = [
            ("dance floor", "Nightclub dance floor"),
            ("nightclub", "Nightclub"),
            ("living room", "Living room"),
            ("master bedroom", "Master bedroom"),
            ("dining table", "Dining room"),
            ("moves in", "Family home"),
            ("boutique", "Boutique / shopping area"),
            ("shopping", "Shopping area"),
            ("dress", "Shopping area"),
            ("apartment", "Apartment"),
            ("bedroom", "Bedroom"),
            ("kitchen", "Kitchen"),
            ("shower", "Bathroom / shower"),
            ("bathroom", "Bathroom / shower"),
            ("club", "Nightclub"),
            ("paris", "Paris"),
            ("restaurant", "Restaurant"),
            ("hotel", "Hotel room"),
            ("hospital", "Hospital"),
            ("dorm", "University dormitory"),
            ("campus", "University campus"),
            ("university", "University campus"),
            ("college", "University campus"),
            ("london", "London"),
            ("house", "Family home"),
            ("home", "Family home"),
        ]
        for keyword, label in LOCATION_KEYWORDS:
            if keyword in text_lower:
                return label
        return "As established in the story"

    @staticmethod
    def _infer_intimacy_from_text(text: str) -> str:
        """
        Scan step/summary text and return the appropriate intimacy_level string.
        Mirrors the keyword sets used by agents/planner.py so repair-fallback scenes
        get the correct writer mode (explicit/sensual/romantic/none).
        """
        text_lower = (text or "").lower()
        # Explicit sexual content markers
        EXPLICIT_KEYWORDS = (
            "sex", "fuck", "fucking", "blowjob", "deepthroat", "penetrat",
            "intercourse", "oral", "handjob", "fingering", "creampie",
            "orgasm", "cum", "ejaculat", "anal", "masturbat", "cock", "pussy",
            "clit", "rides", "riding", "makes love", "sleeps together",
            "spend the night together", "intense and overwhelming",
            "explicit", "erotic", "raw sex", "passionate sex",
        )
        # Sensual/foreplay markers
        SENSUAL_KEYWORDS = (
            "kiss", "kissing", "make out", "undress", "caress", "touch",
            "tease", "foreplay", "arousal", "desire", "seduce", "heated",
            "steamy", "passionate kiss", "bodies press", "dancing close",
            "pulls her closer",
        )
        # Romantic/tender markers
        ROMANTIC_KEYWORDS = (
            "romantic", "tender", "date", "confession", "cuddle",
            "intimate", "dinner", "candle",
        )
        if any(kw in text_lower for kw in EXPLICIT_KEYWORDS):
            return "explicit"
        if any(kw in text_lower for kw in SENSUAL_KEYWORDS):
            return "sensual"
        if any(kw in text_lower for kw in ROMANTIC_KEYWORDS):
            return "romantic"
        return "none"

    def _inject_missing_character_introductions(
        self,
        chapter_plan: dict,
        chapter_num: int,
        state: dict,
    ) -> dict:

        if chapter_num <= 1 or not isinstance(chapter_plan, dict):
            return chapter_plan

        introduced = self._introduced_character_names(chapter_num, state)
        all_names = list(state.get("characters", {}).keys())
        not_introduced = {name for name in all_names if name not in introduced}
        if not not_introduced:
            return chapter_plan

        events = self._normalize_text_list(chapter_plan.get("key_events"))
        if not events:
            fallback_event = str(chapter_plan.get("plot_direction", "")).strip()
            if fallback_event:
                events = [fallback_event]

        plan_blob = " ".join(
            [
                str(chapter_plan.get("chapter_title", "")),
                str(chapter_plan.get("plot_direction", "")),
                " ".join(events),
                json.dumps(chapter_plan.get("character_arcs", {}), ensure_ascii=False),
            ]
        ).lower()

        lead_name = self._primary_character_name(state) or "The protagonist"
        intro_events = []
        for name in all_names:
            if name not in not_introduced:
                continue
            if not re.search(r"\b" + re.escape(str(name).lower()) + r"\b", plan_blob):
                continue
            if any(self._event_introduces_character(event, name) for event in events):
                continue
            if str(name) == lead_name:
                intro_events.append(f"The chapter opens by introducing {name} on-page.")
            else:
                intro_events.append(f"{lead_name} meets {name} for the first time.")

        if not intro_events:
            return chapter_plan

        chapter_plan["key_events"] = intro_events + events
        chapter_plan["estimated_scenes"] = max(
            config.SCENES_PER_CHAPTER_MIN,
            min(len(chapter_plan["key_events"]), config.SCENES_PER_CHAPTER_MAX),
        )
        constraints = self._normalize_text_list(chapter_plan.get("constraints"))
        marker = "Ensure newly referenced characters are explicitly introduced on-page before private contact."
        if marker not in constraints:
            constraints.append(marker)
        chapter_plan["constraints"] = constraints
        return chapter_plan

    def _introduced_character_names(self, chapter_num: int, state: dict = None) -> set[str]:
        """Characters that have appeared in completed chapters or persisted plot history."""
        if chapter_num <= 1:
            return set()

        state = state or self.state_manager.state
        characters = list(state.get("characters", {}).keys())
        canonical_to_name = {
            re.sub(r"[^a-z0-9]+", "", re.sub(r"\([^)]*\)", "", name).strip().lower()): name
            for name in characters
        }
        evidence_parts = []

        plot = state.get("plot", {})
        for summary in plot.get("chapter_summaries", []):
            try:
                if int(summary.get("chapter", 0)) < chapter_num:
                    evidence_parts.append(str(summary.get("summary", "")))
            except (TypeError, ValueError):
                continue
        for event in plot.get("major_events", []):
            try:
                if int(event.get("chapter", 0)) < chapter_num:
                    evidence_parts.append(str(event.get("event", "")))
            except (TypeError, ValueError):
                continue

        for num in range(1, chapter_num):
            chapter_path = os.path.join(self.chapters_dir, f"chapter_{num:03d}.md")
            if os.path.exists(chapter_path):
                try:
                    with open(chapter_path, "r", encoding="utf-8") as f:
                        evidence_parts.append(f.read())
                except OSError:
                    pass

        evidence = "\n".join(evidence_parts).lower()
        introduced = set()
        for canonical, exact in canonical_to_name.items():
            if not canonical:
                continue
            exact_lower = str(exact).lower()
            exact_pattern = r"\b" + re.escape(exact_lower) + r"\b"
            short_name = re.sub(r"\([^)]*\)", "", str(exact)).strip().lower()
            short_pattern = r"\b" + re.escape(short_name) + r"\b" if short_name else ""
            canonical_pattern = r"\b" + re.escape(canonical) + r"\b"
            if (
                re.search(exact_pattern, evidence)
                or (short_pattern and re.search(short_pattern, evidence))
                or re.search(canonical_pattern, evidence)
            ):
                introduced.add(exact)
        return introduced

    def _append_character_introduction_anchor(self, context: str, chapter_num: int, state: dict) -> str:
        all_names = list(state.get("characters", {}).keys())
        introduced = self._introduced_character_names(chapter_num, state)
        if chapter_num <= 1:
            introduced_text = "None yet; chapter 1 must introduce characters in premise order."
        else:
            introduced_text = ", ".join(sorted(introduced)) or "None detected."
        not_introduced = [name for name in all_names if name not in introduced]
        not_introduced_text = ", ".join(not_introduced) or "None."
        return (
            f"{context.rstrip()}\n\n"
            "=== CHARACTER INTRODUCTION CONTINUITY ===\n"
            f"Already introduced on-page: {introduced_text}\n"
            f"Not introduced yet: {not_introduced_text}\n"
            "Hard rule: a not-yet-introduced character cannot text, call, flirt, coordinate, "
            "meet privately, or affect the plot until this chapter first shows their actual introduction/meeting."
        )

    @staticmethod
    def _event_introduces_character(text: str, name: str) -> bool:
        lowered = (text or "").lower()
        name_lower = str(name or "").lower()
        if name_lower not in lowered:
            return False
        intro_markers = (
            "meet", "meets", "meeting", "first encounter", "introduced",
            "introduces", "encounters", "runs into", "sees for the first time",
            "arrives", "arrival", "appears", "enters", "shows up", "named",
            "first sees", "first time seeing",
        )
        return any(marker in lowered for marker in intro_markers)

    def _validate_plan_character_introductions(self, chapter_plan: dict, chapter_num: int, state: dict) -> None:
        if chapter_num <= 1:
            return
        introduced = self._introduced_character_names(chapter_num, state)
        all_names = set(state.get("characters", {}).keys())
        not_introduced = all_names - introduced
        if not not_introduced:
            return

        events = chapter_plan.get("key_events", []) or []
        narrative_blob = " ".join(
            [
                str(chapter_plan.get("chapter_title", "")),
                str(chapter_plan.get("plot_direction", "")),
                " ".join(str(e) for e in events),
                " ".join(str(c) for c in chapter_plan.get("constraints", []) or []),
            ]
        ).lower()

        invalid = []
        for name in sorted(not_introduced):
            if str(name).lower() not in narrative_blob:
                continue
            if any(self._event_introduces_character(str(event), name) for event in events):
                continue
            if self._event_introduces_character(
                str(chapter_plan.get("plot_direction", "")),
                name,
            ):
                continue
            invalid.append(name)

        if invalid:
            raise RuntimeError(
                "Chapter plan violates character introduction continuity: "
                f"{', '.join(invalid)} used before being introduced. "
                "Planner must follow the next premise step in order."
            )

    def _validate_scene_character_introductions(self, scenes: list, chapter_num: int, state: dict) -> None:
        if chapter_num <= 1:
            return

        introduced = set(self._introduced_character_names(chapter_num, state))
        all_names = set(state.get("characters", {}).keys())
        private_markers = (
            "phone", "message", "messages", "text", "texts", "chat", "call",
            "private", "secretly talking", "coordinate", "coordination",
        )

        for scene in scenes or []:
            scene_num = scene.get("scene_number", "?")
            scene_blob = " ".join(
                [
                    str(scene.get("summary", "")),
                    str(scene.get("location", "")),
                    " ".join(str(e) for e in scene.get("key_events", []) or []),
                    str(scene.get("dialogue_notes", "")),
                ]
            )
            scene_blob_lower = scene_blob.lower()
            names_here = set(scene.get("characters_present", []) or [])
            names_here.update(
                name for name in all_names
                if re.search(r"\b" + re.escape(str(name).lower()) + r"\b", scene_blob_lower)
            )

            for name in sorted(names_here & (all_names - introduced)):
                introduces_now = self._event_introduces_character(scene_blob, name)
                if not introduces_now:
                    raise RuntimeError(
                        f"Scene {scene_num} uses {name} before they are introduced on-page. "
                        "Regenerate the chapter plan/scenes in premise order."
                    )
                if any(marker in scene_blob_lower for marker in private_markers):
                    raise RuntimeError(
                        f"Scene {scene_num} starts {name} in private contact before their first on-page meeting. "
                        "The scene must show the actual introduction first."
                    )
                introduced.add(name)

    @staticmethod
    def _looks_like_named_character(name: str) -> bool:
        cleaned = str(name or "").strip()
        if not cleaned:
            return False
        if cleaned.lower() in _GENERIC_CHARACTER_LABELS:
            return False
        if "," in cleaned or len(cleaned.split()) > 4:
            return False
        return cleaned[0].isupper() or "(" in cleaned

    # Two patterns to catch both "gives birth to Kai" and "Leo is born":
    _BIRTH_PATTERN_AFTER = re.compile(
        r"gives?\s+birth\s+to\s+(?:a\s+)?(?P<name>[A-Z][a-z]{2,})\b",
        re.IGNORECASE,
    )

    _BIRTH_PATTERN_BEFORE = re.compile(
        r"\b(?P<name>[A-Z][a-z]{2,})\s+is\s+born\b",
        re.IGNORECASE,
    )

    # Words that look like names but aren't (common false positives)
    _NOT_NAMES = {
        "fair", "fourth", "second", "third", "first", "another",
        "the", "dark", "light", "baby", "child", "boy", "girl",
    }

    def _build_character_profiles(
        self,
        scene: dict,
        chapter_num: int,
    ) -> str:
        """Return a formatted character-profiles block for the writer prompt.

        For each character in scene['characters_present'], include:
          - description (from state)
          - lifecycle stage (newborn / baby / toddler / child / teen / adult)
          - any behavioural constraints (e.g. 'cannot speak or act autonomously')

        The lifecycle stage is determined by checking the premise for birth
        events and comparing against the current chapter number.
        """
        state = self.state_manager.load()

        characters = state.get("characters", {})
        premise = state.get("metadata", {}).get("premise", "")

        # Build a mapping: character_name_lower -> chapter of birth (estimated)
        birth_chapter: dict[str, int] = {}
        if premise:
            # Parse premise to find birth events and map them to approximate
            # chapter numbers based on act ordering.
            acts = re.split(r"Act\s+\w+", premise, flags=re.IGNORECASE)
            total_acts = max(len(acts) - 1, 1)
            total_chapters = max(chapter_num, state.get("metadata", {}).get("total_chapters", 15))
            chapters_per_act = max(total_chapters / total_acts, 1)

            for act_idx, act_text in enumerate(acts):
                for pattern in (self._BIRTH_PATTERN_AFTER, self._BIRTH_PATTERN_BEFORE):
                    for m in pattern.finditer(act_text):
                        name = m.group("name").strip()
                        if name.lower() in self._NOT_NAMES:
                            continue
                        estimated_ch = int(act_idx * chapters_per_act) + 1
                        birth_chapter[name.lower()] = estimated_ch

        scene_chars = scene.get("characters_present", [])
        if not scene_chars:
            return ""

        lines = ["CHARACTER PROFILES (respect established pronouns, ages and lifecycle stages):"]
        for name in scene_chars:
            name_str = str(name).strip()
            char_info = characters.get(name_str) or self.state_manager.get_character(name_str) or {}
            desc = char_info.get("description", "").strip()
            role = char_info.get("role", "supporting")

            # Only explicit data counts; never guess and never persist from a
            # prompt builder (a guess would become canon and be enforced later).
            pronouns = resolve_explicit_pronouns(char_info)

            # Determine lifecycle stage
            name_lower = name_str.lower()
            # Also check first name only
            first_name_lower = name_lower.split()[0] if name_lower else name_lower

            born_at = birth_chapter.get(name_lower) or birth_chapter.get(first_name_lower)
            if born_at is not None:
                chapters_since_birth = max(0, chapter_num - born_at)
                if chapters_since_birth <= 0:
                    stage = "newborn (just born this chapter)"
                    constraint = "A newborn baby. Cannot speak, walk, or act. Can only cry, sleep, or be held."
                elif chapters_since_birth <= 1:
                    stage = "baby (infant)"
                    constraint = "A baby. Cannot speak sentences, walk independently, or have conversations."
                elif chapters_since_birth <= 3:
                    stage = "toddler"
                    constraint = "A toddler. May babble, toddle, reach for things. Cannot have adult conversations."
                elif chapters_since_birth <= 6:
                    stage = "young child"
                    constraint = "A young child. Can speak simple sentences, play, and express basic emotions."
                else:
                    stage = "child / growing up"
                    constraint = "A child growing up. Can speak and interact but is still a minor, not an adult."
            else:
                stage = "adult"
                constraint = ""

            pronoun_text = pronouns or "as established in prior prose"
            profile = f"  - {name_str} ({role}) [Pronouns: {pronoun_text}, Age/stage: {stage}]"
            if desc:
                profile += f": {desc}"
            if constraint:
                profile += f"\n    ⚠ CONSTRAINT: {constraint}"
            lines.append(profile)

        return "\n".join(lines)

    def _ensure_scene_characters_known(self, scene: dict) -> None:
        known_keys = {
            re.sub(r"[^a-z0-9]+", "", re.sub(r"\([^)]*\)", "", name).strip().lower())
            for name in self.state_manager.get_characters().keys()
        }
        new_chars = {}
        for name in scene.get("characters_present", []):
            canonical = re.sub(
                r"[^a-z0-9]+", "",
                re.sub(r"\([^)]*\)", "", str(name)).strip().lower(),
            )
            if canonical not in known_keys and self._looks_like_named_character(name):
                new_chars[str(name).strip()] = {
                    "description": "Supporting character introduced by the story.",
                    "role": "supporting",
                    "generated": True,
                }
        if new_chars:
            self.state_manager.apply_state_update({"characters": new_chars})
