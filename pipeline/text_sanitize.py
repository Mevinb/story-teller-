"""Scene-text cleanup: meta/reasoning stripping, repetition removal, endings.

Mixin for :class:`pipeline.orchestrator.PipelineOrchestrator`; relies on its
attributes (state_manager, project_dir, models, agents, _emit/_log).
"""
import logging
import re
from pipeline.errors import PipelineCancelledError
from pipeline.orchestrator_shared import _REASONING_BLOCK_RE, _REASONING_TAG_RE, _META_OUTPUT_RE

# Same logger name as before the split so log filtering is unchanged.
logger = logging.getLogger("pipeline.orchestrator")


class TextSanitizeMixin:
    @staticmethod
    def _sanitize_generated_text(text: str) -> str:
        cleaned = _REASONING_BLOCK_RE.sub("", text or "")
        cleaned = _REASONING_TAG_RE.sub("", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _looks_like_meta_output(text: str) -> bool:
        return bool(_META_OUTPUT_RE.search(text or ""))

    @classmethod
    def _remove_repeated_reference_sentences(cls, text: str, reference: str) -> str:
        """Drop long sentences copied from the prior scene/chapter ending."""
        if not text or not reference:
            return text

        reference_keys = {
            cls._sentence_key(sentence)
            for sentence in cls._split_sentences(reference)
            if len(sentence.split()) >= 8
        }
        if not reference_keys:
            return text

        # Work paragraph-by-paragraph to preserve prose structure
        paragraphs = re.split(r"\n{2,}", text)
        result_paragraphs = []
        total_removed = 0
        for para in paragraphs:
            kept = []
            for sentence in cls._split_sentences(para):
                key = cls._sentence_key(sentence)
                if len(sentence.split()) >= 8 and key in reference_keys:
                    total_removed += 1
                    continue
                kept.append(sentence)
            if kept:
                result_paragraphs.append(" ".join(kept))

        if not total_removed:
            return text

        logger.warning(
            "Removed %s sentence(s) copied from the previous scene ending",
            total_removed,
        )
        return "\n\n".join(result_paragraphs).strip() or text

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", text or "")
            if sentence.strip()
        ]

    @staticmethod
    def _sentence_key(sentence: str) -> str:
        return re.sub(r"[^a-z0-9']+", " ", sentence.lower()).strip()

    def _validate_scene_completion(self, scene_text: str, scene: dict, chapter_num: int) -> None:
        """Delegate scene validation to QualityController.

        Raises RuntimeError (for backward compatibility) if the scene fails.
        """
        result = self.quality_ctrl.validate(scene_text, scene, chapter_num)
        if result.ok:
            return
        scene_num = scene.get("scene_number", "?")
        if result.truncated:
            self._log(
                f"Scene {scene_num} rejected because it ends mid-sentence",
                level="warn",
                details={"chapter": chapter_num, "words": result.words},
            )
            raise RuntimeError(
                f"Scene {scene_num} in chapter {chapter_num} appears truncated. "
                "WIP checkpoint preserved; retry later to resume."
            )
        # Too short
        self._log(
            f"Scene {scene_num} rejected as incomplete",
            level="warn",
            details={
                "words": result.words,
                "minimum_words": result.minimum,
                "chapter": chapter_num,
            },
        )
        raise RuntimeError(
            f"Scene {scene_num} in chapter {chapter_num} is incomplete "
            f"({result.words} words; expected at least {result.minimum}). "
            "Generation likely stopped early due to rate limits or truncation."
        )

    def _fix_truncated_ending(self, scene_text: str, scene: dict) -> str:
        """Attempt to complete a scene that ends mid-sentence by generating
        a short continuation.  Returns the fixed text, or the original if
        the fix fails."""
        if not scene_text or re.search(r'[.!?]["\']?\s*$', scene_text):
            return scene_text  # Not truncated

        scene_num = scene.get("scene_number", "?")
        self._log(
            f"Scene {scene_num}: attempting to fix truncated ending...",
            level="info",
        )

        # Take the last ~300 chars as context for the completion
        tail = scene_text[-300:].strip()
        fix_prompt = (
            "The following prose scene was cut off mid-sentence. "
            "Write ONLY the remaining 1-3 sentences to complete the final thought naturally. "
            "Do NOT repeat any of the existing text. Output ONLY the missing ending.\n\n"
            f"=== SCENE ENDING (cut off) ===\n{tail}"
        )
        try:
            completion = self.writer._generate_with_fallback(
                fix_prompt,
                "Complete the scene's final sentence naturally. Output only the missing text.",
                max_tokens=200,
            )
            completion = self._sanitize_generated_text(completion or "")
            if completion and len(completion.split()) < 80:
                fixed = f"{scene_text.rstrip()} {completion.lstrip()}".strip()
                if re.search(r'[.!?]["\']?\s*$', fixed):
                    self._log(
                        f"Scene {scene_num}: truncation fixed successfully",
                        level="success",
                    )
                    return fixed
        except PipelineCancelledError:
            raise
        except Exception as e:
            self._log(
                f"Scene {scene_num}: truncation fix failed: {e}",
                level="warn",
            )
        return scene_text

    @staticmethod
    def _extract_ending(text: str, max_chars: int = 420) -> str:
        """Extract a short complete-sentence tail for continuity prompts.

        Increased to 4 sentences / 420 chars so the next writer call
        has enough context about where the story is, not just the last line.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return ""

        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            return cleaned[-max_chars:]

        tail = " ".join(sentences[-4:]).strip()
        if len(tail) <= max_chars:
            return tail
        return tail[-max_chars:].lstrip()

    @staticmethod
    def _extract_scene_location(text: str) -> str:
        """Infer the dominant location from the tail of a scene.

        Populates ``prev_location`` in the next scene plan so the writer
        prompt detects location changes and mandates a transition paragraph.
        Returns a short string like 'Living room' or '' if unclear.
        """
        if not text:
            return ""
        tail = (text or "")[-700:].lower()
        location_patterns = [
            r"(?:in|at|inside|outside|back at|into|through)\s+(?:the\s+)?([a-z][a-z \'\-]{3,35}?)(?:[,.\n]|$)",
            r"(?:her|his|their|the)\s+([a-z]{3,20}(?:\s+[a-z]{2,15})?)\s+(?:room|apartment|office|house|flat|car|bus|bed|kitchen|bathroom|hallway)",
        ]
        for pat in location_patterns:
            m = re.search(pat, tail)
            if m:
                loc = m.group(1).strip().rstrip(".,;")
                if 3 < len(loc) < 40:
                    return loc.title()
        return ""
