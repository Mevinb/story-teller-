"""Constants and pure helpers shared by the orchestrator and its mixins."""
import os
import re

import config


_REASONING_BLOCK_RE = re.compile(
    r"<(?:think|analysis|reasoning)>.*?</(?:think|analysis|reasoning)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_REASONING_TAG_RE = re.compile(r"</?(?:think|analysis|reasoning)>", flags=re.IGNORECASE)
_PROJECT_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_CHAPTER_FILE_RE = re.compile(r"^chapter_(\d{3,})\.md$")
_META_OUTPUT_RE = re.compile(
    r"(?im)^\s*(?:thinking process|analysis|step[- ]by[- ]step|analyze the request|"
    r"professional fiction editor|task:|goals:|constraints:|output:|"
    r"\d+\.\s+\*\*analyze|\*\s+\*\*role:)"
)
_GENERIC_CHARACTER_LABELS = {
    "class", "classmates", "students", "group", "crowd", "passengers",
    "people", "onlookers", "everyone", "men", "women",
}
_FUTURE_MARKER_TOKEN_STOPWORDS = {
    # Conjunctions / prepositions
    "with", "while", "from", "that", "this", "then", "their", "also", "when",
    "after", "into", "over", "upon", "about", "through", "during",
    # Common narrative verbs — appear in virtually every premise step
    "becomes", "starts", "continues", "begins", "tries", "tries", "finds",
    "feels", "knows", "goes", "gets", "lets", "puts", "uses", "sees",
    "come", "comes", "make", "makes", "take", "takes", "give", "gives",
    "thinking", "feeling", "noticing", "realizing", "realises", "realizes",
    "discovering", "discovering", "just", "only", "more", "suddenly",
    "scene", "scenes", "chapter", "story", "event",
}

PIPELINE_GRAPH = {
    "start": ["planner_context"],
    "planner_context": ["planner"],
    "planner": ["scene_planner"],
    "scene_planner": ["scene_loop"],
    "scene_loop": ["persist"],
    "persist": ["end"],
}

SCENE_GRAPH = {
    "start": ["writer"],
    "writer": ["critic"],
    "critic": ["decision"],
    "decision": ["writer", "editor"],
    "editor": ["verifier"],
    "verifier": ["writer", "end"],
}

MANUAL_SCENE_ENHANCER_SYSTEM = (
    "You are a prompt enhancer for fiction scene plans. "
    "Expand a user's brief into concrete, production-ready scene instructions. "
    "CRITICAL RULE: You must ONLY describe events the user explicitly mentioned in their brief. "
    "Do NOT invent new story events, new scenes, or story progression beyond what the user wrote. "
    "Your job is to add HOW-TO-WRITE detail (mood, sensory cues, tone), NOT to advance the story further. "
    "The scene ends exactly where the user's brief ends — no continuation, no aftermath, no next steps. "
    "ANTI-REPETITION: Check the 'Previously completed scenes' section carefully. "
    "Do NOT produce a summary or key_events that overlap with events already written. "
    "Your scene must start where the previous scene ended and cover NEW ground only. "
    "Return JSON only."
)

MANUAL_SCENE_ENHANCER_PROMPT = """Convert this user scene brief into a detailed scene plan.

Chapter title: {chapter_title}
Scene number: {scene_number}
User brief: {scene_brief}
Pacing: {pacing}
Known character names: {character_names}
Previously completed scenes in this chapter:
{previous_scenes_summary}
Story context:
{context}

Requirements:
- SCOPE LOCK: Only include events and beats that the user EXPLICITLY described in their brief.
  Do NOT add new events, future scenes, or story beats not present in the brief.
  The scene ends exactly where the brief ends — do not extend it further.
- PRESERVE the user's original theme and intent. Do not overdrift or change what happens.
- Preserve every distinct user-provided beat in order; do not merge away introductions, arrivals, departures, or first meetings.
- Keep the user's wording in the summary where possible — refine, don't replace.
- Add only HOW-TO-WRITE detail: mood cues, sensory notes, character actions, dialogue hints.
- Use exact known character names when applicable.
- ANTI-REPETITION RULE: Read the 'Previously completed scenes' section VERY carefully.
  If a scene ending is listed, the new scene MUST start from that exact moment.
  Do NOT produce key_events that describe events already covered in previous scenes.
  Do NOT re-introduce characters, locations, or situations that were already established.
- If previous scenes are listed, ensure strict continuity: this scene picks up exactly
  where the last scene's ending left off. No recap, no re-introduction.
- Keep the user's core action on-page in this scene. Do NOT convert the brief into aftermath-only framing.
- Do not add meta text or commentary.
- key_events must map 1:1 to user-provided beats. Do not invent extra key events.
"""


def normalize_project_name(name: str) -> str:
    """Convert user-facing titles/names into safe project directory names."""
    slug = (name or "").strip().lower().replace(" ", "_").replace("'", "")
    slug = _PROJECT_SLUG_RE.sub("_", slug)
    slug = re.sub(r"_+", "_", slug).strip("._-")
    return slug[:80] or "untitled"


_GENDER_PRONOUNS = {
    "female": "she/her", "woman": "she/her", "girl": "she/her",
    "male": "he/him", "man": "he/him", "boy": "he/him",
    "non-binary": "they/them", "nonbinary": "they/them", "enby": "they/them",
    "synthetic": "it/its", "robot": "it/its", "machine": "it/its", "android": "it/its", "ai": "it/its",
}
_DECLARED_PRONOUNS_RE = re.compile(r"\b(she/her|he/him|they/them|it/its|xe/xem|ze/zir)\b", re.IGNORECASE)
_DESCRIPTION_PRONOUN_CUES = {
    "she/her": {"she", "her", "hers", "herself"},
    "he/him": {"he", "him", "his", "himself"},
}
_DESCRIPTION_IDENTITY_CUES = {
    "she/her": {"female", "woman", "girl", "lady"},
    "he/him": {"male", "man", "boy"},
    "it/its": {"synthetic", "android", "robot", "automaton", "construct", "golem"},
}


def _single_cue(words: set, cues: dict) -> str:
    hits = [pronouns for pronouns, cue_words in cues.items() if words & cue_words]
    return hits[0] if len(hits) == 1 else ""


def resolve_explicit_pronouns(char_info: dict) -> str:
    """Return pronouns stated by the character's state, else ''.

    Sources, in order: the ``pronouns`` field, the ``gender`` field, a literal
    "she/her"-style declaration in the description, then *unambiguous*
    description cues (only one gender's pronouns, or one identity word).
    Conflicting cues yield '' — never a guess from the character's name.
    """
    pronouns = str(char_info.get("pronouns", "") or "").strip()
    if pronouns:
        return pronouns
    gender = str(char_info.get("gender", "") or "").strip().lower()
    if gender in _GENDER_PRONOUNS:
        return _GENDER_PRONOUNS[gender]
    description = str(char_info.get("description", "") or "")
    declared = _DECLARED_PRONOUNS_RE.search(description)
    if declared:
        return declared.group(1).lower()
    words = set(re.findall(r"[a-z]+", description.lower()))
    return _single_cue(words, _DESCRIPTION_PRONOUN_CUES) or _single_cue(words, _DESCRIPTION_IDENTITY_CUES)


def _safe_project_dir(project_name: str) -> tuple[str, str]:
    normalized = normalize_project_name(project_name)
    base = os.path.abspath(config.PROJECTS_DIR)
    project_dir = os.path.abspath(os.path.join(base, normalized))
    if os.path.commonpath([base, project_dir]) != base:
        raise ValueError(f"Unsafe project name: {project_name!r}")
    return normalized, project_dir
