"""
Structured State Manager — JSON-based deterministic memory.
Provides CRUD operations for characters, world, plot, and metadata.
Thread-safe with atomic writes and change history tracking.

Upgraded with narrative evolution support:
- Emotional history tracking
- Dynamic importance scoring
- Character lifecycle states
- Rich relationship graphs
- Story event log
- Legend memory (permanent truths)
- Scene transition states
- Narrative phase tracking
"""
import glob
import json
import os
import shutil
import logging
import re
import tempfile
from datetime import datetime
from typing import Optional, Callable
from copy import deepcopy
from contextlib import contextmanager
import threading

from pipeline.project_lock import state_guard

try:
    from rapidfuzz import fuzz as _fuzz
except ImportError:
    _fuzz = None

logger = logging.getLogger(__name__)

# ─── Nickname / Alias Map ────────────────────────────────────────────
# Common nicknames mapped to canonical full names for fuzzy matching.
NICKNAME_MAP = {
    "liz": "elizabeth", "beth": "elizabeth", "lizzy": "elizabeth",
    "mike": "michael", "mikey": "michael",
    "bob": "robert", "bobby": "robert", "rob": "robert",
    "bill": "william", "billy": "william", "will": "william",
    "dick": "richard", "rick": "richard", "ricky": "richard",
    "jim": "james", "jimmy": "james", "jamie": "james",
    "joe": "joseph", "joey": "joseph",
    "tom": "thomas", "tommy": "thomas",
    "dave": "david", "davy": "david",
    "nick": "nicholas", "nicky": "nicholas",
    "alex": "alexander", "al": "albert",
    "kate": "katherine", "kathy": "katherine", "katie": "katherine",
    "jen": "jennifer", "jenny": "jennifer",
    "sam": "samuel", "sammy": "samuel",
    "dan": "daniel", "danny": "daniel",
    "ed": "edward", "eddie": "edward",
    "charlie": "charles", "chuck": "charles",
    "matt": "matthew", "matty": "matthew",
    "pat": "patrick", "paddy": "patrick",
    "tony": "anthony",
    "steve": "steven", "stevie": "steven",
    "chris": "christopher",
    "ben": "benjamin", "benny": "benjamin",
    "ted": "theodore", "teddy": "theodore",
    "max": "maximilian",
    "maggie": "margaret", "meg": "margaret",
    "sue": "susan", "suzy": "susan",
    "becky": "rebecca", "becca": "rebecca",
}

FUZZY_MATCH_THRESHOLD = 85  # rapidfuzz ratio threshold


_HONORIFIC_PREFIXES = (
    "lady", "lord", "inquisitor", "commander", "captain", "dr", "doctor",
    "prof", "professor", "sir", "baron", "baroness", "count", "countess",
    "duke", "duchess", "prince", "princess", "king", "queen", "father",
    "mother", "brother", "sister", "officer", "lieutenant", "general",
    "colonel", "sergeant", "admiral", "agent", "master", "mistress",
)


def _canonical_character_key(name: str) -> str:
    """Normalize character names so aliases map to the same identity.

    Process:
    1. Strip parentheticals and lowercase
    2. Strip leading honorifics / titles (e.g. 'Lady Seraphina' -> 'Seraphina')
    3. Remove non-alphanumeric characters
    4. Apply nickname map (e.g. 'liz' -> 'elizabeth')
    """
    if not isinstance(name, str):
        return ""
    # "Raj (Bus Driver)" -> "raj"
    without_parenthetical = re.sub(r"\([^)]*\)", "", name).strip().lower()
    for prefix in _HONORIFIC_PREFIXES:
        if without_parenthetical.startswith(prefix + " "):
            without_parenthetical = without_parenthetical[len(prefix) + 1:].strip()
            break
    stripped = re.sub(r"[^a-z0-9]+", "", without_parenthetical)
    # Apply nickname map
    return NICKNAME_MAP.get(stripped, stripped)


def _fuzzy_match_character(name: str, existing_names: dict) -> Optional[str]:
    """Try to fuzzy-match a character name against existing names.

    Args:
        name: The name to look up.
        existing_names: Dict of canonical_key -> display_name.

    Returns:
        The matched display name, or None.
    """
    if _fuzz is None:
        return None
    target = _canonical_character_key(name)
    if not target:
        return None
    best_score = 0
    best_match = None
    for canonical, display in existing_names.items():
        score = _fuzz.ratio(target, canonical)
        if score > best_score and score >= FUZZY_MATCH_THRESHOLD:
            best_score = score
            best_match = display
    return best_match


def _normalize_traits_list(traits: list) -> list:
    """
    Normalize traits while removing obvious mutually-exclusive duplicates
    that cause false consistency blockers.
    """
    if not isinstance(traits, list):
        return []

    cleaned = []
    seen = set()
    for raw in traits:
        trait = str(raw).strip()
        if not trait:
            continue
        key = re.sub(r"\s+", " ", trait.lower())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(trait)

    lower_map = {trait: trait.lower() for trait in cleaned}

    def has_any(markers: tuple[str, ...]) -> bool:
        for val in lower_map.values():
            if any(marker in val for marker in markers):
                return True
        return False

    has_experienced = has_any(("experienced", "post-virginity", "no longer virgin", "lost virginity"))
    has_virgin = has_any((" virgin", "virgin ", "virgin)", "virginity")) or any(
        val == "virgin" for val in lower_map.values()
    )

    if has_experienced and has_virgin:
        filtered = []
        for trait in cleaned:
            val = trait.lower()
            # Keep timeline-style constraints like "virgin (until X)".
            if "virgin" in val and "until" not in val and "post-virginity" not in val:
                continue
            filtered.append(trait)
        cleaned = filtered

    # Re-dedupe after filtering.
    deduped = []
    seen2 = set()
    for trait in cleaned:
        key = re.sub(r"\s+", " ", trait.lower())
        if key in seen2:
            continue
        seen2.add(key)
        deduped.append(trait)
    return deduped


def _empty_state() -> dict:
    """Returns a blank story state template.

    Includes evolution engine fields:
    - narrative_phase: Current story phase
    - story_events: Structured event log
    - legend_memory: Permanent truths
    - transitions: Scene transition states
    """
    return {
        "metadata": {
            "title": "",
            "genre": "",
            "premise": "",
            "themes": [],
            "setting": "",
            "current_chapter": 0,
            "total_scenes_written": 0,
            "state_version": 0,
            "narrative_phase": "introduction",
            # Tracks the 0-based index of the last premise step fully covered.
            # -1 means no steps have been covered yet (fresh story).
            "premise_step_completed": -1,
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        },
        "characters": {},
        # Authoritative entity registry (id -> record). Canonical identity layer
        # that aliases map to; the verifier uses this to catch dead-character
        # revivals and implicit new entities.
        "entities": {},
        "world": {
            "locations": {},
            "rules": [],
            "timeline": [],
        },
        "plot": {
            "major_events": [],
            "unresolved_threads": [],
            "foreshadowing": [],
            "chapter_summaries": [],
            "story_events": [],
            "legend_memory": [],
        },
        "transitions": [],
    }


def _merge_character_records(primary: dict, duplicate: dict) -> dict:
    """Merge duplicate character aliases without discarding richer primary data."""
    primary = primary or {}
    duplicate = duplicate or {}

    if not primary.get("description") and duplicate.get("description"):
        primary["description"] = duplicate["description"]

    if primary.get("role") != "main" and duplicate.get("role"):
        primary["role"] = duplicate["role"]

    trait_set = set(primary.get("traits", []))
    trait_set.update(duplicate.get("traits", []))
    primary["traits"] = _normalize_traits_list(list(trait_set))

    primary.setdefault("relationships", {}).update(duplicate.get("relationships", {}))

    state = primary.setdefault("state", {"emotion": "neutral", "location": "", "goal": ""})
    for key, value in duplicate.get("state", {}).items():
        if value and not state.get(key):
            state[key] = value

    progression = primary.setdefault("arc_progression", [])
    for item in duplicate.get("arc_progression", []):
        entry = str(item).strip()
        if entry and entry not in progression:
            progression.append(entry)

    return primary


def _create_default_character(info: Optional[dict] = None) -> dict:
    """Returns a fully populated default character dictionary to maintain schema consistency."""
    info = info or {}
    role = info.get("role", "supporting")
    return {
        "description": info.get("description", ""),
        "gender": info.get("gender", ""),
        "pronouns": info.get("pronouns", ""),
        "personality": info.get("personality", []),
        "speech_patterns": info.get("speech_patterns", []),
        "traits": info.get("traits", []),
        "relationships": info.get("relationships", {}),
        "goals": info.get("goals", []),
        "fears": info.get("fears", []),
        "knowledge": info.get("knowledge", []),
        "state": info.get("state", {
            "emotion": "neutral",
            "location": "",
            "goal": "",
        }),
        "arc_progression": info.get("arc_progression", []),
        "role": role,
        # Evolution engine fields
        "emotional_history": info.get("emotional_history", []),
        "importance_score": info.get("importance_score", 0.7 if role == "main" else 0.3),
        "mention_count": info.get("mention_count", 0),
        "dialogue_density": info.get("dialogue_density", 0.0),
        "status": info.get("status", "active"),
        "first_seen": info.get("first_seen", 0),
        "last_seen": info.get("last_seen", 0),
        "aliases": info.get("aliases", []),
        "arc_progression_data": info.get("arc_progression_data", {}),
        "story_events_involved": info.get("story_events_involved", 0),
        "generated": info.get("generated", False),
    }


def _create_default_entity(name: str, entity_type: str = "character", chapter: int = 0,
                           aliases: Optional[list] = None, status: str = "active") -> dict:
    """Return a well-formed entity registry record for ``name``."""
    return {
        "id": _canonical_character_key(name),
        "canonical_name": str(name).strip(),
        "type": entity_type,
        "aliases": [str(a).strip() for a in (aliases or []) if str(a).strip()],
        "first_chapter": int(chapter or 0),
        "status": status,
    }


def _fuzzy_match_entity(name: str, existing_entities: dict) -> Optional[str]:
    """Fuzzy-match a name against existing entity records (by canonical name).

    Returns the canonical name of the matched entity, or None.
    """
    if _fuzz is None:
        return None
    target = _canonical_character_key(name)
    if not target:
        return None
    best_score = 0
    best_match = None
    for entity_id, record in existing_entities.items():
        if not isinstance(record, dict):
            continue
        canonical = _canonical_character_key(record.get("canonical_name", entity_id))
        score = _fuzz.ratio(target, canonical)
        if score > best_score and score >= FUZZY_MATCH_THRESHOLD:
            best_score = score
            best_match = record.get("canonical_name", entity_id)
    return best_match


class StateManager:
    """
    Manages the structured JSON state for a story project.
    This is the 'hard memory' — deterministic facts the model must respect.
    """
    # Individual requests and background jobs create separate StateManager
    # instances for the same project.  An instance lock alone therefore cannot
    # prevent stale snapshots from overwriting a newer change.
    _PROJECT_LOCKS: dict[str, threading.RLock] = {}
    _PROJECT_LOCKS_GUARD = threading.Lock()

    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.state_path = os.path.join(project_dir, "state.json")
        self.history_path = os.path.join(project_dir, "state_history.jsonl")
        # Reentrant: locked transitions may legitimately read state via
        # helpers that go through the `state` property.
        self._lock = threading.RLock()
        self._state: Optional[dict] = None

    @contextmanager
    def _project_lock(self):
        key = os.path.abspath(self.project_dir)
        with self._PROJECT_LOCKS_GUARD:
            lock = self._PROJECT_LOCKS.setdefault(key, threading.RLock())
        with lock, state_guard(self.project_dir):
            yield

    # ─── Core I/O ────────────────────────────────────────────────────

    def load(self) -> dict:
        """Load state from disk, or create a fresh one."""
        with self._project_lock(), self._lock:
            # Always refresh a public read.  A request-scoped manager must not
            # keep returning data superseded by a generator or another request.
            self._state = None
            self._ensure_loaded_locked()
            return deepcopy(self._state)

    def reset_generated(self) -> None:
        """Reset all AI-generated content while preserving user-entered data.

        Keeps: metadata (title, genre, premise, themes, setting), character
               definitions (description, traits, role), world
        Clears: ALL generated runtime data — plot events, story_events,
                legend_memory, foreshadowing, unresolved_threads,
                chapter_summaries, transitions, narrative_phase, and all
                per-character runtime fields (emotional_history,
                arc_progression, arc_progression_data, mention_count,
                dialogue_density, importance_score, first_seen, last_seen,
                story_events_involved, state); plus on-disk generated
                artifacts (chapter files, logs, vector index, state history,
                combined manuscripts, analyses, world bible).
        """
        _CHAR_RUNTIME_DEFAULTS = {
            "arc_progression": [],
            "arc_progression_data": {},
            "emotional_history": [],
            "mention_count": 0,
            "dialogue_density": 0.0,
            "importance_score": 0.7,  # will be re-scored on generation
            "first_seen": 0,
            "last_seen": 0,
            "story_events_involved": 0,
            "state": {"emotion": "neutral", "goal": "", "location": ""},
        }

        def mutator(current: dict) -> dict:
            # Fully wipe all generated plot data including evolution engine fields
            current["plot"] = {
                "major_events": [],
                "unresolved_threads": [],
                "foreshadowing": [],
                "chapter_summaries": [],
                "story_events": [],
                "legend_memory": [],
            }
            # Wipe top-level transitions list (scene-transition carry-over)
            current["transitions"] = []
            # Reset narrative tracking metadata
            current["metadata"]["current_chapter"] = 0
            current["metadata"]["total_scenes_written"] = 0
            current["metadata"]["narrative_phase"] = "introduction"
            current["metadata"]["premise_step_completed"] = -1
            # Strip all AI-generated runtime fields from every character
            for char in current.get("characters", {}).values():
                if not isinstance(char, dict):
                    continue
                for field, default in _CHAR_RUNTIME_DEFAULTS.items():
                    char[field] = deepcopy(default)
                # Also remove loose top-level generated keys written by older code
                for stale_key in ("emotion", "location", "goal"):
                    char.pop(stale_key, None)
                # A reset starts a new timeline, so lifecycle facts from the
                # discarded one (for example "dead") must not survive.
                char["status"] = "active"
            self._sync_character_entities_in_state(
                current, remove_missing_characters=True,
            )
            return current

        self._transition("reset_generated", {}, mutator)

        chapters_dir = os.path.join(self.project_dir, "chapters")
        if os.path.exists(chapters_dir):
            for f in os.listdir(chapters_dir):
                path = os.path.join(chapters_dir, f)
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            logger.info("Cleared all chapter files")

        logs_dir = os.path.join(self.project_dir, "logs")
        if os.path.exists(logs_dir):
            for f in os.listdir(logs_dir):
                path = os.path.join(logs_dir, f)
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
            logger.info("Cleared all log files")

        vector_index_dir = os.path.join(self.project_dir, "vector_index")
        if os.path.exists(vector_index_dir):
            shutil.rmtree(vector_index_dir)
            os.makedirs(vector_index_dir)
            logger.info("Cleared vector store")

        # Generated artifacts that survive the chapter files they were built
        # from (polished combines, analyses, world bible). Backups and exports
        # are kept.
        for pattern in (
            "combined_original*.md",
            "combined_polished*.md",
            "story_analysis*.md",
            "world_bible.md",
            "world_bible.json",
        ):
            for path in glob.glob(os.path.join(self.project_dir, pattern)):
                if os.path.isfile(path) and not os.path.islink(path):
                    os.remove(path)
            logger.info("Cleared generated artifacts: %s", pattern)

        if os.path.exists(self.history_path):
            os.remove(self.history_path)

        logger.info("Reset all generated content — user data preserved")

    def save(self) -> None:
        """Save current state to disk with atomic write."""
        with self._project_lock(), self._lock:
            self._ensure_loaded_locked()
            self._save_locked()

    def _save_locked(self) -> None:
        """Internal save — caller must hold the lock."""
        meta = self._state.setdefault("metadata", {})
        meta["state_version"] = int(meta.get("state_version", 0)) + 1
        self._state["metadata"]["updated_at"] = datetime.now().isoformat()
        os.makedirs(self.project_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".state.", suffix=".tmp", dir=self.project_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.state_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _log_change(self, action: str, data: dict) -> None:
        """Append a change entry to the history log."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "data": data,
        }
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _ensure_loaded_locked(self) -> None:
        if self._state is not None:
            return
        if os.path.exists(self.state_path):
            with open(self.state_path, "r", encoding="utf-8") as f:
                self._state = json.load(f)
            self._state.setdefault("metadata", {})
            self._state["metadata"].setdefault("state_version", 0)
            changed = self._dedupe_characters_locked()
            if self._backfill_entities_locked():
                changed = True
            if changed:
                self._save_locked()
            logger.debug(f"State loaded from {self.state_path}")
        else:
            self._state = _empty_state()
            self._save_locked()
            logger.info(f"Created fresh state at {self.state_path}")

    def _backfill_entities_locked(self) -> bool:
        """Derive entity registry records from existing characters/locations.

        Idempotent migration so legacy projects (and projects that predate the
        ``entities`` field) are automatically covered without manual fixes.
        Returns True if the state was modified.
        """
        entities = self._state.setdefault("entities", {})
        if not isinstance(entities, dict):
            self._state["entities"] = entities = {}
        changed = False

        for name, info in self._state.get("characters", {}).items():
            if not isinstance(info, dict):
                info = {}
            entity_id = _canonical_character_key(name)
            if entity_id in entities:
                continue
            entities[entity_id] = _create_default_entity(
                name,
                entity_type="character",
                chapter=int(info.get("first_seen") or 0),
                aliases=info.get("aliases", []),
                status=str(info.get("status", "active")),
            )
            changed = True
            logger.info("Registered character entity '%s'", name)

        for name, info in self._state.get("world", {}).get("locations", {}).items():
            entity_id = _canonical_character_key(name)
            if entity_id in entities:
                continue
            entities[entity_id] = _create_default_entity(
                name,
                entity_type="location",
                chapter=0,
                aliases=info.get("aliases", []) if isinstance(info, dict) else [],
                status="active",
            )
            changed = True
            logger.info("Registered location entity '%s'", name)

        before = deepcopy(entities)
        self._sync_character_entities_in_state(self._state)
        return changed or entities != before

    def _dedupe_characters_locked(self) -> bool:
        chars = self._state.get("characters", {})
        if not isinstance(chars, dict):
            self._state["characters"] = {}
            return True

        deduped = {}
        canonical_to_name = {}
        changed = False
        for name, info in chars.items():
            canonical = _canonical_character_key(name)
            if canonical and canonical in canonical_to_name:
                target_name = canonical_to_name[canonical]
                deduped[target_name] = _merge_character_records(deduped[target_name], info)
                changed = True
                logger.info("Merged duplicate character alias '%s' into '%s'", name, target_name)
                continue

            canonical_to_name[canonical] = name
            deduped[name] = info

        if changed:
            self._state["characters"] = deduped
        return changed

    def _transition(self, action: str, data: dict, mutator: Callable[[dict], dict]) -> None:
        with self._project_lock(), self._lock:
            # Mutate the latest on-disk version while holding the project-wide
            # lock.  This prevents one manager's cached full document from
            # clobbering a different manager's intervening update.
            self._state = None
            self._ensure_loaded_locked()
            next_state = mutator(deepcopy(self._state))
            if not isinstance(next_state, dict):
                raise ValueError(f"State transition '{action}' did not return a dict")
            self._state = next_state
            self._save_locked()
            self._log_change(action, data)

    def replace_state(self, state: dict, action: str = "replace_state") -> dict:
        """Atomically replace state from a trusted in-process recovery snapshot."""
        if not isinstance(state, dict):
            raise ValueError("state replacement must be a dictionary")

        snapshot = deepcopy(state)

        def mutator(_: dict) -> dict:
            return deepcopy(snapshot)

        self._transition(action, {}, mutator)
        return self.load()

    def mutate_state(self, action: str, data: dict, mutator: Callable[[dict], None]) -> dict:
        """Apply an in-place mutation to the latest state through the normal transaction path."""
        def transition(current: dict) -> dict:
            mutator(current)
            return current

        self._transition(action, data, transition)
        return self.load()

    @staticmethod
    def _sync_character_entities_in_state(
        state: dict, *, remove_missing_characters: bool = False,
    ) -> None:
        """Keep the character map and authoritative entity registry aligned."""
        characters = state.setdefault("characters", {})
        entities = state.setdefault("entities", {})
        if not isinstance(characters, dict):
            state["characters"] = characters = {}
        if not isinstance(entities, dict):
            state["entities"] = entities = {}

        character_ids = set()
        for name, info in characters.items():
            if not isinstance(info, dict):
                continue
            entity_id = _canonical_character_key(name)
            if not entity_id:
                continue
            character_ids.add(entity_id)
            existing = entities.get(entity_id)
            aliases = set(info.get("aliases", []))
            if isinstance(existing, dict):
                aliases.update(existing.get("aliases", []))
            entities[entity_id] = _create_default_entity(
                name,
                entity_type="character",
                chapter=int(info.get("first_seen") or 0),
                aliases=sorted(str(a).strip() for a in aliases if str(a).strip()),
                status=str(info.get("status", "active")),
            )

        if remove_missing_characters:
            for entity_id, record in list(entities.items()):
                if (
                    isinstance(record, dict)
                    and record.get("type") == "character"
                    and entity_id not in character_ids
                ):
                    entities.pop(entity_id, None)

    # ─── State Access ────────────────────────────────────────────────

    @property
    def state(self) -> dict:
        """Return a deep copy of the current state.

        Callers must never mutate this dict directly — it is a snapshot.
        All mutations go through transition methods so writes stay atomic
        and are recorded in the change history.
        """
        with self._project_lock(), self._lock:
            self._ensure_loaded_locked()
            return deepcopy(self._state)

    def get_metadata(self) -> dict:
        return deepcopy(self.state.get("metadata", {}))

    def get_characters(self) -> dict:
        return deepcopy(self.state.get("characters", {}))

    def get_character(self, name: str) -> Optional[dict]:
        chars = self.state.get("characters", {})
        target = _canonical_character_key(name)
        # Case-insensitive lookup
        for key, val in chars.items():
            if key.lower() == name.lower() or _canonical_character_key(key) == target:
                return deepcopy(val)
        return None

    def get_world(self) -> dict:
        return deepcopy(self.state.get("world", {}))

    def get_plot(self) -> dict:
        return deepcopy(self.state.get("plot", {}))

    # ─── Entity Registry ─────────────────────────────────────────────

    def get_entities(self) -> dict:
        """Return a deep copy of the authoritative entity registry."""
        return deepcopy(self.state.get("entities", {}))

    def resolve_entity_name(self, name: str) -> Optional[str]:
        """Map any alias/nickname/fuzzy variant to the canonical entity name.

        Returns the canonical name or None if the name cannot be resolved to a
        known entity.
        """
        if not name or not isinstance(name, str):
            return None
        entities = self.state.get("entities", {})
        target = _canonical_character_key(name)
        for entity_id, record in entities.items():
            if not isinstance(record, dict):
                continue
            canonical = _canonical_character_key(record.get("canonical_name", entity_id))
            if target and target == canonical:
                return record.get("canonical_name", entity_id)
            for alias in record.get("aliases", []):
                if target and target == _canonical_character_key(alias):
                    return record.get("canonical_name", entity_id)
        fuzzy = _fuzzy_match_entity(name, entities)
        if fuzzy:
            return fuzzy
        # Fall back to the character map (keeps backward compatibility)
        chars = self.state.get("characters", {})
        for key in chars:
            if key.lower() == name.lower():
                return key
            if target and target == _canonical_character_key(key):
                return key
        return None

    def get_entity_status(self, name: str) -> Optional[str]:
        """Return the status of a known entity ('active'/'dead'/'missing').

        Returns None for unknown entities so callers can distinguish 'does not
        exist' from 'exists and is active'.
        """
        canonical = self.resolve_entity_name(name)
        if not canonical:
            return None
        entities = self.state.get("entities", {})
        target = _canonical_character_key(canonical)
        record = entities.get(target)
        if isinstance(record, dict) and record.get("status"):
            return record.get("status")
        # Fall back to the character record
        char = self.get_character(canonical)
        if char:
            return str(char.get("status", "active"))
        return None

    def register_entity(self, name: str, entity_type: str = "character",
                        chapter: int = 0, aliases: Optional[list] = None,
                        status: str = "active") -> dict:
        """Register (or update) an entity in the authoritative registry.

        Idempotent: if the entity already exists (exact or fuzzy match), its
        aliases are merged and the record returned. Otherwise a new record is
        created. Returns the resulting registry record.
        """
        name = str(name or "").strip()
        if not name:
            raise ValueError("Entity name cannot be empty")
        entity_id = _canonical_character_key(name)

        def mutator(current: dict) -> dict:
            entities = current.setdefault("entities", {})
            existing = entities.get(entity_id)
            matched_canonical = None
            if existing is None:
                matched_canonical = _fuzzy_match_entity(name, entities)
            if matched_canonical is not None and matched_canonical in entities:
                existing = entities[_canonical_character_key(matched_canonical)]
            if isinstance(existing, dict):
                alias_set = set(existing.get("aliases", []))
                alias_set.update(a for a in (aliases or []) if a and a != existing.get("canonical_name"))
                if status:
                    existing["status"] = status
                if not existing.get("canonical_name"):
                    existing["canonical_name"] = name
                existing["aliases"] = sorted(alias_set)
                if entity_type != "location":
                    existing["type"] = entity_type
                if chapter:
                    existing["first_chapter"] = min(int(existing.get("first_chapter") or 0), int(chapter)) or 1
                return current
            entities[entity_id] = _create_default_entity(
                name, entity_type=entity_type, chapter=chapter,
                aliases=aliases, status=status,
            )
            return current

        self._transition("register_entity", {"name": name, "type": entity_type}, mutator)
        return self.get_entity_status_typed(name)

    def get_entity_status_typed(self, name: str) -> dict:
        """Return the full registry record for ``name`` (resolved via aliases)."""
        canonical = self.resolve_entity_name(name)
        if not canonical:
            return {}
        entities = self.state.get("entities", {})
        record = entities.get(_canonical_character_key(canonical))
        return deepcopy(record) if isinstance(record, dict) else {}

    def update_entity_status(self, name: str, status: str) -> None:
        """Update the status of an entity, keeping the character record in sync."""
        status = str(status or "active").strip().lower()

        def mutator(current: dict) -> dict:
            entities = current.setdefault("entities", {})
            entity_id = _canonical_character_key(name)
            target_name = None
            for character_name in current.get("characters", {}):
                if _canonical_character_key(character_name) == entity_id:
                    target_name = character_name
                    break
            record = entities.get(entity_id)
            if not isinstance(record, dict):
                record = _create_default_entity(
                    target_name or name,
                    entity_type="character",
                    aliases=[],
                    status=status,
                )
                entities[entity_id] = record
            record["status"] = status
            if target_name:
                current["characters"][target_name]["status"] = status
            self._sync_character_entities_in_state(current)
            return current

        self._transition("update_entity_status", {"name": name, "status": status}, mutator)

    def get_current_chapter(self) -> int:
        return self.state.get("metadata", {}).get("current_chapter", 0)

    # ─── State Mutations ─────────────────────────────────────────────

    def initialize(
        self,
        title: str,
        genre: str,
        premise: str,
        characters: dict = None,
        themes: list = None,
        setting: str = "",
    ) -> dict:
        """Initialize a new story project."""
        payload = {
            "title": title,
            "genre": genre,
            "characters": list((characters or {}).keys()),
        }

        def mutator(_: dict) -> dict:
            next_state = _empty_state()
            next_state["metadata"].update({
                "title": title,
                "genre": genre,
                "premise": premise,
                "themes": themes or [],
                "setting": setting,
            })
            if characters:
                for name, info in characters.items():
                    next_state["characters"][name] = _create_default_character(info)
            self._sync_character_entities_in_state(next_state, remove_missing_characters=True)
            return next_state

        self._transition("initialize", payload, mutator)
        logger.info(f"Story initialized: '{title}' ({genre})")
        return deepcopy(self.state)

    def update_character(self, name: str, updates: dict | str | list | None) -> None:
        """Update a character's state, traits, or relationships."""
        def mutator(current: dict) -> dict:
            chars = current["characters"]
            target_key = name if name in chars else None
            if target_key is None:
                canonical = _canonical_character_key(name)
                for existing_name in chars.keys():
                    if _canonical_character_key(existing_name) == canonical:
                        target_key = existing_name
                        break

            if target_key is None:
                target_key = name
                chars[target_key] = _create_default_character({
                    "role": "supporting",
                    "generated": True,
                })

            char = chars[target_key]
            if target_key != name:
                logger.debug(f"Resolved character alias '{name}' -> '{target_key}' for updates")

            normalized_updates = updates
            if normalized_updates is None:
                normalized_updates = {}
            elif isinstance(normalized_updates, str):
                entry = normalized_updates.strip()
                normalized_updates = {"arc_progression": [entry]} if entry else {}
            elif isinstance(normalized_updates, list):
                normalized_updates = {
                    "arc_progression": [str(item).strip() for item in normalized_updates if str(item).strip()]
                }
            elif not isinstance(normalized_updates, dict):
                logger.warning(
                    "Ignoring invalid character update payload for '%s': %s",
                    target_key,
                    type(normalized_updates).__name__,
                )
                normalized_updates = {}

            for key, val in normalized_updates.items():
                if key == "traits" and isinstance(val, list):
                    existing = set(char.get("traits", []))
                    existing.update(val)
                    char["traits"] = _normalize_traits_list(list(existing))
                elif key == "relationships" and isinstance(val, dict):
                    char.setdefault("relationships", {}).update(val)
                elif key == "state" and isinstance(val, dict):
                    char.setdefault("state", {}).update(val)
                elif key == "arc_progression":
                    if isinstance(val, str):
                        entry = val.strip()
                        if entry:
                            char.setdefault("arc_progression", []).append(entry)
                    elif isinstance(val, list):
                        progression = char.setdefault("arc_progression", [])
                        for item in val:
                            entry = str(item).strip()
                            if entry and entry not in progression:
                                progression.append(entry)
                else:
                    char[key] = val
            self._sync_character_entities_in_state(current)
            return current

        self._transition("update_character", {"name": name, "updates": updates}, mutator)

    def add_event(self, event: str, chapter: int = None) -> None:
        """Add a major plot event."""
        entry = {
            "event": event,
            "chapter": chapter or self.state["metadata"]["current_chapter"],
            "timestamp": datetime.now().isoformat(),
        }

        def mutator(current: dict) -> dict:
            current["plot"]["major_events"].append(entry)
            return current

        self._transition("add_event", entry, mutator)

    def add_chapter_summary(self, chapter_num: int, summary: str, title: str = "") -> None:
        """Store a chapter summary for re-anchoring."""
        payload = {"chapter": chapter_num}

        def mutator(current: dict) -> dict:
            current["plot"]["chapter_summaries"].append({
                "chapter": chapter_num,
                "chapter_title": title,
                "summary": summary,
            })
            current["metadata"]["current_chapter"] = chapter_num
            return current

        self._transition("add_chapter_summary", payload, mutator)

    def set_premise_step_completed(self, step_index: int) -> None:
        """Record the 0-based index of the last premise step fully covered.

        This is persisted after each chapter so the next chapter can start
        the premise cursor from exactly where the previous chapter ended,
        regardless of how many steps were actually covered vs the arithmetic
        estimate (chapter_num × PREMISE_STEPS_PER_CHAPTER).
        """
        step_index = int(step_index)

        def mutator(current: dict) -> dict:
            current["metadata"]["premise_step_completed"] = step_index
            return current

        self._transition(
            "set_premise_step_completed",
            {"step_index": step_index},
            mutator,
        )

    def increment_scene_count(self, count: int = 1) -> None:
        """Increment the total scenes written counter."""
        def mutator(current: dict) -> dict:
            current["metadata"]["total_scenes_written"] += count
            return current

        self._transition("increment_scene_count", {"count": count}, mutator)

    def add_unresolved_thread(self, thread: str) -> None:
        """Track an unresolved plot thread."""
        def mutator(current: dict) -> dict:
            current["plot"]["unresolved_threads"].append(thread)
            return current

        self._transition("add_unresolved_thread", {"thread": thread}, mutator)

    def resolve_thread(self, thread: str) -> None:
        """Remove a resolved plot thread."""
        def mutator(current: dict) -> dict:
            threads = current["plot"]["unresolved_threads"]
            current["plot"]["unresolved_threads"] = [t for t in threads if t != thread]
            return current

        self._transition("resolve_thread", {"thread": thread}, mutator)

    def add_location(self, name: str, description: str) -> None:
        """Add or update a world location."""
        def mutator(current: dict) -> dict:
            current["world"]["locations"][name] = description
            return current

        self._transition("add_location", {"name": name}, mutator)

    def add_timeline_event(self, event: str) -> None:
        """Append to the world timeline."""
        def mutator(current: dict) -> dict:
            current["world"]["timeline"].append(event)
            return current

        self._transition("add_timeline_event", {"event": event}, mutator)

    def prune_after_chapter(self, max_chapter: int, total_scenes_written: int) -> dict:
        """
        Rewind generated-state artifacts so only data up to max_chapter remains.
        Keeps user-entered metadata/character definitions/world; trims generated plot
        history and clears generated character runtime fields that cannot be safely
        attributed to remaining chapters.
        """
        max_chapter = max(0, int(max_chapter))
        total_scenes_written = max(0, int(total_scenes_written))
        summary = {
            "character_arcs_cleared": 0,
            "character_states_reset": 0,
            "generated_character_fields_removed": 0,
            "supporting_characters_removed": 0,
        }

        payload = {
            "max_chapter": max_chapter,
            "total_scenes_written": total_scenes_written,
        }

        def mutator(current: dict) -> dict:
            def chapter_num(value, default=0):
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return default

            metadata = current.setdefault("metadata", {})
            metadata["current_chapter"] = max_chapter
            metadata["total_scenes_written"] = total_scenes_written
            # Reset narrative phase and premise cursor when rewinding.
            # On full reset, always reset phase to introduction.
            # On any prune/rollback, reset the premise cursor so the
            # orchestrator re-derives the correct window for the remaining
            # chapters via the arithmetic fallback.
            if max_chapter == 0:
                metadata["narrative_phase"] = "introduction"
            metadata["premise_step_completed"] = -1

            plot = current.setdefault("plot", {})

            # chapter_summaries — keep only entries up to max_chapter
            chapter_summaries = plot.get("chapter_summaries", [])
            if isinstance(chapter_summaries, list):
                plot["chapter_summaries"] = [
                    s for s in chapter_summaries
                    if chapter_num(s.get("chapter", 0)) <= max_chapter
                ]

            # major_events — filter by chapter
            major_events = plot.get("major_events", [])
            if isinstance(major_events, list):
                plot["major_events"] = [
                    e for e in major_events
                    if chapter_num(e.get("chapter", 0)) <= max_chapter
                ]

            # story_events — filter by chapter (evolution engine events)
            story_events = plot.get("story_events", [])
            if isinstance(story_events, list):
                plot["story_events"] = [
                    e for e in story_events
                    if chapter_num(e.get("chapter", 0)) <= max_chapter
                ]
            retained_statuses = {}
            for event in plot.get("story_events", []):
                if not isinstance(event, dict):
                    continue
                event_type = str(event.get("type", "")).strip().lower()
                status = {
                    "death": "dead",
                    "capture": "imprisoned",
                    "escape": "active",
                    "rescue": "active",
                    "arrival": "active",
                }.get(event_type)
                if status:
                    for character_name in event.get("characters", []):
                        retained_statuses[_canonical_character_key(character_name)] = status

            # legend_memory — no chapter provenance, wipe entirely on full reset
            if max_chapter == 0:
                plot["legend_memory"] = []

            # foreshadowing — filter by chapter; wipe entirely on full reset
            foreshadowing = plot.get("foreshadowing", [])
            if isinstance(foreshadowing, list):
                plot["foreshadowing"] = [
                    f for f in foreshadowing
                    if isinstance(f, dict)
                    and chapter_num(f.get("chapter", 0)) <= max_chapter
                ]
            if max_chapter == 0:
                plot["foreshadowing"] = []

            # unresolved_threads — no chapter tag; wipe entirely on full reset
            if max_chapter == 0:
                plot["unresolved_threads"] = []

            # style_exemplars — filter by chapter (style anchors for retrieval)
            style_exemplars = plot.get("style_exemplars", [])
            if isinstance(style_exemplars, list):
                plot["style_exemplars"] = [
                    e for e in style_exemplars
                    if chapter_num(e.get("chapter", 0)) <= max_chapter
                ]

            # transitions — filter to only transitions whose from_chapter <= max_chapter
            transitions = current.get("transitions", [])
            if isinstance(transitions, list):
                current["transitions"] = [
                    t for t in transitions
                    if chapter_num(t.get("from_chapter", 0)) <= max_chapter
                ]

            # Characters — strip all generated runtime fields
            characters = current.setdefault("characters", {})
            if isinstance(characters, dict):
                for name in list(characters.keys()):
                    char = characters.get(name)
                    if not isinstance(char, dict):
                        continue

                    generated_character = bool(char.get("generated")) or (
                        char.get("role") == "supporting"
                        and str(char.get("description", "")).strip()
                        in {"", "Supporting character introduced by the story."}
                    )
                    introduced_chapter = chapter_num(char.get("first_seen", 0))
                    if generated_character and (
                        max_chapter == 0
                        or (introduced_chapter and introduced_chapter > max_chapter)
                    ):
                        characters.pop(name, None)
                        summary["supporting_characters_removed"] += 1
                        continue

                    # arc_progression — always wipe (no chapter provenance)
                    if char.get("arc_progression"):
                        summary["character_arcs_cleared"] += len(char.get("arc_progression", []))
                    char["arc_progression"] = []
                    char["arc_progression_data"] = {}

                    # emotional_history — filter by chapter
                    emotional_history = char.get("emotional_history", [])
                    if isinstance(emotional_history, list):
                        char["emotional_history"] = [
                            e for e in emotional_history
                            if chapter_num(e.get("chapter", 0)) <= max_chapter
                        ]

                    # Reset runtime metrics so they are recalculated fresh
                    char["mention_count"] = 0
                    char["dialogue_density"] = 0.0
                    char["story_events_involved"] = 0
                    char["first_seen"] = 0
                    char["last_seen"] = 0
                    char["importance_score"] = 0.7 if char.get("role") == "main" else 0.3
                    char["status"] = retained_statuses.get(
                        _canonical_character_key(name), "active"
                    )

                    if char.get("state") != {"emotion": "neutral", "goal": "", "location": ""}:
                        summary["character_states_reset"] += 1
                    char["state"] = {"emotion": "neutral", "goal": "", "location": ""}

                    # Remove stale loose top-level keys written by older pipeline code
                    for stale_key in ("emotion", "location", "goal"):
                        if stale_key in char:
                            char.pop(stale_key, None)
                            summary["generated_character_fields_removed"] += 1

            self._sync_character_entities_in_state(
                current, remove_missing_characters=True,
            )
            return current

        self._transition("prune_after_chapter", payload, mutator)
        return summary

    def apply_state_update(self, updates: dict, *, replace_characters: bool = False) -> None:
        """
        Apply a bulk state update from the Consistency Engine or Architect.
        Expects a dict with optional keys: characters, world, plot, metadata.
        ``replace_characters`` is for an author explicitly saving the complete
        character editor; normal model updates remain additive.
        """
        def merge_character(existing_char: dict, char_updates: dict) -> dict:
            for key, val in char_updates.items():
                if key == "traits" and isinstance(val, list):
                    if replace_characters:
                        existing_char["traits"] = _normalize_traits_list(val)
                    else:
                        trait_set = set(existing_char.get("traits", []))
                        trait_set.update(val)
                        existing_char["traits"] = _normalize_traits_list(list(trait_set))
                elif key == "relationships" and isinstance(val, dict):
                    existing_char.setdefault("relationships", {}).update(val)
                elif key == "state" and isinstance(val, dict):
                    existing_char.setdefault("state", {}).update(val)
                elif key == "arc_progression":
                    if isinstance(val, str):
                        entry = val.strip()
                        if entry:
                            existing_char.setdefault("arc_progression", []).append(entry)
                    elif isinstance(val, list):
                        progression = existing_char.setdefault("arc_progression", [])
                        for item in val:
                            entry = str(item).strip()
                            if entry and entry not in progression:
                                progression.append(entry)
                else:
                    existing_char[key] = val
            return existing_char

        def mutator(current: dict) -> dict:
            if "metadata" in updates:
                current["metadata"].update(updates["metadata"])
            if "world" in updates:
                if "locations" in updates["world"]:
                    current["world"]["locations"].update(updates["world"]["locations"])
                if "timeline" in updates["world"]:
                    current["world"]["timeline"].extend(updates["world"]["timeline"])
            if "plot" in updates:
                if "major_events" in updates["plot"]:
                    current["plot"]["major_events"].extend(updates["plot"]["major_events"])
                if "unresolved_threads" in updates["plot"]:
                    current["plot"]["unresolved_threads"].extend(updates["plot"]["unresolved_threads"])
            if "characters" in updates:
                incoming = updates["characters"] if isinstance(updates["characters"], dict) else {}
                if replace_characters:
                    incoming_ids = {_canonical_character_key(name) for name in incoming}
                    for existing_name in list(current.get("characters", {})):
                        if _canonical_character_key(existing_name) not in incoming_ids:
                            current["characters"].pop(existing_name, None)
                existing = {k.lower(): k for k in current.get("characters", {}).keys()}
                canonical_existing = {
                    _canonical_character_key(k): k
                    for k in current.get("characters", {}).keys()
                }
                for name, char_updates in incoming.items():
                    matched = existing.get(name.lower())
                    if not matched:
                        matched = canonical_existing.get(_canonical_character_key(name))
                    if matched:
                        current["characters"][matched] = merge_character(
                            current["characters"][matched],
                            char_updates,
                        )
                    else:
                        current["characters"][name] = merge_character(
                            _create_default_character({
                                "role": "supporting",
                                "generated": True,
                            }),
                            char_updates,
                        )
                        logger.info("Added new supporting character from state update: '%s'", name)
                self._sync_character_entities_in_state(
                    current, remove_missing_characters=replace_characters,
                )
            return current

        self._transition("apply_state_update", {"keys": list(updates.keys())}, mutator)

    def record_style_exemplar(
        self, chapter: int, score: float, text: str, max_entries: int = 2
    ) -> None:
        """Store a chapter's best-scored passage as a style anchor.

        Keeps a small ring buffer (most recent ``max_entries``) under
        ``plot.style_exemplars``. The retriever surfaces the latest entry as a
        STYLE ANCHOR block so the writer imitates the story's own proven
        rhythm and diction instead of drifting.
        """
        text = " ".join(str(text or "").split())
        if not text:
            return
        # Keep it a style sample, not a content dump (~300 words).
        words = text.split()
        if len(words) > 320:
            text = " ".join(words[:320])

        def mutator(current: dict) -> dict:
            plot = current.setdefault("plot", {})
            exemplars = plot.get("style_exemplars")
            if not isinstance(exemplars, list):
                exemplars = []
            exemplars.append({
                "chapter": int(chapter or 0),
                "score": round(float(score or 0.0), 3),
                "text": text,
            })
            plot["style_exemplars"] = exemplars[-max_entries:]
            return current

        self._transition("record_style_exemplar", {"chapter": chapter}, mutator)

    def add_foreshadowing(self, items: list, chapter: int, max_entries: int = 12) -> None:
        """Record seeds planted by a chapter under plot.foreshadowing.

        Each entry is ``{"chapter", "text", "status": "planted"}``. The
        retriever surfaces recent seeds so later chapters can pay them off.
        Keeps a bounded list of the most recent entries.
        """
        clean = []
        for item in items or []:
            text = str(item).strip()
            if text:
                clean.append(text)
        if not clean:
            return

        def mutator(current: dict) -> dict:
            plot = current.setdefault("plot", {})
            seeds = plot.get("foreshadowing")
            if not isinstance(seeds, list):
                seeds = []
            existing = {str(s.get("text", "")).strip().lower() for s in seeds
                        if isinstance(s, dict)}
            for text in clean:
                if text.lower() in existing:
                    continue
                seeds.append({
                    "chapter": int(chapter or 0),
                    "text": text,
                    "status": "planted",
                })
            plot["foreshadowing"] = seeds[-max_entries:]
            return current

        self._transition("add_foreshadowing", {"chapter": chapter, "count": len(clean)}, mutator)

    def normalize_character_traits(self) -> dict:
        """
        Normalize stored traits across all characters and persist if changes occur.
        Returns a summary of how much stale/contradictory trait noise was removed.
        """
        summary = {"characters_touched": 0, "traits_removed": 0}
        snapshot = self.load().get("characters", {})
        has_changes = False
        if isinstance(snapshot, dict):
            for char in snapshot.values():
                if not isinstance(char, dict):
                    continue
                before = char.get("traits", [])
                after = _normalize_traits_list(before)
                if before != after:
                    has_changes = True
                    break
        if not has_changes:
            return summary

        def mutator(current: dict) -> dict:
            characters = current.get("characters", {})
            if not isinstance(characters, dict):
                return current
            for char in characters.values():
                if not isinstance(char, dict):
                    continue
                before = char.get("traits", [])
                after = _normalize_traits_list(before)
                if before != after:
                    summary["characters_touched"] += 1
                    summary["traits_removed"] += max(0, len(before) - len(after))
                    char["traits"] = after
            return current

        self._transition("normalize_character_traits", summary, mutator)
        return summary

    # ─── Context Helpers ──────────────────────────────────────────────

    def get_context_window(self, characters: list = None, include_premise: bool = True) -> str:
        """
        Build a compact text summary of current state for prompt injection.
        Optionally filtered to specific characters.
        """
        parts = []
        meta = self.get_metadata()
        parts.append(f"Story: {meta['title']} ({meta['genre']})")
        parts.append(f"Current Chapter: {meta['current_chapter']}")

        if include_premise and meta.get("premise"):
            parts.append(f"Premise: {meta['premise']}")

        # Characters
        chars = self.get_characters()
        if characters:
            wanted = {_canonical_character_key(c) for c in characters}
            chars = {
                k: v for k, v in chars.items()
                if (k in characters) or (_canonical_character_key(k) in wanted)
            }

        for name, info in chars.items():
            char_str = f"\nCharacter '{name}':"
            if info.get("description"):
                char_str += f" Desc: {info['description']}."
            if info.get("personality"):
                char_str += f" Personality: {', '.join(info['personality'])}."
            if info.get("speech_patterns"):
                char_str += f" Speech: {', '.join(info['speech_patterns'])}."
            if info.get("traits"):
                char_str += f" Traits: {', '.join(info['traits'])}."
            if info.get("goals"):
                char_str += f" Goals: {', '.join(info['goals'])}."
            if info.get("fears"):
                char_str += f" Fears: {', '.join(info['fears'])}."
            if info.get("knowledge"):
                char_str += f" Knowledge: {', '.join(info['knowledge'])}."
            if info.get("state"):
                state_parts = [f"{k}={v}" for k, v in info["state"].items() if v]
                if state_parts:
                    char_str += f" State: {', '.join(state_parts)}."
            if info.get("relationships"):
                rel_parts = [f"{k}: {v}" for k, v in info["relationships"].items()]
                char_str += f" Relationships: {', '.join(rel_parts)}."
            parts.append(char_str)

        # Unresolved threads
        plot = self.get_plot()
        if plot.get("unresolved_threads"):
            parts.append(f"\nOpen threads: {'; '.join(plot['unresolved_threads'][:5])}")

        # Recent events
        if plot.get("major_events"):
            recent = plot["major_events"][-5:]
            events_str = "; ".join(e["event"] for e in recent)
            parts.append(f"\nRecent events: {events_str}")

        return "\n".join(parts)

    def to_json(self) -> str:
        """Return the full state as formatted JSON string."""
        return json.dumps(self.state, indent=2, ensure_ascii=False)

    # ─── Evolution Engine Mutations ───────────────────────────────────

    def update_emotional_history(self, name: str, entry: dict) -> None:
        """Append an emotional history entry for a character.

        Entry format: {"chapter": int, "emotion": str, "cause": str, "intensity": float}
        """
        def mutator(current: dict) -> dict:
            chars = current.get("characters", {})
            # Find character by canonical key
            target_key = None
            canonical = _canonical_character_key(name)
            for existing_name in chars.keys():
                if existing_name == name or _canonical_character_key(existing_name) == canonical:
                    target_key = existing_name
                    break
            if target_key is None:
                return current
            char = chars[target_key]
            history = char.setdefault("emotional_history", [])
            history.append(entry)
            # Keep last 30 entries
            if len(history) > 30:
                char["emotional_history"] = history[-30:]
            return current

        self._transition("update_emotional_history", {"name": name}, mutator)

    def update_character_status(self, name: str, status: str) -> None:
        """Update a character's lifecycle status.

        Valid statuses: active, missing, dead, retired, imprisoned, corrupted
        """
        valid = {"active", "missing", "dead", "retired", "imprisoned", "corrupted"}
        status = str(status).strip().lower()
        if status not in valid:
            logger.warning("Invalid character status '%s' for '%s'", status, name)
            return
        self.update_character(name, {"status": status})

    def add_transition_state(self, transition: dict) -> None:
        """Store a scene transition state object."""
        def mutator(current: dict) -> dict:
            transitions = current.setdefault("transitions", [])
            transitions.append(transition)
            # Keep last 10 transitions
            if len(transitions) > 10:
                current["transitions"] = transitions[-10:]
            return current

        self._transition("add_transition_state", {}, mutator)

    def get_latest_transition(self) -> Optional[dict]:
        """Get the most recent transition state."""
        transitions = self.state.get("transitions", [])
        if transitions:
            return deepcopy(transitions[-1])
        return None

    def set_narrative_phase(self, phase: str) -> None:
        """Update the current narrative phase.

        Valid phases: introduction, escalation, midpoint, collapse, climax, aftermath
        """
        valid = {"introduction", "escalation", "midpoint", "collapse", "climax", "aftermath"}
        phase = str(phase).strip().lower()
        if phase not in valid:
            logger.debug("Non-standard narrative phase '%s' — accepting anyway", phase)

        def mutator(current: dict) -> dict:
            current.setdefault("metadata", {})["narrative_phase"] = phase
            return current

        self._transition("set_narrative_phase", {"phase": phase}, mutator)

    def get_narrative_phase(self) -> str:
        """Get the current narrative phase."""
        return self.state.get("metadata", {}).get("narrative_phase", "introduction")

    def add_legend_event(self, event: dict) -> None:
        """Add a permanent truth to legend memory."""
        def mutator(current: dict) -> dict:
            legend = current.setdefault("plot", {}).setdefault("legend_memory", [])
            legend.append(event)
            return current

        self._transition("add_legend_event", {}, mutator)

    def add_story_event(self, event: dict) -> None:
        """Add a structured story event to the event log."""
        def mutator(current: dict) -> dict:
            events = current.setdefault("plot", {}).setdefault("story_events", [])
            events.append(event)
            # Keep last 100 events
            if len(events) > 100:
                current["plot"]["story_events"] = events[-100:]
            return current

        self._transition("add_story_event", {}, mutator)

    def get_story_events(self) -> list:
        """Get all structured story events."""
        return deepcopy(self.state.get("plot", {}).get("story_events", []))

    def get_emotional_history(self, name: str, last_n: int = 5) -> list:
        """Get recent emotional history for a character."""
        char = self.get_character(name)
        if not char:
            return []
        history = char.get("emotional_history", [])
        return deepcopy(history[-last_n:])
