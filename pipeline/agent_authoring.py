"""Model-free authoring operations shared by the HTTP API and MCP clients.

The web layer holds the application's project maintenance lock for mutations.
Plans and prose come from the caller; this module never invokes an LLM.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

from memory.state_manager import StateManager, _create_default_character


class AuthoringConflict(ValueError):
    """The author worked against a stale state, draft, or chapter boundary."""


_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}\Z")
_CHAPTER = re.compile(r"chapter_(\d{3,})\.md\Z")
_SEPARATOR = "\n\n* * *\n\n"


def _prose_words(text):
    text = re.sub(r"\A# [^\n]+\n+", "", text)
    text = re.sub(r"(?m)^\s*\* \* \*\s*$", "", text)
    return len(text.split())


def _text(value, field, *, empty=False, limit=250000):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"{field} must be a {'possibly empty ' if empty else 'nonempty '}string")
    value = value.strip()
    if len(value) > limit:
        raise ValueError(f"{field} is too long (maximum {limit} characters)")
    return value


def _strings(value, field):
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise ValueError(f"{field} must be a list of strings")
    return list(dict.fromkeys(v.strip() for v in value if v.strip()))


def _integer(value, field, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def project_slug(title):
    """The canonical directory name used by project creation and its file lock."""
    title = _text(title, "title", limit=120)
    slug = title.lower().replace(" ", "_").replace("'", "")
    slug = re.sub(r"[^a-z0-9_-]", "_", slug)
    return re.sub(r"_+", "_", slug).strip("._-")[:80] or "untitled"


class AuthoringService:
    def __init__(self, projects_dir):
        self.root = Path(projects_dir).absolute()
        self._check_path(self.root)

    def _check_path(self, path):
        path = Path(path).absolute()
        if path != self.root and self.root not in path.parents:
            raise ValueError("Path is outside the projects directory")
        # Checking ancestors also rejects a configured root reached through a symlink.
        for part in (path, *path.parents):
            if part.is_symlink():
                raise ValueError("Symlinks are not supported in authoring storage")
        return path

    def _project(self, project, *, exists=True):
        if not isinstance(project, str) or not _SLUG.fullmatch(project):
            raise ValueError("project must be a canonical project slug")
        path = self._check_path(self.root / project)
        if exists and not self._file(path, "state.json").is_file():
            raise FileNotFoundError(f"Project '{project}' does not exist")
        return path

    def _file(self, directory, relative):
        return self._check_path(Path(directory) / relative)

    def _manager(self, directory):
        # StateManager writes both of these paths during a transition.
        self._file(directory, "state.json")
        self._file(directory, "state_history.jsonl")
        return StateManager(str(directory))

    def _atomic_bytes(self, path, data):
        path = self._check_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._check_path(path)
        fd, temporary = tempfile.mkstemp(prefix=".authoring-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _atomic_json(self, path, value):
        self._atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())

    @staticmethod
    def _version(state, expected):
        _integer(expected, "expected_version")
        actual = int(state.get("metadata", {}).get("state_version", 0))
        if expected != actual:
            raise AuthoringConflict(f"State changed: expected version {expected}, current version is {actual}. Fetch context again.")

    @staticmethod
    def _envelope(project, state):
        return {"project": project, "state": state, "state_version": state["metadata"]["state_version"]}

    def list_projects(self):
        projects = []
        if self.root.exists():
            for directory in sorted(self.root.iterdir()):
                if not _SLUG.fullmatch(directory.name) or directory.is_symlink() or not directory.is_dir():
                    continue
                try:
                    # Inventory is a read-only snapshot. Opening every project
                    # through StateManager would run migrations during listing.
                    state = json.loads(self._file(self._project(directory.name), "state.json").read_text(encoding="utf-8"))
                except (FileNotFoundError, ValueError, OSError):
                    continue
                meta = state["metadata"]
                projects.append({"project": directory.name, "title": meta.get("title", directory.name),
                                 "genre": meta.get("genre", ""), "current_chapter": meta.get("current_chapter", 0),
                                 "state_version": meta.get("state_version", 0)})
        return {"projects": projects}

    def create_project(self, title, genre, premise, characters=None, themes=None, setting=""):
        title = _text(title, "title", limit=120)
        genre = _text(genre, "genre", limit=500)
        premise = _text(premise, "premise", empty=True)
        setting = _text(setting, "setting", empty=True, limit=10000)
        characters = self._validate_characters({} if characters is None else characters)
        themes = _strings([] if themes is None else themes, "themes")
        slug = project_slug(title)
        directory = self._project(slug, exists=False)
        self.root.mkdir(parents=True, exist_ok=True)
        directory.mkdir()  # Exclusive creation: never reset an existing project.
        try:
            (directory / "chapters").mkdir()
            (directory / "logs").mkdir()
            state = self._manager(directory).initialize(title, genre, premise, characters, themes, setting)
        except Exception:
            # Keep unexpected artifacts recoverable; remove only our known empty scaffold.
            for relative in ("state.json", "state_history.jsonl"):
                self._file(directory, relative).unlink(missing_ok=True)
            for relative in ("chapters", "logs"):
                self._file(directory, relative).rmdir()
            directory.rmdir()
            raise
        return self._envelope(slug, state)

    def get_project(self, project):
        directory = self._project(project)
        return self._envelope(project, self._manager(directory).load())

    def _chapters(self, directory, state):
        chapters_dir = self._file(directory, "chapters")
        if not chapters_dir.exists():
            return []
        committed = int(state["metadata"].get("current_chapter", 0))
        found = []
        for path in sorted(chapters_dir.iterdir()):
            match = _CHAPTER.fullmatch(path.name)
            if match and int(match.group(1)) <= committed:
                self._check_path(path)
                found.append((int(match.group(1)), path))
        return sorted(found, key=lambda item: item[0])

    def list_chapters(self, project):
        directory = self._project(project)
        state = self._manager(directory).load()
        summaries = {s["chapter"]: s for s in state.get("plot", {}).get("chapter_summaries", [])}
        chapters = []
        for number, path in self._chapters(directory, state):
            text = path.read_text(encoding="utf-8")
            chapters.append({"chapter": number, "title": summaries.get(number, {}).get("chapter_title", ""),
                             "words": _prose_words(text)})
        return {"project": project, "chapters": chapters}

    def read_chapter(self, project, chapter):
        chapter = _integer(chapter, "chapter", 1)
        directory = self._project(project)
        state = self._manager(directory).load()
        path = self._file(directory, f"chapters/chapter_{chapter:03d}.md")
        if chapter > int(state["metadata"].get("current_chapter", 0)) or not path.is_file():
            raise FileNotFoundError(f"Committed chapter {chapter} does not exist")
        return {"project": project, "chapter": chapter, "text": path.read_text(encoding="utf-8")}

    def get_context(self, project, query="", recent_chapters=2, max_chars=24000):
        query = _text(query, "query", empty=True, limit=2000)
        _integer(recent_chapters, "recent_chapters")
        _integer(max_chars, "max_chars", 1000)
        if recent_chapters > 10 or max_chars > 200000:
            raise ValueError("recent_chapters must be <= 10 and max_chars <= 200000")
        directory = self._project(project)
        manager = self._manager(directory)
        state = manager.load()
        chapters = self._chapters(directory, state)
        recent = [{"chapter": number, "text": path.read_text(encoding="utf-8")}
                  for number, path in (chapters[-recent_chapters:] if recent_chapters else [])]
        tokens = set(re.findall(r"[\w']+", query.lower()))
        matches = []
        if tokens:
            for number, path in chapters:
                for paragraph in path.read_text(encoding="utf-8").split("\n\n"):
                    score = len(tokens & set(re.findall(r"[\w']+", paragraph.lower())))
                    if score:
                        matches.append({"chapter": number, "text": paragraph[:2000], "score": score})
            matches.sort(key=lambda item: (item["score"], item["chapter"]), reverse=True)
            matches = matches[:8]
        # Only `context` contains prose. Returning the full state and chapters again
        # would defeat the caller's context budget. Full records have dedicated tools.
        result = {"project": project, "state_version": state["metadata"]["state_version"],
                  "next_chapter": int(state["metadata"].get("current_chapter", 0)) + 1,
                  "context": "", "truncated": False,
                  "recent_chapters": [{"chapter": item["chapter"]} for item in recent],
                  "matches": [{"chapter": item["chapter"], "score": item["score"]} for item in matches]}
        budget = max(100, max_chars - len(json.dumps(result, ensure_ascii=False)) - 200)
        recent_budget = int(budget * 0.35) if recent else 0
        match_budget = int(budget * 0.2) if matches else 0
        state_budget = budget - recent_budget - match_budget
        summaries = state.get("plot", {}).get("chapter_summaries", [])[-10:]
        # Identity and lifecycle constraints must precede potentially long prose.
        # The older prompt helper intentionally omits these fields, so relying on
        # it alone can revive dead characters or lose explicitly supplied pronouns.
        identity_fields = ("gender", "pronouns", "status", "aliases", "role")
        entity_fields = ("canonical_name", "type", "status", "aliases")
        continuity = {
            "current_chapter": state["metadata"].get("current_chapter", 0),
            "narrative_phase": state["metadata"].get("narrative_phase", "introduction"),
            "premise_step_completed": state["metadata"].get("premise_step_completed", -1),
            "characters": {name: {key: record[key] for key in identity_fields if key in record}
                           for name, record in state.get("characters", {}).items()},
            "entities": {name: {key: record[key] for key in entity_fields if key in record}
                         for name, record in state.get("entities", {}).items()},
            "transitions": state.get("transitions", [])[-3:],
            "legend_memory": state.get("plot", {}).get("legend_memory", []),
        }
        structured = ("=== CANONICAL IDENTITY AND CONTINUITY ===\n"
                      + json.dumps(continuity, ensure_ascii=False, separators=(",", ":"))
                      + "\n=== STORY STATE ===\n" + manager.get_context_window()
                      + "\n=== WORLD ===\n" + json.dumps(state.get("world", {}), ensure_ascii=False)
                      + "\n=== RECENT CHAPTER SUMMARIES ===\n" + json.dumps(summaries, ensure_ascii=False))
        blocks = [structured[:state_budget]]
        truncated = len(structured) > state_budget
        for item in recent:
            allowance = max(1, recent_budget // len(recent))
            header = f"\n=== CHAPTER {item['chapter']} ENDING ===\n"
            tail = item["text"][-max(1, allowance - len(header)):]
            blocks.append(header + tail)
            truncated = truncated or len(tail) < len(item["text"])
        for item in matches:
            allowance = max(1, match_budget // len(matches))
            header = f"\n=== SEARCH MATCH CHAPTER {item['chapter']} ===\n"
            excerpt = item["text"][:max(1, allowance - len(header))]
            blocks.append(header + excerpt)
            truncated = truncated or len(excerpt) < len(item["text"])
        result["context"] = "\n".join(blocks)
        result["truncated"] = truncated
        # Account for JSON quoting/newlines as well as text itself. Keep the complete
        # serialized envelope within max_chars, even with many chapter references.
        while len(json.dumps(result, ensure_ascii=False)) > max_chars:
            overflow = len(json.dumps(result, ensure_ascii=False)) - max_chars
            result["truncated"] = True
            if result["context"]:
                result["context"] = result["context"][:-max(1, overflow)]
            elif result["matches"]:
                result["matches"].pop()
            elif result["recent_chapters"]:
                result["recent_chapters"].pop(0)
            else:
                break
        return result

    def get_draft(self, project):
        directory = self._project(project)
        path = self._file(directory, "mcp/draft.json")
        draft = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return {"project": project, "draft": draft}

    def _free_chapter(self, directory, chapter):
        for relative in (f"chapters/chapter_{chapter:03d}.md", f"chapters/chapter_{chapter:03d}.txt",
                         f"chapters/.wip_chapter_{chapter:03d}.json"):
            if self._file(directory, relative).exists():
                raise AuthoringConflict(f"Chapter {chapter} already has a chapter or WIP file; finish or move it before committing an MCP draft")

    def save_draft(self, project, title, scenes, summary, expected_version, draft_revision=None):
        directory = self._project(project)
        state = self._manager(directory).load()
        self._version(state, expected_version)
        title = _text(title, "title", limit=200)
        summary = _text(summary, "summary", limit=10000)
        if not isinstance(scenes, list) or not 1 <= len(scenes) <= 100:
            raise ValueError("scenes must contain between 1 and 100 scene records")
        cleaned = []
        for scene in scenes:
            if not isinstance(scene, dict) or set(scene) - {"text", "summary", "location", "characters"}:
                raise ValueError("Each scene may contain only text, summary, location, and characters")
            cleaned.append({"text": _text(scene.get("text"), "scene.text"),
                            "summary": _text(scene.get("summary", ""), "scene.summary", empty=True, limit=10000),
                            "location": _text(scene.get("location", ""), "scene.location", empty=True, limit=1000),
                            "characters": _strings(scene.get("characters", []), "scene.characters")})
        existing = self.get_draft(project)["draft"]
        if existing is not None and draft_revision != existing.get("revision"):
            raise AuthoringConflict("Draft changed: fetch the current draft and pass its revision")
        if existing is None and draft_revision is not None:
            raise AuthoringConflict("The draft no longer exists")
        chapter = int(state["metadata"].get("current_chapter", 0)) + 1
        self._free_chapter(directory, chapter)
        draft = {"revision": uuid.uuid4().hex, "base_state_version": expected_version, "chapter": chapter,
                 "title": title, "summary": summary, "scenes": cleaned, "updated_at": datetime.now().isoformat()}
        self._atomic_json(self._file(directory, "mcp/draft.json"), draft)
        return {"project": project, "draft": draft}

    def commit_draft(self, project, expected_version, draft_revision, request_id):
        directory = self._project(project)
        manager = self._manager(directory)
        state = manager.load()
        draft_revision = _text(draft_revision, "draft_revision", limit=100)
        request_id = _text(request_id, "request_id", limit=200)
        _integer(expected_version, "expected_version")
        receipt_key = hashlib.sha256(request_id.encode()).hexdigest()
        receipt = state.get("agent_authoring", {}).get("receipts", {}).get(receipt_key)
        if receipt:
            if receipt["draft_revision"] != draft_revision or receipt["expected_version"] != expected_version:
                raise AuthoringConflict("request_id was already used for a different commit")
            # A receipt records a historical commit, not proof that its chapter
            # survived a reset, rewind, or edit performed through the regular UI.
            chapter = receipt.get("chapter")
            if (isinstance(chapter, bool) or not isinstance(chapter, int) or chapter < 1
                    or chapter > int(state["metadata"].get("current_chapter", 0))):
                raise AuthoringConflict("The previously committed chapter is no longer in the current story timeline")
            chapter_path = self._file(directory, f"chapters/chapter_{chapter:03d}.md")
            if (not chapter_path.is_file() or not receipt.get("source_hash")
                    or hashlib.sha256(chapter_path.read_bytes()).hexdigest() != receipt["source_hash"]):
                raise AuthoringConflict("The previously committed chapter was removed or edited; fetch the current story before continuing")
            result = deepcopy(receipt)
            result["file"] = str(chapter_path)
            return result
        self._version(state, expected_version)
        draft = self.get_draft(project)["draft"]
        if draft is None or draft.get("revision") != draft_revision:
            raise AuthoringConflict("Draft changed or does not exist; fetch the draft again")
        if draft.get("base_state_version") != expected_version:
            raise AuthoringConflict("Draft is based on an older story state; review context and save it again")
        chapter = int(state["metadata"].get("current_chapter", 0)) + 1
        if draft.get("chapter") != chapter:
            raise AuthoringConflict("Draft chapter is no longer the next chapter")
        self._free_chapter(directory, chapter)
        text = f"# Chapter {chapter}: {draft['title']}\n\n" + _SEPARATOR.join(s["text"] for s in draft["scenes"])
        chapter_path = self._file(directory, f"chapters/chapter_{chapter:03d}.md")
        outline_path = self._file(directory, f"logs/chapter_{chapter:03d}_scenes.json")
        if outline_path.exists():
            raise AuthoringConflict("An outline already exists for the next chapter")
        draft_path = self._file(directory, "mcp/draft.json")
        state_path = self._file(directory, "state.json")
        history_path = self._file(directory, "state_history.jsonl")
        paths = (chapter_path, outline_path, draft_path, state_path, history_path)
        before = {path: path.read_bytes() if path.exists() else None for path in paths}
        words = sum(len(scene["text"].split()) for scene in draft["scenes"])
        receipt = {"project": project, "chapter": chapter, "state_version": expected_version + 1,
                   "file": str(chapter_path), "words": words, "scenes": len(draft["scenes"]),
                   "source_hash": hashlib.sha256(text.encode()).hexdigest(),
                   "request_id": request_id, "draft_revision": draft_revision, "expected_version": expected_version}

        def commit(current):
            self._version(current, expected_version)
            meta = current["metadata"]
            meta["current_chapter"] = chapter
            meta["total_scenes_written"] = int(meta.get("total_scenes_written", 0)) + len(draft["scenes"])
            # Older projects may not persist a word counter. Recompute from committed files.
            meta["word_count"] = sum(_prose_words(path.read_text(encoding="utf-8")) for _, path in self._chapters(directory, state)) + words
            current["plot"]["chapter_summaries"].append({"chapter": chapter, "chapter_title": draft["title"], "summary": draft["summary"]})
            current.setdefault("agent_authoring", {}).setdefault("receipts", {})[receipt_key] = deepcopy(receipt)

        try:
            self._atomic_bytes(chapter_path, text.encode())
            self._atomic_json(outline_path, {"source_hash": hashlib.sha256(text.encode()).hexdigest(),
                                           "scenes": [{"summary": s["summary"], "location": s["location"],
                                                       "characters": s["characters"]} for s in draft["scenes"]]})
            manager.mutate_state("agent_commit_chapter", {"chapter": chapter, "request_id": request_id}, commit)
            draft_path.unlink()
        except Exception:
            for path, content in before.items():
                if content is None:
                    path.unlink(missing_ok=True)
                else:
                    self._atomic_bytes(path, content)
            raise
        return receipt

    @staticmethod
    def _validate_characters(characters):
        if not isinstance(characters, dict):
            raise ValueError("characters must be an object keyed by character name")
        allowed = {"description", "gender", "pronouns", "personality", "speech_patterns", "traits", "relationships",
                   "goals", "fears", "knowledge", "state", "arc_progression", "role", "status", "aliases"}
        lists = {"personality", "speech_patterns", "traits", "goals", "fears", "knowledge", "arc_progression", "aliases"}
        cleaned = {}
        for name, record in characters.items():
            name = _text(name, "character name", limit=200)
            if not isinstance(record, dict) or set(record) - allowed:
                raise ValueError(f"Unsupported character fields for {name}")
            result = {}
            for key, value in record.items():
                if key in lists:
                    result[key] = _strings(value, f"{name}.{key}")
                elif key in {"relationships", "state"}:
                    if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                        raise ValueError(f"{name}.{key} must be an object of string values")
                    result[key] = deepcopy(value)
                else:
                    result[key] = _text(value, f"{name}.{key}", empty=True, limit=10000)
            cleaned[name] = result
        return cleaned

    def update_memory(self, project, updates, expected_version):
        directory = self._project(project)
        manager = self._manager(directory)
        state = manager.load()
        self._version(state, expected_version)
        if not isinstance(updates, dict) or not updates or set(updates) - {"metadata", "characters", "world", "plot"}:
            raise ValueError("updates may contain only metadata, characters, world, and plot")
        updates = deepcopy(updates)
        if "characters" in updates:
            updates["characters"] = self._validate_characters(updates["characters"])
        metadata = updates.get("metadata", {})
        allowed_meta = {"title", "genre", "premise", "setting", "themes", "premise_step_completed"}
        if not isinstance(metadata, dict) or set(metadata) - allowed_meta:
            raise ValueError("Unsupported metadata field; chapter counters and state versions are managed by the service")
        for key, value in metadata.items():
            if key == "themes":
                metadata[key] = _strings(value, "themes")
            elif key == "premise_step_completed":
                _integer(value, key, -1)
            else:
                metadata[key] = _text(value, key, empty=key in {"premise", "setting"})
        world = updates.get("world", {})
        if not isinstance(world, dict) or set(world) - {"locations", "rules", "timeline"}:
            raise ValueError("world may contain only locations, rules, and timeline")
        if "locations" in world and (not isinstance(world["locations"], dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in world["locations"].items())):
            raise ValueError("world.locations must map location names to descriptions")
        for key in {"rules", "timeline"} & world.keys():
            world[key] = _strings(world[key], f"world.{key}")
        plot = updates.get("plot", {})
        if not isinstance(plot, dict) or set(plot) - {"major_events", "unresolved_threads", "resolved_threads"}:
            raise ValueError("plot may contain only major_events, unresolved_threads, and resolved_threads")
        for key in plot:
            plot[key] = _strings(plot[key], f"plot.{key}")

        def merge(current):
            self._version(current, expected_version)
            current["metadata"].update(metadata)
            for name, values in updates.get("characters", {}).items():
                existing_name = next((n for n in current["characters"] if n.casefold() == name.casefold()), name)
                character = current["characters"].setdefault(existing_name, _create_default_character())
                for key, value in values.items():
                    if key in {"state", "relationships"}:
                        character.setdefault(key, {}).update(value)
                    else:
                        character[key] = value
            current["world"].setdefault("locations", {}).update(world.get("locations", {}))
            for key in ("rules", "timeline"):
                target = current["world"].setdefault(key, [])
                target.extend(item for item in world.get(key, []) if item not in target)
            target = current["plot"].setdefault("unresolved_threads", [])
            target.extend(item for item in plot.get("unresolved_threads", []) if item not in target)
            current["plot"]["unresolved_threads"] = [item for item in target if item not in plot.get("resolved_threads", [])]
            for event in plot.get("major_events", []):
                current["plot"].setdefault("major_events", []).append({"event": event, "chapter": current["metadata"].get("current_chapter", 0), "timestamp": datetime.now().isoformat()})
            StateManager._sync_character_entities_in_state(current)

        state = manager.mutate_state("agent_update_memory", {"keys": list(updates)}, merge)
        return self._envelope(project, state)

    def export_story(self, project):
        directory = self._project(project)
        state = self._manager(directory).load()
        meta = state["metadata"]
        parts = [f"# {meta.get('title', project)}", f"*{meta.get('genre', '')}*", meta.get("premise", "")]
        parts.extend(path.read_text(encoding="utf-8") for _, path in self._chapters(directory, state))
        return {"project": project, "markdown": "\n\n---\n\n".join(part for part in parts if part)}
