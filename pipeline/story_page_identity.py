"""Source-scoped render identities; never edits canon or substitutes prose names."""
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re

from pipeline import manga

_PRONOUNS = frozenset(("i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
                      "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
                      "she", "her", "hers", "herself", "they", "them", "their", "theirs", "themselves",
                      "it", "its", "itself", "someone", "somebody", "anyone", "everyone"))
_GENERIC_FILES = frozenset(("image", "photo", "portrait", "reference", "character", "assistant", "distributor",
                            "priest", "surgeon", "manager", "salesman", "baby", "child", "parents"))
_IMAGES = frozenset((".png", ".jpg", ".jpeg", ".webp"))
_JSON_CACHE = {}
_CHAPTER_CACHE = {}
_BODY = re.compile(r"^\s*['’]s\s+(?:face|hands?|body|eyes?|lips?|mouth|hair|head|shoulders?|arms?|legs?|torso|"
                   r"silhouette|profile|expression|smile|gaze)\b", re.I)
_ACTION = re.compile(r"^\s*(?:(?:is|was|are|were)\s+)?(?:sits?|sitting|stands?|standing|seated|lies|lying|"
                     r"walks?|walking|waits?|waiting|leans?|leaning|smiles?|smiling|looks?|looking|holds?|holding|"
                     r"touches|touching|reaches|reaching|enters|entering|embraces|embracing|kisses|kissing|"
                     r"visible|present|in\s+frame)\b", re.I)
_PROPERTY = re.compile(r"^\s*['’]s\s+(?:house|home|room|office|estate|door|doorway|garden|business|company|"
                       r"car|letter|note|book|phone|desk|chair|address|family|husband|wife|child|children|mother|"
                       r"father|son|daughter|parents|marriage|relationship)\b", re.I)
_CITATION = re.compile(r"(?:mentions?|remembers?|recalls?|discusses?|about|refers\s+to|thinking\s+of|thought\s+of|"
                       r"speaks?\s+of|asks?\s+about)\s+(?:the\s+)?$", re.I)
_ABSENT = re.compile(r"^\s*(?:is|was|has|had)\s+(?:absent|away|left|not\s+(?:here|present|visible))\b", re.I)
_OBJECT_TAIL = re.compile(r"^\s+(?:monitor|bottle|cot|crib|stroller|carriage|clothes|food|formula|toys?|shower)\b", re.I)
_STAGES = frozenset(("infant", "young_child", "child", "teen", "adult"))


def _error(detail):
    return ValueError("Scene character identity " + detail)


def _key(value):
    return re.sub(r"\s+", " ", value.replace("’", "'").replace("‘", "'")).strip().casefold() if isinstance(value, str) else ""


def _name(value):
    return manga.valid_name(value) and _key(value) not in _PRONOUNS


def _local(path, root):
    """Do not follow even an intermediate directory link while reading metadata."""
    try:
        relative = path.relative_to(root)
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                return False
        return path.resolve().is_relative_to(root) and path.is_file()
    except (OSError, ValueError):
        return False


def _json(path, root, *, required=False):
    if not path.exists() and not path.is_symlink():
        return None
    if not _local(path, root):
        if required:
            raise _error("metadata must use local project files.")
        return None
    try:
        stat = path.stat()
        key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in _JSON_CACHE:
            with path.open(encoding="utf-8") as handle:
                value = json.load(handle)
            if not isinstance(value, dict):
                raise ValueError("not an object")
            if len(_JSON_CACHE) > 32:
                _JSON_CACHE.clear()
            _JSON_CACHE[key] = value
        return _JSON_CACHE[key]
    except (OSError, UnicodeError, ValueError):
        if required:
            raise _error("metadata is not a valid JSON object.") from None
        return None


def _manifest(root):
    for path in (root / "story_pages" / "identity_map.json", root / "identity_map.json"):
        if path.exists() or path.is_symlink():
            value = _json(path, root, required=True)
            return value if any(value.get(field) for field in ("narration", "source_characters", "roles", "scenes")) else None
    return None


def _source_chapters(root):
    folder = root / "chapters"
    if folder.is_symlink() or not folder.is_dir():
        return []
    selected = {}
    for path in folder.iterdir():
        match = re.fullmatch(r"chapter_(\d+)\.(md|txt)", path.name)
        if not match or int(match[1]) < 1 or not _local(path, root):
            continue
        number = int(match[1])
        priority = (match[2] != "md", path.name != f"chapter_{number:03d}.{match[2]}", path.name)
        if number not in selected or priority < selected[number][0]:
            selected[number] = priority, path
    return [(number, path.read_text(encoding="utf-8")) for number, (_, path) in sorted(selected.items())]


def _pattern(name):
    escaped = re.escape(name.replace("’", "'").replace("‘", "'")).replace(r"\ ", r"\s+").replace("'", "['’‘]")
    return re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.I)


def _state_aliases(root):
    state = _json(root / "state.json", root) or {}
    characters = state.get("characters")
    if not isinstance(characters, dict):
        return {}
    return {name: entry.get("aliases", []) for name, entry in characters.items()
            if isinstance(entry, dict) and isinstance(entry.get("aliases", []), list)}


def cache_signature(project_dir):
    """Fingerprint render identity bindings without changing generic cast hashes."""
    root = Path(project_dir).resolve()
    reviewed = _manifest(root)
    aliases = {}
    for name, values in _state_aliases(root).items():
        if not _name(name):
            continue
        meaningful = sorted({_key(alias) for alias in values if _name(alias) and _key(alias) != _key(name)})
        if meaningful:
            aliases[name] = meaningful
    if not reviewed and not aliases:
        return None
    value = json.dumps({"reviewed": reviewed, "aliases": aliases}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _flat_file(root, filename):
    if not isinstance(filename, str) or Path(filename).name != filename or "\\" in filename:
        return None
    path = root / "story_pages" / "charecters" / filename
    return path if path.suffix.lower() in _IMAGES and _local(path, root) else None


def read_cast(project_dir, chapters=None):
    """Add only named flat references verified in source; keep render facts blank."""
    root = Path(project_dir).resolve()
    for path in (root / "state.json", root / "manga" / "cast.json"):
        if (path.exists() or path.is_symlink()) and not _local(path, root):
            raise _error("cast metadata must use local project files.")
    cast = manga.read_cast(str(root))
    manifest = _manifest(root) or {}
    sources = _source_chapters(root) if chapters is None else chapters
    text = "\n".join(value for number, value in sources if type(number) is int and number > 0 and isinstance(value, str))
    known = {_key(name) for name in cast}
    for name in cast:
        if name.casefold().startswith("the "):
            known.add(_key(name[4:]))
    for aliases in _state_aliases(root).values():
        known.update(_key(alias) for alias in aliases if _name(alias))
    roles = manifest.get("roles") or []
    for role in roles if isinstance(roles, list) else []:
        if isinstance(role, dict) and isinstance(role.get("aliases"), list):
            known.update(_key(alias) for alias in role["aliases"] if _name(alias))
    candidates = []
    supplied = manifest.get("source_characters") or {}
    if isinstance(supplied, dict):
        for name, entry in supplied.items():
            # A reviewed, literally source-named person can need a new image.
            # The capitalization/source match below is still mandatory.
            if _name(name) and isinstance(entry, dict):
                candidates.append(name)
    folder = root / "story_pages" / "charecters"
    if not folder.is_symlink() and folder.is_dir() and folder.resolve().is_relative_to(root):
        for path in sorted(folder.iterdir()):
            if not _flat_file(root, path.name) or not re.fullmatch(r"[A-Za-z]+(?:[ _-][A-Za-z]+){0,3}", path.stem):
                continue
            words = re.split(r"[ _-]", path.stem)
            if words[-1].casefold() in ("legacy", "old", "previous", "reference", "ref"):
                continue
            candidate = " ".join(words)
            if _key(candidate) not in _GENERIC_FILES:
                candidates.append(candidate)
    for candidate in candidates:
        if not _name(candidate) or _key(candidate) in known:
            continue
        # Capitalization comes from source, not title-casing a filename into canon.
        matches = [match.group() for match in _pattern(candidate).finditer(text)
                   if all(word[:1].isupper() for word in match.group().split())]
        if not matches:
            continue
        name = Counter(matches).most_common(1)[0][0]
        if _key(name) not in known:
            cast[name] = manga._blank(name)
            known.add(_key(name))
    return cast


def _aliases(root, cast, manifest, chapter_number):
    canonical = {_key(name): name for name in cast if _name(name)}
    owners, spelling = defaultdict(set), {}
    roles = (manifest or {}).get("roles", [])
    scopes = defaultdict(set)
    for role in roles if isinstance(roles, list) else []:
        if isinstance(role, dict) and isinstance(role.get("chapters"), list):
            name = canonical.get(_key(role.get("name")))
            if name:
                scopes[name].update(number for number in role["chapters"] if type(number) is int)
    for name, values in _state_aliases(root).items():
        target = canonical.get(_key(name))
        if not target or (target in scopes and chapter_number not in scopes[target]):
            continue
        for alias in values:
            if _name(alias) and _key(alias) not in canonical:
                owners[_key(alias)].add(target)
                spelling.setdefault(_key(alias), alias)
    active = []
    approved = defaultdict(set)
    for role in roles if isinstance(roles, list) else []:
        if not isinstance(role, dict) or not isinstance(role.get("chapters"), list) or chapter_number not in role["chapters"]:
            continue
        target = canonical.get(_key(role.get("name")))
        if not target:
            raise _error("map references an unknown role.")
        active.append((target, role))
        for alias in role.get("aliases", []) if isinstance(role.get("aliases", []), list) else []:
            if _name(alias) and _key(alias) not in canonical:
                approved[_key(alias)].add(target)
                spelling[_key(alias)] = alias
    owners.update(approved)  # Reviewed chapter roles take precedence over generated state aliases.
    aliases = {spelling[key]: next(iter(names)) for key, names in owners.items() if len(names) == 1}
    return canonical, aliases, active


def _scene_source(root, chapter_number, scene_index0):
    folder = root / "chapters"
    if not folder.is_dir() or folder.is_symlink():
        return None
    selected = []
    for path in folder.iterdir():
        match = re.fullmatch(r"chapter_(\d+)\.(md|txt)", path.name)
        if match and int(match[1]) == chapter_number and _local(path, root):
            selected.append(((match[2] != "md", path.name != f"chapter_{chapter_number:03d}.{match[2]}", path.name), path))
    if not selected:
        return None
    path = min(selected, key=lambda item: item[0])[1]
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _CHAPTER_CACHE:
        from pipeline.story_pages import _scenes
        if len(_CHAPTER_CACHE) > 64:
            _CHAPTER_CACHE.clear()
        _CHAPTER_CACHE[key] = _scenes(path.read_text(encoding="utf-8"))
    chunks = _CHAPTER_CACHE[key]
    return chunks[scene_index0] if 0 <= scene_index0 < len(chunks) else None


def _scene_override(project_dir, chapter_number, scene_index0, scene_text=None):
    root = Path(project_dir).resolve()
    mapping = _manifest(root) or {}
    scenes = mapping.get("scenes", {})
    value = scenes.get(f"{chapter_number}:{scene_index0 + 1}") if isinstance(scenes, dict) else None
    if not isinstance(value, dict):
        return None
    expected = value.get("source_sha256")
    if expected:
        text = _scene_source(root, chapter_number, scene_index0) if scene_text is None else scene_text
        if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
            return None
    return value


def scene_stages(project_dir, chapter_number, scene_index0, scene_text=None):
    """Fast source-hashed life-stage hints; never infers a numeric story age."""
    if type(chapter_number) is not int or type(scene_index0) is not int or chapter_number < 1 or scene_index0 < 0:
        return {}
    value = _scene_override(project_dir, chapter_number, scene_index0, scene_text) or {}
    stages = value.get("character_stages", {})
    if not isinstance(stages, dict):
        return {}
    return {name: str(int(stage)) if stage.isdigit() else stage for name, stage in stages.items()
            if _name(name) and isinstance(stage, str) and (stage in _STAGES or re.fullmatch(r"\d{1,2}", stage))}


def build_context(project_dir, chapter_number, scene_index0, scene_text, chapter_text, cast, previous_end=None):
    """Return a namespace and reviewed identity instructions for one source scene."""
    if type(chapter_number) is not int or chapter_number < 1 or type(scene_index0) is not int or scene_index0 < 0:
        raise _error("requires a valid chapter and scene number.")
    root = Path(project_dir).resolve()
    manifest = _manifest(root)
    canonical, aliases, roles = _aliases(root, cast, manifest, chapter_number)
    lookup = dict(canonical, **{_key(alias): name for alias, name in aliases.items()})
    chapter_text = chapter_text if isinstance(chapter_text, str) else ""
    scene_text = scene_text if isinstance(scene_text, str) else ""
    explicit = {name for form, name in lookup.items() if _pattern(form).search(chapter_text)}
    scene_names = {name for form, name in lookup.items() if _pattern(form).search(scene_text)}
    notes = []
    admitted = set(explicit)
    narration = (manifest or {}).get("narration", {})
    if isinstance(narration, dict):
        pov = canonical.get(_key(narration.get("character")))
        if pov:
            admitted.add(pov)
            pronoun = manga._text(narration.get("pronoun"), 40)
            notes.append(f"Narration {pronoun!r} refers to {pov}; use the character's canonical name in structured fields.")
            instruction = manga._text(narration.get("instruction"), 1000)
            if instruction:
                notes.append(instruction)
    for name, role in roles:
        admitted.add(name)
        note = manga._text(role.get("note"), 1000)
        if note:
            notes.append(note)
    # With no reviewed map, multiple explicit names provide a useful namespace.
    # A single name with no first/second-person narration is also unambiguous.
    narrator_unmapped = bool(re.search(r"\b(?:I|me|my|we|our|you|your)\b", chapter_text, re.I))
    strict = manifest is not None or (bool(explicit) and (len(explicit) > 1 or not narrator_unmapped))
    if not strict:
        admitted = set(canonical.values())
    allowed, mentioned = set(admitted), set()
    override = _scene_override(project_dir, chapter_number, scene_index0, scene_text)
    reviewed_scenes = (manifest or {}).get("scenes", {})
    original_override = reviewed_scenes.get(f"{chapter_number}:{scene_index0 + 1}") if isinstance(reviewed_scenes, dict) else None
    if isinstance(original_override, dict) and original_override.get("source_sha256") and override is None:
        notes.append("The reviewed scene override was ignored because its source hash changed. Resolve identities from the current source prose.")
    if isinstance(override, dict):
        def names(field):
            values = override.get(field, [])
            if not isinstance(values, list):
                raise _error("scene map must list canonical identities.")
            result = set()
            for value in values:
                name = lookup.get(_key(value))
                if not name or name not in admitted:
                    raise _error("scene map names lack chapter source evidence.")
                result.add(name)
            return result
        mentioned = names("mentioned")
        allowed = names("present") if "present" in override else allowed - mentioned
        if allowed & mentioned:
            raise _error("scene map marks the same person present and mentioned-only.")
        note = manga._text(override.get("note"), 1000)
        if note:
            notes.append(note)
    ordered = [name for name in cast if name in allowed]
    if strict:
        notes.append("Visible characters and dialogue speakers must use only: " + (", ".join(ordered) or "none (setting/detail frames only)") + ".")
    if mentioned:
        notes.append("Mentioned-only identities are not visible actors or speakers: " + ", ".join(sorted(mentioned)) + ".")
    if scene_names:
        notes.append("Names or approved roles actually referenced in this source scene: " + ", ".join(name for name in cast if name in scene_names) +
                     ". A reference to someone does not by itself mean that person is present.")
    stages = scene_stages(project_dir, chapter_number, scene_index0, scene_text)
    if stages:
        notes.append("Source-supported life stages: " + "; ".join(f"{name}: {stage}" for name, stage in stages.items()) + ". Do not substitute a different age variant.")
    notes.append("Never use a pronoun as a character alias, infer a new identity from a pronoun, or replace names across the prose.")
    return {"allowed_names": ordered, "aliases": aliases, "chapter_names": [name for name in cast if name in admitted],
            "scene_names": [name for name in cast if name in scene_names],
            "character_stages": stages,
            "mentioned_names": [name for name in cast if name in mentioned], "hard_source_guard": strict,
            "scene_override": isinstance(override, dict), "mapped": manifest is not None, "note": "\n".join(notes)}


def _visible(text, match):
    before, after = text[:match.start()], text[match.end():]
    if _BODY.search(after) or _ACTION.search(after):
        return True
    return not (_PROPERTY.search(after) or _OBJECT_TAIL.search(after) or _CITATION.search(before) or _ABSENT.search(after))


def normalize_and_validate(raw, cast, context):
    """Normalize exact structured aliases, then reject cross-scene identities."""
    clean = copy.deepcopy(raw)
    if not isinstance(clean, dict):
        return clean
    canonical = {_key(name): name for name in cast if _name(name)}
    aliases = context.get("aliases", {}) if isinstance(context, dict) else {}
    lookup = dict(canonical)
    for alias, target in aliases.items():
        if _name(alias) and target in cast and _key(alias) not in canonical:
            lookup[_key(alias)] = target
    allowed = set(context.get("allowed_names", canonical.values()))
    admitted = set(context.get("chapter_names", canonical.values()))
    strict = context.get("hard_source_guard", False)
    scene_override = context.get("scene_override", False)

    def actor(value):
        name = lookup.get(_key(value))
        if not name or name not in allowed:
            raise _error("does not match an allowed source actor or speaker.")
        return name

    def check_text(value, visible=False):
        if not isinstance(value, str) or not strict:
            return
        for form, name in lookup.items():
            for match in _pattern(form).finditer(value):
                if name not in admitted:
                    raise _error("text introduces a name outside this source chapter.")
                if visible and scene_override and name not in allowed and _visible(value, match):
                    raise _error("text depicts a mentioned-only or absent character.")

    wardrobe = clean.get("wardrobe")
    if isinstance(wardrobe, dict):
        normalized = {}
        for name, value in wardrobe.items():
            target = lookup.get(_key(name), name)
            if target in normalized and normalized[target] != value:
                raise _error("wardrobe aliases conflict.")
            normalized[target] = value
        clean["wardrobe"] = normalized
    for page in clean.get("pages", []) if isinstance(clean.get("pages", []), list) else []:
        if not isinstance(page, dict):
            continue
        for panel in page.get("panels", []) if isinstance(page.get("panels", []), list) else []:
            if not isinstance(panel, dict):
                continue
            for character in panel.get("characters", []) if isinstance(panel.get("characters", []), list) else []:
                if not isinstance(character, dict):
                    raise _error("requires a named actor object.")
                character["name"] = actor(character.get("name"))
            for line in panel.get("dialogue", []) if isinstance(panel.get("dialogue", []), list) else []:
                if not isinstance(line, dict):
                    continue
                if line.get("speaker") is not None and (not isinstance(line["speaker"], str) or line["speaker"].strip()):
                    line["speaker"] = actor(line["speaker"])
                check_text(line.get("text"))
            check_text(panel.get("description"), visible=True)
            check_text(panel.get("extras"), visible=True)
            check_text(panel.get("setting"))
    context_value = clean.get("scene_context")
    if isinstance(context_value, dict):
        check_text(context_value.get("location"))
    return clean
