"""Render-only character descriptions and reusable reference images.

GET helpers never write or generate. Supported facts are extracted as neutral,
controlled attributes; free-form story descriptions are never sent to an image
service. Creative casting is labelled separately and never changes canon/state.
"""
import hashlib
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import unicodedata

from PIL import Image

import activity
from pipeline import manga, story_page_identity as identity
from pipeline.errors import PipelineCancelledError
from pipeline.image_mcp import MCPError
from pipeline.story_page_refs import resolve_reference, page_age, _stems, _variant_age

_LOCKS = {}
_GENERATION_LOCKS = {}
_LOCKS_LOCK = threading.Lock()
_ID = re.compile(r"[a-z0-9_]{1,100}")
_AGE = re.compile(r"\b(?:age|aged)\s*:?\s*(\d{1,2})\b|\b(\d{1,2})[- ]years?[- ]old\b", re.I)
_ROLES = ((r"rich\s+bartender|wealthy\s+bartender", "affluent bartender"),
          (r"chief\s+lineman", "chief utility lineman"), (r"\blineman\b", "utility lineman"),
          (r"packing\s+worker|packing.line", "packing-plant worker"), (r"plant\s+manager|manager of.{0,35}plant", "plant manager"),
          (r"\bsurgeon\b", "surgeon"), (r"\bpriest\b", "priest"), (r"\bbartender\b", "bartender"),
          (r"showroom\s+salesman|\bsalesman\b", "showroom salesperson"), (r"personal\s+assistant|\bassistant\b", "personal assistant"),
          (r"\binvestor\b", "investor"), (r"catering", "catering business owner"), (r"supply\s+business|\bdistributor\b", "supply-business owner"),
          (r"\bcrewman\b", "ship crew member"), (r"shipwreck|stranded\s+survivor", "shipwreck survivor"),
          (r"\bcollege\b", "college student"), (r"\bstudent\b|\bschool\b", "student"),
          (r"house\s+maid|household", "household worker"))
_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_HIDDEN = {"", "unknown", "unspecified", "not specified", "none", "n/a"}
_REVIEWED_ROLES = {value for _, value in _ROLES} | {"bar acquaintance", "client principal", "town-hall contact", "builder"}
# Only geographic names cross the boundary from free-form setting metadata.
# They describe the story's locale, never a character's race or nationality.
_PLACES = ("Kerala", "Tamil Nadu", "Karnataka", "Maharashtra", "Gujarat", "Punjab", "Goa", "West Bengal",
           "Kochi", "Thiruvananthapuram", "Mumbai", "Delhi", "Chennai", "Bengaluru", "Hyderabad", "Kolkata", "India",
           "Dubai", "Abu Dhabi", "United Arab Emirates", "UAE", "Sri Lanka", "Nepal", "Bangladesh", "Pakistan",
           "Singapore", "Malaysia", "Indonesia", "Thailand", "Vietnam", "Japan", "China", "South Korea", "Philippines",
           "United Kingdom", "England", "Scotland", "Wales", "Ireland", "London", "France", "Paris", "Germany", "Berlin",
           "Italy", "Rome", "Spain", "Portugal", "Netherlands", "Sweden", "Norway", "Finland", "Poland", "Greece",
           "United States", "USA", "New York", "Los Angeles", "Canada", "Toronto", "Mexico", "Brazil", "Argentina",
           "Australia", "Sydney", "New Zealand", "South Africa", "Nigeria", "Kenya", "Egypt", "Morocco",
           "Saudi Arabia", "Qatar", "Oman", "Bahrain", "Kuwait", "Iraq", "Iran", "Lebanon", "Israel", "Palestine")


def _lock(project_dir):
    key = str(Path(project_dir).resolve())
    with _LOCKS_LOCK:
        return _LOCKS.setdefault(key, threading.RLock())


def _generation_lock(project_dir):
    key = str(Path(project_dir).resolve())
    with _LOCKS_LOCK:
        return _GENERATION_LOCKS.setdefault(key, threading.Lock())


def _folder(project_dir, create=False):
    path = Path(project_dir).resolve()
    for part in ("story_pages", "charecters"):
        path /= part
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError("Character reference storage must use local directories, not symbolic links.")
        if create:
            path.mkdir(exist_ok=True)
    return path


def _registry(project_dir):
    path = _folder(project_dir) / "characters.json"
    if path.is_symlink():
        raise ValueError("Character registry must not be a symbolic link.")
    value = manga._read_json(str(path), {"version": 1, "characters": {}})
    if not isinstance(value.get("characters"), dict):
        raise ValueError("The saved character reference registry is invalid.")
    return value


def _save(project_dir, registry):
    manga._write_json(str(_folder(project_dir, True) / "characters.json"), registry)


def _put(project_dir, profile):
    # Network calls and progress callbacks must never hold this short lock.
    with _lock(project_dir):
        registry = _registry(project_dir)
        registry["characters"][profile["id"]] = dict(profile)
        _save(project_dir, registry)


def _text(value, limit=300):
    return re.sub(r"\s+", " ", value).strip()[:limit] if isinstance(value, str) else ""


def _slug(name):
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", plain).strip("_")[:48] or "character"


def _identifier(name, variant):
    return f"{_slug(name)}__{hashlib.sha256(name.encode()).hexdigest()[:8]}__{variant}"


def _page_text(page):
    if not isinstance(page, dict):
        return ""
    if isinstance(page.get("prompt"), str):
        return page["prompt"]
    return " ".join(_text(panel.get("description")) for panel in (page.get("panels") or []) if isinstance(panel, dict))


def _age(name, description, identity, page):
    # Page-specific ages are used only when explicitly tied to this character.
    direct = _variant_age(name, _page_text(page))
    if direct:
        return direct, "page"
    value = _text(identity.get("age_range"), 80)
    if value.casefold() not in _HIDDEN and re.fullmatch(r"(?:\d{1,2}(?:\s*[-–]\s*\d{1,2})?|(?:early|mid|late)[ -]?(?:twenties|thirties|forties|fifties|sixties|seventies)|adult|child|infant|baby|teenager|teen)", value, re.I):
        return {"baby": "infant", "teenager": "teen"}.get(value.casefold(), value), "cast"
    first = re.split(r"[.!?]", description, maxsplit=1)[0]
    direct = _variant_age(name, first)
    if direct:
        return direct, "state"
    # A possessive child-subject description such as "Elrico and Neria's
    # son, 14" describes Tomas. The same phrase must not age either parent.
    child_subject = re.match(r"(?P<owners>[A-Z][a-z]+(?:\s+and\s+[A-Z][a-z]+)?)[’']s\s+(?:son|daughter|child)\s*,\s*(?:(?:age|aged)\s*:?\s*)?(\d{1,2})\b", first)
    if child_subject and not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", child_subject['owners'], re.I):
        return child_subject[2], "state"
    # An unnamed record's introductory age may describe its own subject, but
    # ages after relationship/other-person clauses are not this person's age.
    head = re.split(r";|\b(?:of|to|with|whose|who|has|having|and|her|his|their|named|called)\b", first, maxsplit=1, flags=re.I)[0]
    numeric = _AGE.search(head)
    if numeric:
        return next(value for value in numeric.groups() if value), "state"
    head = re.sub(r"^(?:an?|the)\s+", "", head.strip(), flags=re.I)
    phrase = re.match(r"(?:early|mid|late)[ -]?(?:twenties|thirties|forties|fifties|sixties|seventies)\b|(?:infant|baby|child|teenager|teen|adult)\b", head, re.I)
    if phrase:
        value = phrase.group().replace("-", " ")
        return {"baby": "infant", "teenager": "teen"}.get(value.casefold(), value), "state"
    older = re.match(r"(?:about|approximately)\s+(seventy|sixty|eighty)\b", head, re.I)
    if older:
        return {"seventy": "about 70", "sixty": "about 60", "eighty": "about 80"}[older[1].lower()], "state"
    return "not specified", "unknown"


def _setting_facts(state):
    metadata = state.get("metadata")
    value = metadata.get("setting") if isinstance(metadata, dict) else None
    if not isinstance(value, str):
        return []
    found = []
    for place in _PLACES:
        match = re.search(r"(?<!\w)" + re.escape(place) + r"(?!\w)", value[:5000], re.I)
        if match:
            found.append((match.start(), place))
    places = [place for _, place in sorted(found)][:8]
    if not places:
        return []
    return ["Story setting context: " + ", ".join(places) + ". This is location context, not a personal ethnicity fact."]


def _facts(project_dir, name, page):
    state = manga._read_json(str(Path(project_dir) / "state.json"), {})
    actor = (state.get("characters") or {}).get(name, {})
    actor = actor if isinstance(actor, dict) else {}
    cast = manga.read_cast(project_dir).get(name, {})
    identity = cast.get("identity") if isinstance(cast.get("identity"), dict) else {}
    reviewed = _reviewed_facts(project_dir, name)
    description = _text(actor.get("description"), 5000)  # Read locally; never return or transmit this string.
    correction = ""
    if name.casefold() == "roy":
        sidecar = _folder(project_dir) / "roy.reference.json"
        if not sidecar.is_symlink():
            correction = _text(manga._read_json(str(sidecar), {}).get("user_correction"), 200)
    # Exact cast labels describe this character; prose may mention another
    # person's occupation later, so only inspect its introductory sentence.
    intro = re.split(r"[.!?]", description, maxsplit=1)[0]
    role_text = correction or name
    role = next((value for pattern, value in _ROLES if re.search(pattern, role_text, re.I)), "")
    if not correction and reviewed.get("role"):
        role = reviewed["role"]
    if not role:
        role = next((value for pattern, value in _ROLES if re.search(pattern, intro, re.I)), "story character")
    if "parents" in name.casefold():
        role = "parent group"
    elif re.search(r"school\s*(?:boys|girls|children)", name, re.I):
        role = "school peer group"
    elif "younger child" in name.casefold():
        role = "child family member"
    elif "baby" in name.casefold():
        role = "infant family member"
    gender_text = _text(identity.get("gender") or actor.get("gender") or reviewed.get("gender")).lower()
    gender = "female" if re.search(r"\b(?:female|woman|girl)\b", gender_text) else "male" if re.search(r"\b(?:male|man|boy)\b", gender_text) else "not specified"
    explicit_age = page_age(project_dir, name, page)
    age, age_source = (explicit_age, "scene") if explicit_age else _age(name, description, identity, page)
    typed_age = age
    variant = "default"
    if name.casefold() == "sara":
        hint = explicit_age
        variant = hint if hint in ("infant", "young_child", "child", "teen", "adult") else "age_" + hint if hint and hint.isdigit() else "unresolved"
        age, age_source = (hint, "page") if hint else ("not specified", "unknown")
        typed_age = age
        if hint in ("infant", "young_child", "child", "teen") or hint and hint.isdigit() and int(hint) < 18:
            role = "child family member"
    elif age.isdigit():
        variant = "age_" + age
    elif age == "young_child":
        variant, role = "young_child", "child family member"
    elif age.lower() in ("infant", "baby") or role == "infant family member":
        variant, age = "infant", "infant"
    elif age in ("child", "teen", "adult"):
        variant = age
    elif role == "school peer group":
        variant, age = "school_group", "school age; exact ages not specified"
    elif role == "child family member":
        variant = "child_age_unspecified"
    count = 2 if role == "parent group" else None
    if role == "school peer group":
        match = re.search(r"\b(\d+|two|three|four|five|six|seven|eight)\s+(?:boys|girls|children|students)\b", description, re.I)
        if match:
            count = int(match[1]) if match[1].isdigit() else _NUMBERS[match[1].lower()]
    age = {"young_child": "young child; exact age not specified", "child": "child; exact age not specified",
           "teen": "teenager; exact age not specified", "adult": "adult; exact age not specified"}.get(typed_age, age)
    age_label = "Scene age" if age_source in ("page", "scene") else "Saved-state age" if age_source == "state" else "Cast age" if age_source == "cast" else "Story age"
    facts = ["Role: " + role + ".", "Gender: " + gender + ".", age_label + ": " + age + "."]
    facts.extend(_setting_facts(state))
    appearances = []
    patterns = {"hair": r"\b(?:black|brown|blond|blonde|grey|gray|white|auburn|short|long|curly|straight|wavy|bald|bob|braided)\b",
                "eyes": r"\b(?:brown|blue|green|hazel|grey|gray|dark)\b",
                "skin": r"\b(?:dark brown|medium brown|light brown|brown|olive|fair|dark|tan)\b",
                "build": r"\b(?:slim|lean|stocky|broad|average|heavyset|athletic)\b"}
    for key, pattern in patterns.items():
        tokens = list(dict.fromkeys(match.group().lower() for match in re.finditer(pattern, _text(identity.get(key)), re.I)))
        if tokens:
            value = f"{key.capitalize()}: " + ", ".join(tokens) + "."
            facts.append(value)
            appearances.append(value)
    if re.search(r"\b(?:dark-skinned|Black man|Black woman)\b", description, re.I):
        facts.append("Appearance: Black/dark-skinned.")
        appearances.append("Black/dark-skinned appearance.")
    if count:
        facts.append(f"Reference group: {count} people.")
    return {"role": role, "gender": gender, "age": age, "age_source": age_source, "variant": variant,
            "count": count, "supported_facts": facts, "appearance": appearances,
            "user_correction": "Roy is a rich bartender." if correction and role == "affluent bartender" else ""}


def _reviewed_facts(project_dir, name):
    manifest = identity._manifest(Path(project_dir).resolve()) or {}
    characters = manifest.get("source_characters")
    entry = characters.get(name) if isinstance(characters, dict) else None
    if not isinstance(entry, dict):
        return {}
    role = _text(entry.get("role")).casefold()
    gender = _text(entry.get("gender")).casefold()
    return {"role": role if role in _REVIEWED_ROLES else "",
            "gender": gender if gender in ("male", "female", "man", "woman", "boy", "girl") else ""}


def _brief(name, facts):
    seed = int(hashlib.sha256((name + facts["variant"]).encode()).hexdigest()[:8], 16)
    colours = ("navy", "muted green", "warm grey", "burgundy", "slate blue")
    colour = colours[seed % len(colours)]
    child = facts["variant"] in ("age_4", "age_14", "infant", "young_child", "child", "teen", "school_group", "child_age_unspecified") or facts["age"].isdigit() and int(facts["age"]) < 18
    if facts["role"] == "school peer group":
        group = f"exactly {facts['count']} school-age peers" if facts["count"] else "school-age peers whose exact group size is unspecified"
        design = f"A group of {group} with distinct natural faces, ordinary age-appropriate {colour} school uniforms, and relaxed neutral postures. No adult styling."
    elif facts["role"] == "parent group":
        design = f"A two-person parent group of mature/older figures with distinct natural faces, modest ordinary {colour} and neutral everyday clothing appropriate to the established family locale, and relaxed neutral postures. Their mature appearance is a creative casting choice, not a numeric canon age."
    elif facts["variant"] == "infant":
        design = f"An infant in an ordinary cotton {colour} long-sleeve romper, with natural infant proportions and a calm neutral expression."
    elif child:
        age_label = (f"A {facts['age']}-year-old child" if facts["age"].isdigit() else
                     "A very young child whose exact age is unspecified" if facts["variant"] == "young_child" else
                     "A teenager whose exact age is unspecified" if facts["variant"] == "teen" else "A child whose exact age is unspecified")
        proportions = "natural teenage proportions" if facts["variant"] == "teen" else "natural child proportions"
        design = f"{age_label}, with {proportions}, simple tidy hair, a plain {colour} everyday shirt and full-length trousers, and a neutral expression. No adult styling."
    elif facts["role"] == "affluent bartender":
        design = "An affluent bartender wearing a tailored charcoal waistcoat, crisp white shirt with neatly rolled sleeves, black trousers and a tasteful wristwatch, with a calm professional expression."
    else:
        clothes = ("practical utility work shirt and trousers" if "lineman" in facts["role"] or "plant" in facts["role"] else
                   "modest medical scrubs" if facts["role"] == "surgeon" else "simple clergy shirt and dark trousers" if facts["role"] == "priest" else
                   "plain professional shirt and trousers" if facts["role"] in ("personal assistant", "plant manager", "investor", "showroom salesperson") else
                   "simple everyday shirt and full-length trousers")
        hair = ("short neatly combed dark hair", "natural shoulder-length dark hair", "short softly waved dark hair")[seed % 3]
        design = f"A fictional person with {hair}, a distinct natural face and {colour} {clothes}, shown with a calm neutral expression. The exact story age remains as stated in the supported facts, with no invented numeric age."
    choices = ["The exact face, unspecified hair/style, outfit cut and palette are creative casting choices, not canon facts.", design]
    if facts["role"] == "parent group":
        choices.append("The group reference uses two parent figures; their individual identities and appearances are not added to story canon.")
    description = "Supported facts: " + " ".join(facts["supported_facts"]) + " Visual design (chosen, not canon): " + design
    return description, choices


def _safe_file(project_dir, value, verify=False):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        return None
    root = _folder(project_dir)
    current = root
    for part in Path(value).parts:
        if part in ("..", "."):
            return None
        current /= part
        if current.is_symlink():
            return None
    if not current.is_file() or not current.resolve().is_relative_to(root.resolve()):
        return None
    if verify and not _valid_image(current):
        return None
    return current


def _destination(project_dir, value):
    if not isinstance(value, str) or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError("The saved character reference destination is invalid.")
    parts = Path(value).parts
    if len(parts) != 2 or parts[0] != "generated" or not re.fullmatch(r"[a-z0-9_]+\.png", parts[1]):
        raise ValueError("Generated references must use their local character storage directory.")
    path = _folder(project_dir) / value
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("Character reference destinations must not be symbolic links.")
    return path


def _valid_image(path, png_only=False):
    try:
        with Image.open(path) as image:
            if image.format not in (("PNG",) if png_only else ("PNG", "JPEG", "WEBP")):
                return False
            image.verify()
        return True
    except Exception:
        return False


def _public(value):
    fields = ("id", "name", "variant", "label", "origin", "status", "description", "file", "error", "generated_at")
    return {key: value[key] for key in fields if key in value}


def _label(name, variant):
    suffix = "age " + variant[4:] if variant.startswith("age_") else {
        "infant": "infant", "young_child": "young child", "child": "child", "teen": "teenager", "adult": "adult", "unresolved": "age unresolved"}.get(variant, "")
    return name + (" (" + suffix + ")" if suffix else "")


def _describe(project_dir, name, page=None):
    if not manga.valid_name(name):
        raise ValueError("Choose a valid character name.")
    facts = _facts(project_dir, name, page)
    variant = facts["variant"]
    identifier = _identifier(name, variant)
    stored = _registry(project_dir)["characters"].get(identifier)
    reference, warning = resolve_reference(project_dir, name, page)
    if isinstance(stored, dict) and stored.get("name") == name and stored.get("variant") == variant:
        profile = dict(stored)
        path = _safe_file(project_dir, profile.get("file"), verify=True)
        selected_same = reference is None or path and Path(reference).resolve() == path.resolve()
        if profile.get("origin") == "generated" and path and selected_same:
            profile.update(status="ready", error="")
            return profile
    else:
        profile = {}
    old_path = _safe_file(project_dir, profile.get("file"))
    invalid_generated = profile.get("origin") == "generated" and reference is not None and old_path and Path(reference).resolve() == old_path.resolve()
    if reference is not None and not invalid_generated:
        path = Path(reference).resolve()
        try:
            relative = str(path.relative_to(_folder(project_dir).resolve()))
        except ValueError:
            relative = None
        provided = {"id": identifier, "name": name, "variant": variant, "label": _label(name, variant),
                    "origin": "provided", "status": "ready", "description": "Supported facts: " + " ".join(facts["supported_facts"]) + " Appearance is defined by the provided reference image.",
                    "supported_facts": facts["supported_facts"], "design_choices": [], "provided_path": str(path), "error": ""}
        if facts["user_correction"]:
            provided["user_correction"] = facts["user_correction"]
        if relative:
            provided["file"] = relative
        return provided
    if profile:
        if profile.get("status") == "ready":
            profile.update(status="missing", error="The saved character reference file is missing.")
        return profile
    description, choices = _brief(name, facts)
    error = (warning if variant == "unresolved" else "") or ("Specify this scene's age before creating an age-specific reference." if variant == "unresolved" else
                        "The school group's size is not specified; provide its reference before rendering." if facts["role"] == "school peer group" and not facts["count"] else "")
    return {"id": identifier, "name": name, "variant": variant,
            "label": _label(name, variant),
            "origin": "generated", "status": "missing", "description": description, "supported_facts": facts["supported_facts"],
            "design_choices": choices, "role": facts["role"], "age_source": facts["age_source"], "error": error,
            "file": "generated/" + identifier + ".png"}


def describe(project_dir, name, page=None):
    """Read a safe public profile without saving or calling an image service."""
    with _lock(project_dir):
        return _public(_describe(project_dir, name, page))


def _names(project_dir, pages=None):
    names = list(identity.read_cast(project_dir))
    for page in pages or []:
        for reference in page.get("references") or []:
            name = reference.get("name") if isinstance(reference, dict) else None
            if manga.valid_name(name) and name not in names:
                names.append(name)
    return names


def _all_profiles(project_dir, pages=None):
    registry = _registry(project_dir)["characters"]
    profiles = {}
    # A description depends on the effective age, rather than on the page's
    # other story content. Keep one representative for each age, including
    # an unresolved age, instead of rereading every cast/reference per page.
    representatives = {}
    for page in pages or []:
        names = dict.fromkeys(ref.get("name") for ref in page.get("references", [])
                              if isinstance(ref, dict) and manga.valid_name(ref.get("name")))
        for name in names:
            age = page_age(project_dir, name, page)
            # _age also accepts explicit 'aged NN' in a page draft. Preserve
            # those variants when the shared resolver has no numeric hint.
            fallback_age, source = _age(name, "", {}, page) if age is None else (None, None)
            key = age or (fallback_age if source == "page" else None)
            representatives.setdefault(name, {}).setdefault(key, page)
    for name in _names(project_dir, pages):
        matching_pages = list(representatives.get(name, {}).values())
        variants = [value for value in registry.values() if isinstance(value, dict) and value.get("name") == name]
        for page in matching_pages or [None]:
            value = _describe(project_dir, name, page)
            profiles[value["id"]] = value
        for value in variants:
            profiles.setdefault(value["id"], value)
        if name.casefold() == "sara" and not matching_pages:
            for age in ("4", "18"):
                reference, _ = resolve_reference(project_dir, name, {"prompt": f"Sara age {age}."})
                if reference:
                    value = _describe(project_dir, name, {"prompt": f"Sara age {age}."})
                    profiles[value["id"]] = value
            if any(value.get("variant") in ("age_4", "age_18") for value in profiles.values() if value.get("name") == name):
                profiles = {key: value for key, value in profiles.items() if value.get("name") != name or value.get("variant") != "unresolved"}
    return list(profiles.values())


def list_characters(project_dir, pages=None):
    with _lock(project_dir):
        return [_public(value) for value in _all_profiles(project_dir, pages)]


def save_descriptions(project_dir, pages=None):
    """Explicitly save stable neutral briefs without generating any images."""
    with _lock(project_dir):
        registry = _registry(project_dir)
        values = _all_profiles(project_dir, pages)
        for value in values:
            registry["characters"][value["id"]] = value
        _save(project_dir, registry)
        return [_public(value) for value in values]


def _atomic(path, data):
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        # Atomic creation without clobbering a file added while MCP was busy.
        os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _output(result, directory):
    if directory.is_symlink():
        raise MCPError("Generated character storage must not be a symbolic link.")
    if not isinstance(result, dict) or result.get("errors"):
        raise MCPError("The image service could not create this character reference.")
    images = result.get("images")
    if not isinstance(images, list) or not images or not isinstance(images[0], dict):
        raise MCPError("The image service did not return a character reference file.")
    value = images[0].get("path")
    if not isinstance(value, str):
        raise MCPError("The image service returned an invalid character reference path.")
    path = Path(value)
    path = path if path.is_absolute() else directory / path
    try:
        relative = path.relative_to(directory)
        current = directory
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Symbolic link")
        if not path.resolve(strict=True).is_relative_to(directory.resolve()) or not _valid_image(path, png_only=True):
            raise ValueError("Invalid output")
        return path, path.read_bytes(), images[0].get("id")
    except (OSError, ValueError):
        raise MCPError("The image service returned an unsafe or unreadable character PNG.") from None


def _stage_category(value):
    if isinstance(value, str) and value.isdigit():
        return "child" if int(value) < 18 else "adult"
    if isinstance(value, str) and value.startswith("age_") and value[4:].isdigit():
        return "child" if int(value[4:]) < 18 else "adult"
    if value in ("infant", "young_child", "child_age_unspecified", "school_group", "child", "baby", "teen", "teenager"):
        return "child"
    if value == "adult" or isinstance(value, str) and re.search(r"twenties|thirties|forties|fifties|sixties|seventies|about (?:60|70|80)", value):
        return "adult"
    return None


def _record_category(record):
    category = _stage_category(record.get("variant"))
    if category or record.get("variant", "default") != "default":
        return category
    facts = record.get("supported_facts")
    for fact in facts if isinstance(facts, list) else []:
        match = re.fullmatch(r"(?:Scene|Cast|Saved-state|Story) age: (.+)\.", fact) if isinstance(fact, str) else None
        if match and _stage_category(match[1]):
            return _stage_category(match[1])
    return None


def _project_image(project_dir, path):
    root = Path(project_dir).resolve()
    path = Path(path)
    try:
        relative = path.relative_to(root)
        current = root
        for part in relative.parts:
            current /= part
            if part == ".." or current.is_symlink():
                return None
        if path.resolve().is_relative_to(root) and _valid_image(path):
            return path.resolve()
    except (OSError, ValueError):
        pass
    return None


def _sibling_reference(project_dir, profile):
    """Select only this named character and a compatible child/adult category."""
    category = _stage_category(profile["variant"])
    if category is None:
        return None
    candidates = []
    with _lock(project_dir):
        records = list(_registry(project_dir)["characters"].values())
    for record in records:
        if not isinstance(record, dict) or record.get("name") != profile["name"] or record.get("status") != "ready":
            continue
        variant = record.get("variant", "default")
        if variant == profile["variant"] or _record_category(record) != category:
            continue
        path = _safe_file(project_dir, record.get("file"), verify=True)
        if path is None and record.get("origin") == "provided" and record.get("provided_path"):
            path = _project_image(project_dir, record["provided_path"])
        if path:
            candidates.append((variant, path))
    # A canonical same-name reference can also have a user-specified age in
    # its cast/state facts, without a numeric suffix in the image filename.
    ordinary = _facts(project_dir, profile["name"], None)
    ordinary_category = _stage_category(ordinary["variant"]) or _stage_category(ordinary["age"])
    if ordinary_category == category:
        reference, _ = resolve_reference(project_dir, profile["name"])
        if reference:
            path = _project_image(project_dir, reference)
            if path:
                candidates.append((ordinary["variant"], path))
    root = Path(project_dir).resolve()
    for folder in (root / "story_pages/charecters", root / "story_pages/characters"):
        if not folder.is_dir() or folder.is_symlink():
            continue
        for stem in _stems(profile["name"]):
            for path in folder.glob(stem + "_*"):
                match = re.fullmatch(re.escape(stem) + r"_(\d{1,2}|infant|young_child)", path.stem)
                if not match or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                variant = "age_" + match[1] if match[1].isdigit() else match[1]
                if variant != profile["variant"] and _stage_category(variant) == category:
                    image = _project_image(project_dir, path)
                    if image:
                        candidates.append((variant, image))
    if not candidates:
        return None
    def stage_number(variant):
        return int(variant[4:]) if variant.startswith("age_") else {"infant": 0, "young_child": 2}.get(variant, 10)
    target = stage_number(profile["variant"])
    variant, path = min(candidates, key=lambda candidate: (abs(stage_number(candidate[0]) - target), candidate[0], str(candidate[1])))
    return {"name": profile["name"], "variant": variant, "file": str(path.relative_to(root)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "path": str(path)}


def _prompt(profile, basis=None):
    continuity = ("Create a NEW reference at the specified life stage using the attached image of this same fictional character. "
                  "Preserve recognizable individual facial identity while following the requested age stage and natural proportions. "
                  "Do not copy the reference's age, body size, clothing, pose or composition. "
                  "A child must remain a child at the stated stage, with no adult styling.\n\n") if basis else ""
    composition = ("An infant reference shows one natural reclining full-body view and one matching close portrait, with natural infant proportions. "
                   "Do not pose an infant standing. ") if profile["variant"] == "infant" else (
                   "Single-person references show one full-length standing view and one matching head-and-shoulders view of the same person. ")
    return continuity + ("Create an ordinary, nonsexual photographic reference for a fictional story character or stated group. "
            "Everyone is fully clothed in modest ordinary clothes. Plain warm-grey studio background, natural skin texture, realistic anatomy, soft daylight. "
            + composition +
            "A group reference instead shows exactly the stated group together, with distinct visible faces. "
            "For infants or children, use natural age-appropriate proportions and ordinary family/school portrait styling, never adult styling. "
            "Use the established story locale to guide plausible creative regional casting and ordinary clothing, while preserving all supported individual appearance facts. "
            "A setting is not a claim about anyone's personal ethnicity. "
            "No story scene, intimate context, text, logos or watermark. Do not add a numeric story age if unspecified.\n\n" + profile["description"])


def ensure_for_page(project_dir, page, client, options, on_status=None, should_cancel=None, attempted=None):
    """Generate each required missing reference once, before a page is submitted."""
    attempted = attempted if attempted is not None else set()
    names = list(dict.fromkeys(ref.get("name") for ref in page.get("references", []) if isinstance(ref, dict) and manga.valid_name(ref.get("name"))))
    result = []
    with _generation_lock(project_dir):
        for name in names:
            if should_cancel and should_cancel():
                raise PipelineCancelledError("Stopped before the next character reference")
            with _lock(project_dir):
                profile = _describe(project_dir, name, page)
            identifier = profile["id"]
            _put(project_dir, profile)
            if on_status:
                on_status("describing_character", f"Saving the reference description for {name}…", current_character=name)
            if profile["status"] == "ready":
                path = _safe_file(project_dir, profile.get("file"), verify=True) if profile.get("file") else Path(profile.get("provided_path", ""))
                if not path or not _valid_image(path):
                    raise MCPError("An existing character reference is unreadable. Replace it before rendering this page.")
                result.append(_public(profile))
                continue
            if profile.get("error") and (profile["variant"] == "unresolved" or profile.get("role") == "school peer group"):
                raise MCPError(profile["error"])
            if identifier in attempted:
                raise MCPError("A required character reference already failed in this image batch. Start a new render job to retry it.")
            directory = _folder(project_dir, True) / "generated"
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                raise ValueError("Generated character storage must not be a symbolic link.")
            directory.mkdir(exist_ok=True)
            target = _destination(project_dir, profile["file"])
            # A prior process may have saved the canonical PNG before its registry update.
            if target.is_file() and not target.is_symlink() and _valid_image(target, png_only=True):
                profile.update(origin="generated", status="ready", error="", generated_at=profile.get("generated_at") or target.stat().st_mtime)
                _put(project_dir, profile)
                result.append(_public(profile))
                continue
            if target.exists():
                raise MCPError("A saved character reference is unreadable. Replace that file before trying again.")
            source = _safe_file(project_dir, profile.get("source_file"), verify=True)
            if source and _valid_image(source, png_only=True):
                _atomic(target, source.read_bytes())
                profile.update(origin="generated", status="ready", error="", generated_at=profile.get("generated_at") or time.time())
                _put(project_dir, profile)
                result.append(_public(profile))
                continue
            basis = _sibling_reference(project_dir, profile)
            prompt = _prompt(profile, basis)
            profile.update(origin="generated", status="generating", error="", prompt=prompt,
                           meta={"model": options.get("model", "gpt-image-2.6-flare"), "quality": options.get("quality", "high"),
                                 "tool": "edit_image" if basis else "generate_image", "started_at": time.time(),
                                 **({"basis": {key: value for key, value in basis.items() if key != "path"}} if basis else {})})
            _put(project_dir, profile)
            if should_cancel and should_cancel():
                raise PipelineCancelledError("Stopped before character image generation")
            attempted.add(identifier)
            if on_status:
                on_status("generating_character", f"Generating the missing reference for {name}…", current_character=name)
            try:
                response = client.call_tool(profile["meta"]["tool"], {"prompt": prompt, "model": profile["meta"]["model"], "quality": profile["meta"]["quality"],
                    "aspect": "2:3", "n": 1, "output_format": "png", "background": "opaque", "include_image_data": False,
                    "output_dir": str(directory), **({"images": [basis["path"]]} if basis else {})}, timeout=900)
                source, data, source_id = _output(response, directory)
                profile.update(source_file=str(source.relative_to(_folder(project_dir))), source_id=str(source_id or "")[:200])
                _put(project_dir, profile)
                if on_status:
                    on_status("saving_character", f"Saving the generated reference for {name}…", current_character=name)
                if not target.exists() and not target.is_symlink():
                    _atomic(target, data)
                elif target.is_symlink() or not _valid_image(target, png_only=True):
                    raise MCPError("The character reference destination already exists and could not be safely replaced.")
                profile.update(origin="generated", status="ready", error="", generated_at=time.time())
                _put(project_dir, profile)
                activity.record(f"Generated character reference saved: {name}", source="render", project=Path(project_dir).name,
                                details={"character": name, "profile_id": identifier, "file": profile["file"]})
                result.append(_public(profile))
            except PipelineCancelledError:
                raise
            except Exception as exc:
                profile.update(status="failed", error=activity.redact(exc)[:400] if isinstance(exc, MCPError) else "Character reference generation failed. Its saved description is kept for retry.")
                _put(project_dir, profile)
                if isinstance(exc, (MCPError, ValueError)):
                    raise
                raise MCPError(profile["error"]) from None
            if should_cancel and should_cancel():
                raise PipelineCancelledError("Stopped after saving the current character reference")
    return result


def image_path(project_dir, profile_id):
    if not isinstance(profile_id, str) or not _ID.fullmatch(profile_id):
        return None
    with _lock(project_dir):
        registry = _registry(project_dir)["characters"]
        profile = registry.get(profile_id)
        if not isinstance(profile, dict):
            profile = next((value for value in _all_profiles(project_dir) if value["id"] == profile_id), None)
        if not profile:
            # GET can expose a computed life-stage profile before a render has
            # saved it. Resolve its existing image without writing a registry.
            for name in _names(project_dir):
                stage = next((stage for stage in ("infant", "young_child", "child", "teen", "adult")
                              if _identifier(name, stage) == profile_id), None)
                if stage:
                    profile = _describe(project_dir, name, {"character_stages": {name: stage}})
                    break
        if not profile:
            return None
        path = _safe_file(project_dir, profile.get("file"), verify=True)
        if path:
            return str(path)
        if profile.get("origin") == "provided":
            variant = profile.get("variant", "")
            hint = ({"prompt": f"{profile['name']} age {variant[4:]}."} if variant.startswith("age_") else
                    {"character_stages": {profile["name"]: variant}} if variant in ("infant", "young_child", "child", "teen", "adult") else None)
            reference, _ = resolve_reference(project_dir, profile["name"], hint)
            if reference and _valid_image(reference):
                return str(Path(reference).resolve())
        return None
