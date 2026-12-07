"""Resolve render-only character attachments without changing story/cast facts."""
from pathlib import Path
import re
import unicodedata

from pipeline import manga

_REGISTRIES = {}
_AGE_SCENES = {}


def _registry(root):
    path = root / "story_pages" / "charecters" / "characters.json"
    try:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            return {}
        stat = path.stat()
        key = (str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in _REGISTRIES:
            if len(_REGISTRIES) > 32:
                _REGISTRIES.clear()
            value = manga._read_json(str(path), {})
            _REGISTRIES[key] = value.get("characters", {}) if isinstance(value, dict) else {}
        return _REGISTRIES[key] if isinstance(_REGISTRIES[key], dict) else {}
    except (OSError, ValueError):
        return {}


def _local_file(path, root):
    try:
        return path.resolve().is_relative_to(root.resolve()) and path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    except (OSError, ValueError):
        return False


def _stems(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    values = [slug, slug.replace("_", "-")]
    if slug.startswith("the_"):
        values += [slug[4:], slug[4:].replace("_", "-")]
    return list(dict.fromkeys(values))


def _variant_age(name, text):
    """Bind an age to this named subject, not another person nearby.

    Textual life stages stay typed; a college-age person is not asserted to be
    exactly eighteen. Reference selection can separately choose a compatible
    saved age bucket.
    """
    if not isinstance(name, str) or not name or not isinstance(text, str):
        return None
    text = text.replace("’", "'")
    name = name.replace("’", "'")
    subject = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
    number = r"(?:\d{1,2}|four|eighteen)"
    year_old = r"[ -]+years?[ -]+old"
    role = r"(?:(?:boy|girl|child|son|daughter|man|woman|person|father|mother)\s+)?"
    introduced = r"(?:(?:named|called)\s+)?"
    # Qualifiers must touch the named person grammatically. An arbitrary gap
    # would attach Sara's age in "John and Sara, age 4" to John as well.
    patterns = [
        subject + r"\s*[,(:]?\s*(?:age|aged)\s*:?\s*(" + number + r")\b",
        subject + r"\s+(?:is|was)\s+(?:now\s+)?(?:only\s+)?(" + number + r")" + year_old + r"\b",
        subject + r"\s*[,(:]\s*(" + number + r")" + year_old + r"\b",
        subject + r"'s\s+age\s+(?:is\s+|was\s+)?(" + number + r")\b",
    ]
    # In "four-year-old Asin's parents", the modifier belongs to Asin, not
    # the possessive group. A direct group age after the full name still works.
    if "'s " not in name:
        patterns.append(r"\b(" + number + r")" + year_old + r"\s+" + role + introduced + subject)
    explicit = set()
    for pattern in patterns:
        explicit.update({"four": "4", "eighteen": "18"}.get(value.casefold(), value)
                        for value in re.findall(pattern, text, re.I))
    if len(explicit) == 1:
        return next(iter(explicit))
    if len(explicit) > 1:
        return None
    found = set()
    for stage, words in (("infant", r"infant|newborn|baby"),
                         ("young_child", r"very\s+young\s+child|young\s+child|toddler"),
                         ("child", r"childhood|little|child|young\s+(?:boy|girl)"),
                         ("teen", r"teenage|teenaged|teenager|teen"),
                         ("adult", r"college[ -]age(?:d)?|adult|grown[ -]up")):
        marker = r"(?:" + words + r")"
        before = r"\b" + marker + r"\s+" + role + introduced + subject
        after = subject + r"(?:\s*[,(:]\s*|\s+(?:is|was)\s+)(?:now\s+)?(?:an?\s+)?" + marker + r"\b"
        if re.search(after, text, re.I) or "'s " not in name and re.search(before, text, re.I):
            found.add(stage)
    if "adult" in found and found - {"adult"}:
        return None
    return next((stage for stage in ("infant", "young_child", "child", "teen", "adult") if stage in found), None)


def page_age(project_dir, name, page=None):
    """Read only age evidence for this particular adapted scene, never its role/prose."""
    page = page or {}
    stages = page.get("character_stages", {})
    stage = stages.get(name) if isinstance(stages, dict) else None
    if isinstance(stage, str) and (stage in ("infant", "young_child", "child", "teen", "adult") or re.fullmatch(r"\d{1,2}", stage)):
        return stage
    age = _variant_age(name, page.get("prompt", ""))
    if age:
        return age
    chapter, scene = page.get("chapter"), page.get("scene")
    if type(chapter) is int and type(scene) is int and chapter > 0 and scene > 0:
        path = Path(project_dir) / "chapters" / f"chapter_{chapter:03d}.md"
        try:
            if path.is_file() and path.resolve().is_relative_to(Path(project_dir).resolve()):
                from pipeline.story_pages import _scenes
                stat = path.stat()
                key = (str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if key not in _AGE_SCENES:
                    if len(_AGE_SCENES) > 64:
                        _AGE_SCENES.clear()
                    _AGE_SCENES[key] = _scenes(path.read_text(encoding="utf-8"))
                scenes = _AGE_SCENES[key]
                if scene <= len(scenes):
                    return _variant_age(name, scenes[scene - 1])
        except (OSError, ValueError):
            pass
    return None


def resolve_reference(project_dir, name, page=None):
    root = Path(project_dir)
    registered = manga.reference_path(str(root), name)
    if registered and _local_file(Path(registered), root / "manga"):
        return Path(registered), ""
    stems = _stems(name)
    folders = [root / "story_pages" / "charecters", root / "story_pages" / "characters"]
    variants = {}
    for folder in folders:
        for stem in stems:
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                path = folder / (stem + ext)
                if _local_file(path, root):
                    return path, ""
        # Current project's Sara images are explicitly different ages. Do not
        # silently substitute the adult reference for a childhood scene.
        for age in ("4", "18", "infant", "young_child"):
            path = folder / (stems[0] + "_" + age + ".png")
            if _local_file(path, root):
                variants.setdefault("age_" + age if age.isdigit() else age, path)
    generated = {}
    for record in _registry(root).values():
        if not isinstance(record, dict) or record.get("name") != name or record.get("status") != "ready":
            continue
        file = record.get("file")
        if not isinstance(file, str):
            continue
        path = folders[0] / file
        if _local_file(path, folders[0]):
            generated[record.get("variant", "default")] = path
    choices = dict(generated, **variants)
    age = page_age(project_dir, name, page)
    desired = "age_" + age if age and age.isdigit() else age
    if desired and desired in choices:
        return choices[desired], ""
    if desired in ("child", "teen", "adult"):
        def compatible(variant):
            match = re.fullmatch(r"age_(\d{1,2})", variant)
            if not match:
                return False
            value = int(match[1])
            return value < 13 if desired == "child" else 13 <= value < 18 if desired == "teen" else value >= 18
        matching = [variant for variant in choices if compatible(variant)]
        if matching:
            selected = sorted(matching, key=lambda variant: (variant not in variants, int(variant[4:])))[0]
            return choices[selected], ""
    if "default" in choices and not variants and not (age and not age.isdigit()):
        return choices["default"], ""
    if not age and len(choices) == 1 and not variants:
        return next(iter(choices.values())), ""
    if choices:
        return None, f"{name} has age-specific references; specify the scene age or select a reference in the cast sheet."
    return None, ""


def prepare_page(project_dir, page):
    references, missing, warnings = [], [], []
    for ref in page.get("references") or []:
        name = ref.get("name", "")
        if not manga.valid_name(name) or name in [value["name"] for value in references] + missing:
            continue
        path, warning = resolve_reference(project_dir, name, page)
        if path is not None and len(references) < 16:
            references.append({"name": name, "image": len(references) + 1, "path": str(path.resolve())})
        else:
            missing.append(name)
            if warning:
                warnings.append(warning)
    if missing:
        warnings.append("Character references needed for " + ", ".join(missing) + "; missing designs are created before the page is rendered.")
    paragraphs = page["prompt"].split("\n\n")
    obsolete = ("Character references:", "Copy each character's face", "Match each character's visible identity")
    paragraphs = [paragraph for paragraph in paragraphs if not paragraph.startswith(obsolete)]
    instructions = ["Create a NEW photographic graphic novel page from the page specification below."]
    stages = page.get("character_stages", {})
    present = {ref.get("name") for ref in page.get("references", []) if isinstance(ref, dict)}
    labels = {"infant": "infant", "young_child": "very young child; exact age is not specified", "child": "child; exact age is not specified",
              "teen": "teenager; exact age is not specified", "adult": "adult; exact age is not specified"}
    if isinstance(stages, dict):
        known = [f"{name}: {labels.get(value, 'age ' + value)}" for name, value in stages.items()
                 if name in present and isinstance(value, str) and (value in labels or re.fullmatch(r"\d{1,2}", value))]
        if known:
            instructions.append("Source-supported life stages: " + "; ".join(known) + ". Preserve these stages; do not substitute another age variant.")
    if references:
        instructions += ["The supplied images are character IDENTITY REFERENCES, not an existing page to edit or reproduce.",
                         "Input image order: " + "; ".join(f"Image {ref['image']} = {ref['name']}" for ref in references) + ".",
                         "Match visible facial identity and distinctive features. Follow the page's stated age, framing, clothing, "
                         "actions and setting; do not copy reference costumes, poses or backgrounds."]
    instructions.append("Show only the non-explicit visible moments specified in the page. Preserve its panel order, "
                        "continuity and supplied lettering. Do not add hidden activity or additional story events.")
    return {"prompt": "\n\n".join(instructions + paragraphs), "references": references,
            "missing": missing, "warnings": list(dict.fromkeys(warnings))}
