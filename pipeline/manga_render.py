"""Deterministic rendering of manga storyboards into image-tool prompts.

Two prompt families are produced from the same page script:
  * natural language (GPT Image / Gemini): full-page and per-panel prompts with
    attached-reference mapping and in-bubble dialogue;
  * tags (Stable Diffusion / ComfyUI): per-panel tag prompts with a negative prompt,
    reference files for IP-Adapter/PuLID-style identity, page layout boxes and a
    separate lettering script (SD cannot letter bubbles).
"""
import io
import json
import os
import re
import zipfile

from pipeline.image_prompts import MINOR_SAFETY, adult_content, depicts_minor

SAFETY_NEGATIVE = "nsfw, nudity, explicit, gore"
GORE_NEGATIVE = "gore"


def _page_rating(page, cast, style):
    """Whether this page may depict adult content, and whether a minor appears in it.

    Adult depiction follows the story genre, the same rule as the prose writer. A minor or an
    uncertain age anywhere on the page forces a strictly nonsexual depiction instead.
    """
    ages = [(cast.get(name) or {}).get("identity", {}).get("age_range", "") for name in _page_names(page)]
    panel_text = " ".join(" ".join(str(panel.get(k, "")) for k in ("description", "extras", "setting"))
                          + " ".join(str(c.get("action", "")) for c in panel.get("characters") or [])
                          for panel in page["panels"])
    return adult_content(style.get("genre", ""), panel_text), depicts_minor(*ages, age_field=True) or depicts_minor(panel_text)


_SIZE_WEIGHT = {"splash": 1.6, "large": 1.6, "medium": 1.0, "small": 0.75}
_FULL_ROW_WEIGHT = 1.3
_SHOT_TEXT = {"establishing": "establishing shot", "wide": "wide shot", "full": "full-body shot",
              "medium": "medium shot", "closeup": "close-up", "extreme_closeup": "extreme close-up"}
_SHOT_TAGS = {"establishing": "scenery, wide shot", "wide": "wide shot", "full": "full body",
              "medium": "upper body", "closeup": "close-up, portrait", "extreme_closeup": "extreme close-up"}
_ANGLE_TEXT = {"eye_level": "eye level", "high": "high angle", "low": "low angle", "overhead": "overhead view",
               "side": "side view", "behind": "view from behind", "dutch": "dutch angle", "pov": "point-of-view"}
_ANGLE_TAGS = {"eye_level": "", "high": "from above", "low": "from below", "overhead": "from above, overhead",
               "side": "from side", "behind": "from behind", "dutch": "dutch angle", "pov": "pov"}
_LINE_TEXT = {"speech": "Speech bubble", "thought": "Thought bubble", "narration": "Narration box", "sfx": "SFX lettering"}


def _phrases(*values):
    out = []
    for value in values:
        for part in re.split(r"[,;]", value or ""):
            part = part.strip().strip(".").lower()
            if part and part not in out:
                out.append(part)
    return out


def flatten(storyboard):
    """Number pages across the chapter and attach each scene's wardrobe."""
    pages = []
    for scene in storyboard.get("scenes") or []:
        for page in scene.get("pages") or []:
            pages.append(dict(page, number=len(pages) + 1, scene=scene.get("index", 0),
                              wardrobe=scene.get("wardrobe") or {}))
    return pages


def layout(panels, reading="rtl"):
    """Panel boxes as page fractions (x, y, w, h) plus plain-language positions."""
    if len(panels) == 1:
        rows = [[0]]
    else:
        rows, current = [], []
        for i, panel in enumerate(panels):
            size = panel.get("size", "medium")
            if size in ("splash", "large"):
                # A lone panel beside a large one, instead of a thin full-width strip of its own.
                if size == "large" and len(current) == 1:
                    rows.append(current + [i])
                    current = []
                    continue
                if current:
                    rows.append(current)
                    current = []
                rows.append([i])
                continue
            current.append(i)
            limit = 3 if all(panels[j].get("size") == "small" for j in current) else 2
            if len(current) >= limit:
                rows.append(current)
                current = []
        if current:
            if len(current) == 1 and rows and len(rows[-1]) == 1 and panels[rows[-1][0]].get("size") == "large":
                rows[-1].append(current[0])
            else:
                rows.append(current)
    # Full-width rows get extra height so they stay near 2:1 instead of thin 3:1 strips.
    heights = [max(max(_SIZE_WEIGHT.get(panels[i].get("size"), 1.0) for i in row), _FULL_ROW_WEIGHT if len(row) == 1 else 0)
               for row in rows]
    total = sum(heights)
    boxes = [None] * len(panels)
    y = 0.0
    for t, (row, height) in enumerate(zip(rows, heights)):
        h = height / total
        weights = [_SIZE_WEIGHT.get(panels[i].get("size"), 1.0) for i in row]
        x = 0.0
        for k, (i, weight) in enumerate(zip(row, weights)):
            w = weight / sum(weights)
            left = 1 - x - w if reading == "rtl" else x
            if len(row) == 1:
                horizontal = "full width"
            elif k == 0:
                horizontal = "right" if reading == "rtl" else "left"
            elif k == len(row) - 1:
                horizontal = "left" if reading == "rtl" else "right"
            else:
                horizontal = "middle"
            vertical = "top" if t == 0 else "bottom" if t == len(rows) - 1 else "middle"
            boxes[i] = {"panel": i + 1, "tier": t + 1, "x": round(left, 3), "y": round(y, 3),
                        "w": round(w, 3), "h": round(h, 3),
                        "position": "full page" if len(panels) == 1 else f"{vertical} tier, {horizontal}"}
            x += w
        y += h
    return {"tiers": len(rows), "boxes": boxes}


def _identity_text(entry):
    identity = entry.get("identity") or {}
    parts = [identity.get(k, "") for k in ("age_range", "gender", "face", "hair", "eyes", "skin", "build", "height", "distinctive_marks")]
    parts.append(entry.get("notes", ""))
    return ", ".join(p for p in parts if p)


def _identity_tags(entry):
    if entry.get("identity_tags"):
        return list(entry["identity_tags"])
    identity = entry.get("identity") or {}
    eyes = identity.get("eyes", "")
    skin = identity.get("skin", "")
    return _phrases(identity.get("hair", ""), eyes + ("" if not eyes or "eye" in eyes.lower() else " eyes"),
                    skin + ("" if not skin or "skin" in skin.lower() else " skin"), identity.get("build", ""),
                    identity.get("distinctive_marks", ""))


def _gender(entry):
    text = (entry.get("identity") or {}).get("gender", "").lower()
    if re.search(r"\b(female|woman|girl|feminine)\b", text):
        return "girl"
    if re.search(r"\b(male|man|boy|masculine)\b", text):
        return "boy"
    return "other"


def _references(names, cast):
    refs, n = [], 0
    for name in names:
        file = (cast.get(name) or {}).get("reference") or ""
        n += bool(file)
        refs.append({"image": n if file else None, "name": name, "file": file, "has_reference": bool(file)})
    return refs


def _reference_block(refs, cast):
    attached = [r for r in refs if r["has_reference"]]
    lines = []
    if attached:
        lines.append("Character references: " + "; ".join(f"Image {r['image']} = {r['name']}" for r in attached) + ".")
        lines.append("Copy each character's face, hair colour, eye colour, skin tone, body build and distinctive "
                     "features exactly from their reference image, keeping their hairstyle unless a panel describes "
                     "otherwise. Do not copy clothing, pose or background from the references; dress and pose them "
                     "as described below.")
    notes = [f"{r['name']}: {_identity_text(cast.get(r['name']) or {})}" for r in refs if _identity_text(cast.get(r["name"]) or {})]
    if notes:
        lines.append(("Identity notes (the reference image wins if they disagree): " if attached else "Identity notes: ")
                     + "; ".join(notes) + ".")
    missing = [r["name"] for r in refs if not r["has_reference"]]
    if missing:
        lines.append("Keep " + ", ".join(missing) + " visually consistent across panels.")
    return lines


def _colour(style):
    return ("black-and-white manga with screentone shading and clean ink line art"
            if style["color"] == "bw" else "full-color manga with clean ink line art")


def _panel_body(panel, wardrobe):
    parts = [panel["description"].rstrip(".") + "."]
    if panel.get("setting"):
        parts.append(f"Setting: {panel['setting']}.")
    if panel.get("lighting"):
        parts.append(f"Lighting: {panel['lighting']}.")
    for char in panel.get("characters") or []:
        outfit = char.get("outfit") or wardrobe.get(char["name"], "")
        details = [f"wearing {outfit}" if outfit else "", char.get("expression", ""), char.get("pose", ""), char.get("action", "")]
        details = [d for d in details if d]
        if details:
            parts.append(f"{char['name']}: " + "; ".join(details) + ".")
    if panel.get("extras"):
        parts.append(f"Background figures: {panel['extras']}.")
    return " ".join(parts)


def _dialogue_text(panel):
    lines = []
    for line in panel.get("dialogue") or []:
        source = f" from {line['speaker']}" if line.get("speaker") and line["type"] in ("speech", "thought") else ""
        lines.append(f'{_LINE_TEXT[line["type"]]}{source}: "{line["text"]}"')
    return " ".join(lines)


def _page_names(page):
    names = []
    for panel in page["panels"]:
        for char in panel.get("characters") or []:
            if char["name"] not in names:
                names.append(char["name"])
    return names


def _closing(adult, minor, lettering=""):
    if minor:
        return (lettering + " " + MINOR_SAFETY).strip()
    if adult:
        return (lettering + " Depict the panel exactly as described, including nudity or sexual content.").strip()
    return (lettering + " Keep the image non-explicit.").strip()


def natural_page(page, cast, style, plan=None):
    plan = plan or layout(page["panels"], style["reading"])
    direction = ("right-to-left; panel 1 is at the top right" if style["reading"] == "rtl"
                 else "left-to-right; panel 1 is at the top left")
    lines = [f"Create one complete manga page, portrait {style['aspect']} aspect ratio, {_colour(style)}. "
             f"Art style: {style['art_style']}. Reading order {direction}."]
    lines += _reference_block(_references(_page_names(page), cast), cast)
    lines.append(f"Layout: {len(page['panels'])} panels in {plan['tiers']} tiers with clear borders and gutters.")
    for i, panel in enumerate(page["panels"]):
        box = plan["boxes"][i]
        header = (f"Panel {i + 1} ({box['position']}, {panel['size']}, {_SHOT_TEXT[panel['shot']]}, "
                  f"{_ANGLE_TEXT[panel['angle']]})")
        dialogue = _dialogue_text(panel)
        lines.append(f"{header}: {_panel_body(panel, page.get('wardrobe') or {})}" + (f" {dialogue}" if dialogue else ""))
    if page.get("page_turn_hook"):
        lines.append(f"The last panel should build anticipation for the page turn: {page['page_turn_hook']}.")
    lines.append(_closing(*_page_rating(page, cast, style), "Lettering in English, legible, inside the bubbles."))
    return "\n".join(lines)


def natural_panel(panel, page, cast, style):
    lines = [f"Single manga panel, {_SHOT_TEXT[panel['shot']]}, {_ANGLE_TEXT[panel['angle']]}, {_colour(style)}. "
             f"Art style: {style['art_style']}."]
    lines += _reference_block(_references([c["name"] for c in panel.get("characters") or []], cast), cast)
    lines.append(_panel_body(panel, page.get("wardrobe") or {}))
    dialogue = _dialogue_text(panel)
    if dialogue:
        lines.append(dialogue + " Letter it legibly in English.")
    lines.append(_closing(*_page_rating(page, cast, style)))
    return "\n".join(lines)


def panel_tags(panel, page, cast, style, bubbles=True):
    """Shared tag list plus one tag group per character (LoRA trigger first)."""
    chars = panel.get("characters") or []
    counts = {}
    for char in chars:
        g = _gender(cast.get(char["name"]) or {})
        counts[g] = counts.get(g, 0) + 1
    tags = _phrases(style["style_tags"])
    tags += ["monochrome", "greyscale", "screentone"] if style["color"] == "bw" else ["full color"]
    for g, n in sorted(counts.items()):
        if g != "other":
            tags.append(f"{n}{g}" + ("s" if n > 1 else ""))
    if len(chars) == 1 and not panel.get("extras"):
        tags.append("solo")
    if not chars and not panel.get("extras"):
        tags.append("no humans")
    tags += _phrases(_SHOT_TAGS[panel["shot"]], _ANGLE_TAGS[panel["angle"]])
    wardrobe = page.get("wardrobe") or {}
    groups = []
    for char in chars:
        entry = cast.get(char["name"]) or {}
        trigger = (entry.get("lora") or {}).get("trigger", "")
        group = ", ".join(_phrases(trigger, ", ".join(_identity_tags(entry)), char.get("outfit") or wardrobe.get(char["name"], ""),
                                   char.get("expression", ""), char.get("pose", ""), char.get("action", "")))
        if group:
            groups.append(group)
    tags += _phrases(panel.get("setting", ""), panel.get("lighting", ""))
    if bubbles and any(line["type"] in ("speech", "thought") for line in panel.get("dialogue") or []):
        tags += ["speech bubble", "blank speech bubble"]
    return list(dict.fromkeys(tags)), groups


def tags_panel(panel, page, cast, style):
    chars = panel.get("characters") or []
    tags, groups = panel_tags(panel, page, cast, style)
    positive = ", ".join(tags)
    if groups:
        positive += " BREAK " + " BREAK ".join(groups)
    refs = [r for r in _references([c["name"] for c in chars], cast) if r["has_reference"]]
    adult, minor = _page_rating(page, cast, style)
    negative = ", ".join(dict.fromkeys(_phrases(style["negative"], GORE_NEGATIVE if adult and not minor else SAFETY_NEGATIVE)))
    return {"positive": positive, "negative": negative,
            "references": [{"name": r["name"], "file": r["file"]} for r in refs]}


def lettering(page):
    lines = []
    for i, panel in enumerate(page["panels"]):
        for line in panel.get("dialogue") or []:
            who = line.get("speaker") or ("Narration" if line["type"] == "narration" else "SFX" if line["type"] == "sfx" else "Unknown")
            lines.append(f"Panel {i + 1} [{line['type']}] {who}: {line['text']}")
    return "\n".join(lines)


def render(storyboard, cast, style):
    pages = []
    warnings = []
    for scene in storyboard.get("scenes") or []:
        warnings += scene.get("warnings") or []
    for page in flatten(storyboard):
        plan = layout(page["panels"], style["reading"])
        refs = _references(_page_names(page), cast)
        warnings += [f"{r['name']} has no reference image; appearance may drift." for r in refs if not r["has_reference"]]
        pages.append({
            "number": page["number"],
            "scene": page["scene"],
            "page_turn_hook": page.get("page_turn_hook", ""),
            "layout": plan,
            "references": refs,
            "natural": natural_page(page, cast, style, plan),
            "lettering": lettering(page),
            "panels": [dict(panel, index=i + 1, natural=natural_panel(panel, page, cast, style),
                            tags=tags_panel(panel, page, cast, style))
                       for i, panel in enumerate(page["panels"])],
        })
    return {"pages": pages, "warnings": list(dict.fromkeys(warnings))}


def export_text(rendered, fmt, unit):
    blocks = []
    for page in rendered["pages"]:
        if fmt == "natural" and unit == "page":
            refs = ", ".join(f"Image {r['image']}: {r['file']}" for r in page["references"] if r["has_reference"])
            blocks.append(f"=== Page {page['number']} ===\n" + (f"Attach: {refs}\n" if refs else "") + page["natural"])
            continue
        if fmt == "tags" and unit == "page":
            blocks.append(f"=== Page {page['number']} layout ===\n" + json.dumps(page["layout"], indent=2)
                          + (f"\nLettering:\n{page['lettering']}" if page["lettering"] else ""))
        for panel in page["panels"]:
            head = f"=== Page {page['number']} · Panel {panel['index']} ==="
            if fmt == "natural":
                blocks.append(f"{head}\n{panel['natural']}")
            else:
                refs = ", ".join(f"{r['name']}: {r['file']}" for r in panel["tags"]["references"])
                blocks.append(f"{head}\n{panel['tags']['positive']}\nNegative prompt: {panel['tags']['negative']}"
                              + (f"\nIdentity references: {refs}" if refs else ""))
    return "\n\n".join(blocks) + "\n"


def export_zip(rendered, storyboard, manga_dir, extra_files=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in (extra_files or {}).items():
            archive.writestr(name, content)
        for fmt in ("natural", "tags"):
            for unit in ("page", "panel"):
                archive.writestr(f"prompts_{fmt}_{unit}s.txt", export_text(rendered, fmt, unit))
        archive.writestr("layout.json", json.dumps([{"page": p["number"], **p["layout"]} for p in rendered["pages"]], indent=2))
        archive.writestr("lettering.txt", "\n\n".join(f"=== Page {p['number']} ===\n{p['lettering']}" for p in rendered["pages"]) + "\n")
        archive.writestr("storyboard.json", json.dumps(storyboard, ensure_ascii=False, indent=2))
        added = set()
        for page in rendered["pages"]:
            for ref in page["references"]:
                path = os.path.join(manga_dir, ref["file"]) if ref["has_reference"] else ""
                if path and ref["file"] not in added and os.path.isfile(path):
                    archive.write(path, ref["file"])
                    added.add(ref["file"])
    return buffer.getvalue()
