"""Saved Combine & Polish versions: combined_original/combined_polished/story_analysis files.

``latest`` is the active version; archived or renamed versions carry a suffix.
Shared by the studio routes and the MCP server.
"""
from datetime import datetime
import os
import re

PREFIXES = ("combined_original", "combined_polished", "story_analysis")


def _part(suffix):
    if not isinstance(suffix, str) or not re.fullmatch(r"[\w-]{1,120}", suffix):
        raise ValueError("Invalid version suffix")
    return "" if suffix == "latest" else f"_{suffix}"


def label(suffix):
    if suffix == "latest":
        return "Latest (Active)"
    try:
        return datetime.fromtimestamp(int(suffix)).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OverflowError, OSError):
        return suffix.replace("_", " ")


def paths(project_dir, suffix):
    part = _part(suffix)
    return {prefix: os.path.join(project_dir, f"{prefix}{part}.md") for prefix in PREFIXES}


def list_versions(project_dir):
    if not os.path.exists(project_dir):
        return []
    versions = []
    for fname in os.listdir(project_dir):
        if not (fname.startswith("combined_polished") and fname.endswith(".md")):
            continue
        suffix = "latest" if fname == "combined_polished.md" else fname[len("combined_polished_"):-len(".md")]
        try:
            files = paths(project_dir, suffix)
        except ValueError:
            continue
        versions.append({
            "suffix": suffix,
            "label": label(suffix),
            "timestamp": os.path.getmtime(files["combined_polished"]),
            "original_chars": os.path.getsize(files["combined_original"]) if os.path.exists(files["combined_original"]) else 0,
            "revised_chars": os.path.getsize(files["combined_polished"]),
            "has_analysis": os.path.exists(files["story_analysis"]),
        })
    versions.sort(key=lambda x: x["timestamp"])
    return versions


def read_version(project_dir, suffix):
    files = paths(project_dir, suffix)
    if not os.path.exists(files["combined_polished"]):
        raise FileNotFoundError(f"Version {suffix} not found")
    with open(files["combined_polished"], encoding="utf-8") as f:
        revised = f.read()
    analysis = ""
    if os.path.exists(files["story_analysis"]):
        with open(files["story_analysis"], encoding="utf-8") as f:
            analysis = f.read()
    original_chars = os.path.getsize(files["combined_original"]) if os.path.exists(files["combined_original"]) else 0
    return {"suffix": suffix, "label": label(suffix), "analysis": analysis, "revised": revised,
            "original_chars": original_chars, "revised_chars": len(revised), "model": "Gemini Combined"}


def rename_version(project_dir, suffix, new_name):
    if not suffix or not new_name:
        raise ValueError("suffix and new_name are required")
    new_suffix = re.sub(r"[^\w\s-]", "", str(new_name)).strip()
    new_suffix = re.sub(r"[\s]+", "_", new_suffix)
    if not new_suffix:
        raise ValueError("Invalid new name")
    source, target = paths(project_dir, suffix), paths(project_dir, new_suffix)
    if not os.path.exists(source["combined_polished"]):
        raise FileNotFoundError(f"Version {suffix} not found")
    if os.path.exists(target["combined_polished"]) and new_suffix != suffix:
        raise FileExistsError(f"Version with name '{new_name}' already exists")
    for prefix in PREFIXES:
        if os.path.exists(source[prefix]):
            os.rename(source[prefix], target[prefix])
    return {"status": "ok", "new_suffix": new_suffix, "new_label": new_name}


def delete_version(project_dir, suffix):
    if not suffix:
        raise ValueError("suffix is required")
    deleted = False
    for path in paths(project_dir, suffix).values():
        if os.path.exists(path):
            os.remove(path)
            deleted = True
    return deleted


def delete_all(project_dir):
    deleted = False
    if os.path.exists(project_dir):
        for fname in os.listdir(project_dir):
            if any(fname.startswith(prefix) for prefix in PREFIXES) and fname.endswith(".md"):
                os.remove(os.path.join(project_dir, fname))
                deleted = True
    return deleted
