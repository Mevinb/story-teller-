"""Shell-safe persistence for the project ``.env`` file.

The file is read by python-dotenv (``config.py``) *and* sourced by bash
(``scripts/run_llama_server.sh`` uses ``set -a; source .env``). Every value
written here must therefore parse identically in both.
"""
import os
import re
import tempfile

from dotenv import dotenv_values

_BARE_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:,@%+=-]*$")
_KEY_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def setting_to_env(value) -> str:
    """Raw string form used for ``os.environ`` (no quoting)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return "" if value is None else str(value)


def format_env_value(value) -> str:
    """Quote ``value`` so bash ``source`` and python-dotenv read the same text."""
    text = setting_to_env(value)
    if "\n" in text or "\r" in text:
        raise ValueError("Settings values cannot contain line breaks.")
    if _BARE_VALUE_RE.match(text):
        return text
    if "'" not in text and "\\" not in text:
        return f"'{text}'"
    if "$" in text or "`" in text:
        raise ValueError("Settings values cannot combine quotes/backslashes with '$' or '`'.")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def read_env_values(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    return {k: (v or "") for k, v in dotenv_values(path, interpolate=False).items()}


def write_env_values(path: str, updates: dict) -> None:
    """Update keys in place, append missing ones, and replace the file atomically."""
    formatted = {key: format_env_value(value) for key, value in updates.items()}
    lines = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()

    out, seen = [], set()
    for raw in lines:
        match = _KEY_LINE_RE.match(raw)
        if match and not raw.lstrip().startswith("#") and match.group(1) in formatted:
            key = match.group(1)
            out.append(f"{key}={formatted[key]}\n")
            seen.add(key)
            continue
        out.append(raw if raw.endswith("\n") else raw + "\n")

    missing = [key for key in formatted if key not in seen]
    if missing:
        if out and out[-1].strip():
            out.append("\n")
        out.append("# Story Teller UI settings\n")
        out.extend(f"{key}={formatted[key]}\n" for key in missing)

    # This file holds API keys: write privately and replace atomically so a
    # crash can never leave a truncated or world-readable .env behind.
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(out)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
