"""Reference-aware page images through the configured image-generation MCP.

Each requested page is dispatched at most once. Successful files are immutable
versions; a failed replacement retains the prior image. Inputs and progress are
saved independently from source chapters and storyboard caches.
"""
from contextlib import ExitStack
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from urllib.parse import quote
import uuid

from PIL import Image

import activity
from pipeline import manga, story_pages, manga_library
from pipeline.image_mcp import ImageMCPClient, MCPError, connection_status
from pipeline.story_page_refs import prepare_page
from pipeline.errors import PipelineCancelledError

DEFAULTS = {"model": "gpt-image-2.6-flare", "quality": "high"}
_DEFAULT_CLIENT_FACTORY = ImageMCPClient
_LOCK = threading.RLock()
_RUNNING = {}
_REF_HASHES = {}
_FILE = re.compile(r"renders/page_(\d{4,})_([0-9a-f]{64})_([0-9a-f]{12})\.png")
_NEW_PAGE = ("Create a NEW complete photographic story page from the instructions below. "
             "Attached images, when present, are character identity references only; "
             "do not recreate, edit or extend a reference photograph.\n\n")


class ImageInputError(ValueError):
    """A safe-to-display input/output validation error, without provider payloads."""


def _project(project_dir):
    return str(Path(project_dir).resolve())


def _base(project_dir, create=False):
    current = Path(_project(project_dir))
    for part in ("story_pages", "images"):
        current /= part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise ImageInputError("Page-image storage must use local directories, not symbolic links or files.")
        if create:
            current.mkdir(exist_ok=True)
    return current


def _folder(base, name):
    path = base / name
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ImageInputError("Page-image storage contains an unsafe directory.")
    path.mkdir(exist_ok=True)
    return path


def _read(project_dir):
    path = _base(project_dir) / "run.json"
    if path.is_symlink():
        raise ImageInputError("Page-image run state must not be a symbolic link.")
    return manga._read_json(str(path), {"status": "idle", "settings": dict(DEFAULTS), "renders": {},
                                       "pages_total": 0, "pages_done": 0, "pages_failed": 0,
                                       "message": "Choose pages to render with the image-generation MCP.", "error": ""})


def _options(value=None, previous=None):
    if value is not None and not isinstance(value, dict):
        raise ValueError("Image settings must be an object.")
    if value and set(value) - set(DEFAULTS):
        raise ValueError("Image settings may contain only model and quality.")
    result = dict(DEFAULTS, **{key: item for key, item in (previous or {}).items() if key in DEFAULTS})
    result.update(value or {})
    if not isinstance(result["model"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,159}", result["model"]):
        raise ValueError("Choose a valid image model identifier.")
    if result["quality"] not in ("low", "medium", "high"):
        raise ValueError("Image quality must be low, medium or high.")
    return result


def _connection():
    try:
        result = connection_status()
        return {"configured": bool(result.get("configured")), "label": activity.redact(result.get("label", "Image MCP"))[:100],
                "message": activity.redact(result.get("message", ""))[:300]}
    except Exception:
        return {"configured": False, "label": "Image MCP", "message": "The image-generation MCP connection is not configured."}


def _save(project_dir, state, **changes):
    with _LOCK:
        state.update(changes, updated_at=time.time())
        event = _RUNNING.get(project_dir)
        if event and event.is_set() and state.get("status") == "running":
            state["status"] = "stopping"
        manga._write_json(str(_base(project_dir, True) / "run.json"), state)
    activity.progress(state.get("message", "Rendering page images"), status=state.get("status"),
                      details={key: state[key] for key in ("current_page", "pages_total", "pages_done", "pages_failed") if key in state})


def _ref_digest(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if not path.is_file():
        raise ImageInputError("A character reference is not a readable image file.")
    key = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    digest = _REF_HASHES.get(key)
    if digest is None:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
        if len(_REF_HASHES) > 1024:
            _REF_HASHES.clear()
        _REF_HASHES[key] = digest
    return str(path), digest


def _input(project_dir, page, options, aspect):
    prepared = prepare_page(project_dir, page)
    prompt = prepared.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(_NEW_PAGE + prompt) > 32000:
        raise ImageInputError("This page needs a nonempty image prompt shorter than the image service limit.")
    references = []
    for entry in prepared.get("references", []):
        if not isinstance(entry, dict) or type(entry.get("image")) is not int or entry["image"] < 1:
            raise ImageInputError("The page's character reference mapping is invalid.")
        path, digest = _ref_digest(entry.get("path", ""))
        references.append({"name": str(entry.get("name", "")), "image": entry["image"], "path": path, "sha256": digest})
    references.sort(key=lambda ref: ref["image"])
    if [ref["image"] for ref in references] != list(range(1, len(references) + 1)) or len(references) > 16:
        raise ImageInputError("The page needs a valid mapping of at most sixteen character references.")
    missing = [str(name) for name in prepared.get("missing", [])]
    snapshot = {"prompt": _NEW_PAGE + prompt, "references": references, "missing": missing,
                "options": dict(options, aspect=aspect, output_format="png", background="opaque", n=1)}
    hashed = dict(snapshot, references=[{key: ref[key] for key in ("name", "image", "sha256")} for ref in references])
    fingerprint = hashlib.sha256(json.dumps(hashed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    warnings = [activity.redact(warning)[:300] for warning in prepared.get("warnings", [])]
    return snapshot, fingerprint, warnings


def _atomic_bytes(path, data):
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _snapshot_references(base, snapshot):
    directory = _folder(base, "inputs")
    paths = []
    for ref in snapshot["references"]:
        data = Path(ref["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ImageInputError("A character reference changed while its image request was being prepared. Start this page again.")
        try:
            with Image.open(io.BytesIO(data)) as image:
                kind = image.format
                image.verify()
            suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[kind]
        except Exception as exc:
            raise ImageInputError("A character reference could not be read as a supported image.") from exc
        path = directory / (ref["sha256"] + suffix)
        if path.is_symlink():
            raise ImageInputError("A saved reference snapshot is an unsafe symbolic link.")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
            _atomic_bytes(path, data)
        ref["snapshot_path"] = str(path)
        paths.append(str(path))
    return paths


def _canonical(base, record, number, verify=False):
    value = record.get("file", "")
    match = _FILE.fullmatch(value) if isinstance(value, str) else None
    if not match or int(match[1]) != number:
        return None
    path = base / value
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    try:
        if not path.resolve().is_relative_to(base.resolve()):
            return None
        if verify:
            with Image.open(path) as image:
                if image.format != "PNG":
                    return None
                image.verify()
    except Exception:
        return None
    return path


def status(project_dir):
    from pipeline import story_page_characters
    project_dir = _project(project_dir)
    with _LOCK:
        state = _read(project_dir)
        running = project_dir in _RUNNING
    if state.get("status") in ("running", "stopping") and not running:
        state = dict(state, status="stopped", message="Rendering was interrupted. Existing images are kept; start again to continue.")
    source = story_pages.payload(project_dir)
    options = _options(previous=state.get("settings"))
    aspect = source.get("settings", {}).get("aspect", "2:3")
    records = state.get("renders") if isinstance(state.get("renders"), dict) else {}
    renders, warnings = [], list(state.get("warnings") or [])
    base = _base(project_dir)
    for page in source.get("pages", []):
        number = page["number"]
        record = dict(records.get(str(number)) or {"number": number, "status": "queued", "error": ""})
        path = _canonical(base, record, number)
        try:
            snapshot, fingerprint, notes = _input(project_dir, page, options, aspect)
            record["missing_references"] = snapshot["missing"]
            warnings.extend(notes)
            if record.get("status") == "ready" and (not path or record.get("fingerprint") != fingerprint or source.get("stale")):
                record["status"] = "stale"
        except Exception:
            if record.get("status") == "ready":
                record["status"] = "stale"
            warnings.append(f"Page {number}: its current character references could not be prepared.")
        if not running and record.get("status") == "rendering":
            record.update(status="failed", error="Interrupted before the image result was saved. Start this page again to render it.")
        if path:
            record["url"] = f"/api/project/{quote(Path(project_dir).name, safe='')}/page-prompts/images/{number}"
        else:
            record.pop("url", None)
            record.pop("file", None)
        renders.append({key: value for key, value in record.items() if key != "input"})
    try:
        characters = story_page_characters.list_characters(project_dir, source.get("pages", []))
        for character in characters:
            if story_page_characters.image_path(project_dir, character["id"]):
                character["url"] = (f"/api/project/{quote(Path(project_dir).name, safe='')}/page-prompts/characters/"
                                    f"{quote(character['id'], safe='')}/image")
    except (OSError, ValueError):
        characters = []
        warnings.append("Saved character descriptions could not be read.")
    return {key: state[key] for key in ("status", "phase", "message", "error", "current_page", "current_character", "pages_total", "pages_done", "pages_failed", "updated_at") if key in state} | {
        "settings": options, "connection": _connection(), "renders": renders, "characters": characters,
        "warnings": list(dict.fromkeys(warnings))}


def start(project_dir, pages=None, options=None, force=False, finished=None, client_factory=ImageMCPClient):
    project_dir = _project(project_dir)
    if client_factory is _DEFAULT_CLIENT_FACTORY:
        client_factory = ImageMCPClient
    if not isinstance(force, bool):
        raise ValueError("force must be true or false.")
    with _LOCK:
        if project_dir in _RUNNING:
            raise ValueError("Page-image rendering is already running for this project.")
        source = story_pages.payload(project_dir)
        if source.get("stale"):
            raise ValueError("Update the page prompts before rendering images; the story or cast has changed.")
        available = {page["number"]: page for page in source.get("pages", [])}
        if not available:
            raise ValueError("Generate page prompts before rendering images.")
        numbers = list(available) if pages is None else pages
        if not isinstance(numbers, list) or not numbers or any(type(number) is not int or number < 1 or number not in available for number in numbers):
            raise ValueError("Choose a nonempty list of available positive page numbers.")
        if len(set(numbers)) != len(numbers):
            raise ValueError("Each page may be requested only once per image batch.")
        previous = _read(project_dir)
        settings = _options(options, previous.get("settings"))
        aspect = source.get("settings", {}).get("aspect", "2:3")
        if not isinstance(aspect, str) or not re.fullmatch(r"[1-9]\d?:[1-9]\d?", aspect):
            raise ValueError("Choose a valid saved page aspect ratio.")
        width, height = map(int, aspect.split(":"))
        if not 1 / 3 <= width / height <= 3:
            raise ValueError("Image pages need an aspect ratio between 1:3 and 3:1.")
        records = previous.get("renders") if isinstance(previous.get("renders"), dict) else {}
        records = {key: dict(value) for key, value in records.items()}
        for number in numbers:
            records[str(number)] = dict(records.get(str(number)) or {}, number=number, status="queued", error="")
        state = {"status": "running", "settings": settings, "aspect": aspect, "renders": records,
                 "requested_pages": list(numbers), "pages_total": len(numbers), "pages_done": 0, "pages_failed": 0,
                 "message": "Preparing page images…", "error": "", "warnings": [], "started_at": time.time()}
        event = threading.Event()
        _RUNNING[project_dir] = event
        try:
            _save(project_dir, state)
            threading.Thread(target=_run, args=(project_dir, [available[number] for number in numbers], state, event, force, client_factory, finished),
                             daemon=True, name="page-images").start()
        except Exception:
            _RUNNING.pop(project_dir, None)
            raise
    return status(project_dir)


def stop(project_dir):
    project_dir = _project(project_dir)
    with _LOCK:
        event = _RUNNING.get(project_dir)
        if event:
            event.set()
            state = _read(project_dir)
            _save(project_dir, state, status="stopping", message="Stopping after the current page image is saved…")
    return status(project_dir)


def _result_png(result, output_dir):
    if not isinstance(result, dict) or result.get("errors"):
        raise ImageInputError("The image-generation MCP returned an error for this page.")
    images = result.get("images")
    if not isinstance(images, list) or not images or not isinstance(images[0], dict):
        raise ImageInputError("The image-generation MCP did not return an image file.")
    value = images[0].get("path")
    if not isinstance(value, str) or not value:
        raise ImageInputError("The image-generation MCP did not return an image path.")
    path = Path(value)
    if not path.is_absolute():
        path = output_dir / path
    try:
        relative = path.relative_to(output_dir)
        current = output_dir
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ImageInputError("The image service returned an unsafe symbolic-link output.")
        if not path.resolve(strict=True).is_relative_to(output_dir.resolve()):
            raise ImageInputError("The image service returned a file outside its requested output directory.")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                raise ImageInputError("The image service returned a non-PNG file.")
            image.verify()
    except ImageInputError:
        raise
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageInputError("The image service returned an unreadable PNG or an invalid output path.") from exc
    return data


@activity.tracked("render", "Page image generation", directory=True)
def _run(project_dir, pages, state, event, force, client_factory, finished):
    from pipeline import story_page_characters
    fatal_error = False
    try:
        base = _base(project_dir, True)
        renders = _folder(base, "renders")
        output_dir = _folder(base, "mcp")
        client = None
        attempted_characters = set()
        story_page_characters.save_descriptions(project_dir, pages)

        def character_status(phase, message, **details):
            _save(project_dir, state, phase=phase, message=message, **details)

        with ExitStack() as stack:
            for page in pages:
                if event.is_set():
                    break
                number = page["number"]
                record = state["renders"][str(number)]
                _save(project_dir, state, current_page=number, phase="preparing_page", current_character=None,
                      mcp_progress=0, mcp_total=0, message=f"Preparing page {number}…")
                try:
                    snapshot, fingerprint, warnings = _input(project_dir, page, state["settings"], state["aspect"])
                    record["missing_references"] = snapshot["missing"]
                    if not snapshot["missing"] and not force and record.get("fingerprint") == fingerprint and _canonical(base, record, number, verify=True):
                        record.update(status="ready", error="", updated_at=time.time())
                        state["pages_done"] += 1
                        _save(project_dir, state, message=f"Page {number} already has a current image.")
                        manga_library.publish_generated(project_dir)
                        continue
                    if snapshot["missing"]:
                        record["status"] = "rendering"
                        _save(project_dir, state, phase="preparing_characters", message=f"Preparing character references for page {number}…")
                        if client is None:
                            client = stack.enter_context(client_factory())
                        story_page_characters.ensure_for_page(project_dir, page, client, state["settings"],
                                                              on_status=character_status, should_cancel=event.is_set,
                                                              attempted=attempted_characters)
                        if event.is_set():
                            raise PipelineCancelledError("Stopped after saving the current character reference")
                        snapshot, fingerprint, warnings = _input(project_dir, page, state["settings"], state["aspect"])
                        if snapshot["missing"]:
                            raise ImageInputError("Character references could not be resolved for " + ", ".join(snapshot["missing"]) + ". Check their descriptions or age variants.")
                        record["missing_references"] = []
                    state["warnings"] = list(dict.fromkeys(state["warnings"] + warnings))
                    profiles = [story_page_characters.describe(project_dir, ref["name"], page) for ref in snapshot["references"]]
                    record["generated_references"] = [profile.get("label") or profile["name"] for profile in profiles if profile.get("origin") == "generated"]
                    references = _snapshot_references(base, snapshot)
                    inputs = _folder(base, "inputs")
                    manga._write_json(str(inputs / f"page_{number:04d}_{fingerprint}.json"), dict(snapshot, page=number, fingerprint=fingerprint))
                    record.update(status="rendering", requested_fingerprint=fingerprint, updated_at=time.time())
                    _save(project_dir, state, phase="rendering_page", current_character=None, message=f"Rendering page {number} with {state['settings']['model']}…")
                    if client is None:
                        client = stack.enter_context(client_factory())
                    last_progress = [0.0]

                    def on_progress(params):
                        if time.monotonic() - last_progress[0] < 1:
                            return
                        last_progress[0] = time.monotonic()
                        values = {}
                        for key in ("progress", "total"):
                            value = params.get(key) if isinstance(params, dict) else None
                            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                                values["mcp_" + key] = value
                        _save(project_dir, state, message=f"Rendering page {number} with {state['settings']['model']}…", **values)

                    args = {"prompt": snapshot["prompt"], "model": state["settings"]["model"], "quality": state["settings"]["quality"],
                            "aspect": state["aspect"], "output_format": "png", "background": "opaque", "output_dir": str(output_dir),
                            "n": 1, "include_image_data": False}
                    if references:
                        args["images"] = references
                    result = client.call_tool("edit_image" if references else "generate_image", args, on_progress=on_progress, timeout=900)
                    data = _result_png(result, output_dir)
                    name = f"page_{number:04d}_{fingerprint}_{uuid.uuid4().hex[:12]}.png"
                    _atomic_bytes(renders / name, data)
                    record.update(status="ready", file="renders/" + name, fingerprint=fingerprint, error="", updated_at=time.time())
                    state["pages_done"] += 1
                    _save(project_dir, state, message=f"Page {number} image saved.")
                    manga_library.publish_generated(project_dir)
                except PipelineCancelledError:
                    record.update(status="queued", error="")
                    break
                except Exception as exc:
                    record.update(status="failed", error=str(exc) if isinstance(exc, ImageInputError) else activity.redact(exc)[:500] if isinstance(exc, MCPError) else
                                  "The image-generation MCP could not render this page. Check the connection and try this page again.", updated_at=time.time())
                    state["pages_failed"] += 1
                    activity.record(f"Page {number} image failed", level="error", source="render", project=Path(project_dir).name,
                                    details={"page": number, "error_type": type(exc).__name__, "error": record["error"]})
                    _save(project_dir, state, message=f"Page {number} failed; continuing with the next requested page.")
                    if isinstance(exc, MCPError):
                        failed_to_connect = client is None
                        stack.close()
                        client = None
                        if getattr(exc, "fatal", False) or failed_to_connect:
                            fatal_error = True
                            break
        stopped = event.is_set()
        failed = bool(state["pages_failed"])
        _save(project_dir, state, status="stopped" if stopped else "failed" if failed else "ready",
              phase="stopped" if stopped else "failed" if failed else "ready", current_character=None,
              message="Stopped. Existing images are saved; start again to continue." if stopped else
              "The image-generation MCP connection failed. Remaining pages were not submitted." if fatal_error else
              f"Saved {state['pages_done']} page images; {state['pages_failed']} failed." if failed else "All requested page images are ready.",
              error="Check the image-generation MCP connection and its credentials before continuing." if fatal_error else
              "Some pages could not be rendered. Review their individual errors." if failed else "")
    except Exception:
        _save(project_dir, state, status="failed", message="Page-image rendering could not start.",
              error="Check the image-generation MCP connection and page-image storage, then try again.")
    finally:
        with _LOCK:
            _RUNNING.pop(project_dir, None)
        if finished:
            finished()


def image_path(project_dir, number):
    if type(number) is not int or number < 1:
        return None
    try:
        base = _base(project_dir)
        record = _read(project_dir).get("renders", {}).get(str(number), {})
        path = _canonical(base, record, number, verify=True)
        return str(path) if path else None
    except (OSError, ValueError, AttributeError):
        return None
