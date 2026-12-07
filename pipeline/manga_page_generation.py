"""Generate an additional finished page from saved artwork and adaptation context.

Only an explicit start action opens an MCP session. Library labels remain stable,
inputs are frozen before dispatch, and each render has an immutable original.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import uuid

import activity
from pipeline import manga, manga_library, story_page_images, story_page_refs
from pipeline.image_mcp import ImageMCPClient, MCPError

_LOCK = threading.RLock()
_RUNNING = set()
_MAX_PROMPT = 32000
_UNSET = object()


def _root(project_dir):
    # Validate before resolving so the caller cannot select a linked project.
    return manga_library._base(project_dir, create=False).parent.resolve()


def _base(project_dir, create=False):
    library = manga_library._base(project_dir, create=create)
    path = manga_library._safe(library, ".generation")
    if path.exists() and not path.is_dir():
        raise manga_library.StorageError("Manga generation storage must be a local directory.")
    if create:
        path.mkdir(exist_ok=True)
    return path


def _folder(base, name):
    path = manga_library._safe(base, name)
    if path.exists() and not path.is_dir():
        raise manga_library.StorageError("Manga generation storage must be a local directory.")
    path.mkdir(exist_ok=True)
    return path


def _read(project_dir):
    base = _base(project_dir)
    return manga_library._read(manga_library._safe(base, "run.json"), {
        "status": "idle", "message": "Generate a page using the preceding artwork and saved story context.",
        "error": "", "options": dict(story_page_images.DEFAULTS)}, strict=True)


def _save(project_dir, state, **changes):
    with _LOCK:
        state.update(changes, updated_at=time.time())
        manga_library._write(manga_library._safe(_base(project_dir, True), "run.json"),
                             json.dumps(state, ensure_ascii=False, indent=2).encode())
    activity.progress(state.get("message", "Generating an inserted manga page"), status=state.get("status"),
                      details={"label": state.get("label"), "after": state.get("after")})


def _live(project_dir):
    if str(project_dir) in _RUNNING:
        return True
    path = manga_library._safe(_base(project_dir), "worker.lock")
    if not path.exists():
        return False
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
    return False


def status(project_dir):
    root = _root(project_dir)
    with _LOCK:
        state = _read(root)
        if state.get("status") == "running" and not _live(root):
            state = dict(state, status="stopped", error="",
                         message="Generation was interrupted. Saved pages are kept; generate this page again to retry.")
        fields = ("id", "status", "label", "after", "message", "error", "error_details", "updated_at", "warnings", "before")
        return {key: state[key] for key in fields if key in state} | {
            "connection": story_page_images._connection(),
            "options": story_page_images._options(previous=state.get("options"))}


def _project_json(root, *parts):
    return manga_library._read(manga_library._safe(root, *parts), {})


def _source(root, page, index, sources):
    """Resolve source IDs through the library index, including renamed labels."""
    for key, value in index["sources"].items():
        if not isinstance(value, dict) or value.get("label") != page["label"]:
            continue
        source = dict(value)
        if key.startswith("Page prompts:"):
            number = key.partition(":")[2]
            original = next((row for row in sources.get("pages", []) if isinstance(row, dict)
                             and str(row.get("number")) == number), {})
            source.update(original)
            # The original input snapshot describes the artwork actually shown,
            # even if saved prompts have subsequently been refreshed.
            renders = _project_json(root, "story_pages", "images", "run.json").get("renders", {})
            render = renders.get(number, {}) if isinstance(renders, dict) else {}
            fingerprint = render.get("fingerprint", "") if isinstance(render, dict) else ""
            signature = source.get("signature")
            copied_name = Path(signature[0]).name if isinstance(signature, list) and signature and isinstance(signature[0], str) else ""
            copied = story_page_images._FILE.fullmatch("renders/" + copied_name)
            if copied and number.isdigit() and int(copied[1]) == int(number):
                fingerprint = copied[2]
            if re.fullmatch(r"[0-9a-f]{64}", fingerprint) and number.isdigit():
                snapshot = _project_json(root, "story_pages", "images", "inputs",
                                         f"page_{int(number):04d}_{fingerprint}.json")
                if isinstance(snapshot.get("prompt"), str):
                    source["prompt"] = snapshot["prompt"]
                for field in ("references", "character_stages", "context", "chapter", "scene"):
                    if field in snapshot:
                        source[field] = snapshot[field]
        elif key.startswith("Image Harness:"):
            # The new direction describes this page. Carrying a complete old
            # generation prompt forward would recursively duplicate its context.
            direction = source.get("direction")
            if not isinstance(direction, str):
                old_prompt = source.get("prompt", "")
                direction = old_prompt.rsplit("NEW PAGE DIRECTION:\n", 1)[-1] if isinstance(old_prompt, str) else ""
            source["prompt"] = direction
        elif key.startswith("Local manga:"):
            rows = _project_json(root, "local_manga", "run.json").get("pages", [])
            number = key.partition(":")[2]
            row = next((row for row in rows if isinstance(row, dict) and str(row.get("number")) == number), {}) if isinstance(rows, list) else {}
            source.update({key: row[key] for key in ("prompt", "chapter", "scene", "script") if key in row})
        return source
    return {key: page[key] for key in ("chapter", "scene") if key in page}


def _historical_prompt(value):
    if not isinstance(value, str):
        return ""
    # Numbering in older specifications belongs to their old attachment list.
    # Supply exactly one authoritative input mapping for this request instead.
    paragraphs = value.split("\n\n")
    obsolete = ("Character references:", "Input image order:", "Current input image order:", "The supplied images are", "Attached images,")
    paragraphs = [part for part in paragraphs if not part.startswith(obsolete)]
    return re.sub(r"\bImage\s*(\d+)\b|<image(\d+)>", "historical identity reference", "\n\n".join(paragraphs), flags=re.I)[:5500]


def _aspect(page, sources):
    if page:
        width, height = page["width"], page["height"]
        ratio = width / height
        # The harness accepts ratios with up to two digits on each side.
        return min((f"{w}:{h}" for w in range(1, 100) for h in range(1, 100)
                    if 1 / 3 <= w / h <= 3), key=lambda value: abs(int(value.split(":")[0]) / int(value.split(":")[1]) - ratio))
    value = sources.get("settings", {}).get("aspect", "2:3")
    if isinstance(value, str) and re.fullmatch(r"[1-9]\d?:[1-9]\d?", value):
        width, height = map(int, value.split(":"))
        if 1 / 3 <= width / height <= 3:
            return value
    return "2:3"


def _context(root, label, after, instructions, before=_UNSET):
    library = manga_library.payload(root)
    pages = library["pages"]
    if pages and after is None:
        raise ValueError("Choose the page to continue from before generating another page.")
    anchor_index = next((index for index, page in enumerate(pages) if page["label"] == after), None)
    if after is not None and anchor_index is None:
        raise FileNotFoundError("The preceding manga page no longer exists. Refresh pages and choose it again.")
    anchor = pages[anchor_index] if anchor_index is not None else None
    previous = pages[max(0, anchor_index - 1):anchor_index + 1] if anchor_index is not None else []
    following = pages[anchor_index + 1] if anchor_index is not None and anchor_index + 1 < len(pages) else None
    next_label = following["label"] if following else None
    if before is not _UNSET and before != next_label:
        raise manga_library.PageConflictError("The pages at this insertion point changed. Refresh pages and choose where to insert again.")
    sources = _project_json(root, "story_pages", "page_prompts.json")
    index = manga_library._index(manga_library._base(root))
    main = _source(root, anchor, index, sources) if anchor else {}
    contexts = []
    refs = []
    for page in previous:
        path = manga_library.image_path(root, page["label"])
        if not path:
            raise ValueError("A preceding page changed while preparing generation. Refresh and try again.")
        refs.append({"path": str(path), "kind": "continuity", "name": f"previous page {page['label']}"})
        source = _source(root, page, index, sources)
        contexts.append(f"Previous page {page['label']} (already happened):\n{_historical_prompt(source.get('prompt'))}")
    if following:
        path = manga_library.image_path(root, following["label"])
        if not path:
            raise ValueError("The next page changed while preparing generation. Refresh and try again.")
        refs.append({"path": str(path), "kind": "future boundary", "name": f"next page {following['label']}"})
        next_source = _source(root, following, index, sources)
        contexts.append(f"Next saved page {following['label']} (future boundary; do not repeat or contradict it):\n"
                        + _historical_prompt(next_source.get("prompt"))[:3000])
    # Use only saved adaptation context. Raw source scenes may describe moments
    # omitted by the page-prompts adaptation and are unnecessary for continuity.
    context = main.get("context")
    if isinstance(context, dict):
        contexts.append("Saved scene continuity:\n" + json.dumps(context, ensure_ascii=False)[:3000])
    cast = manga.read_cast(str(root))
    character_refs = main.get("references", [])
    names = [row.get("name") for row in character_refs if isinstance(row, dict)] if isinstance(character_refs, list) else []
    known = "\n".join(contexts) + "\n" + instructions
    names += [name for name in cast if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", known, re.I)]
    # A first page has no preceding text to identify the cast; attach available
    # cast images so its user's instructions can use their names immediately.
    if not previous:
        names += list(cast)
    names = list(dict.fromkeys(name for name in names if manga.valid_name(name)))
    warnings = []
    for name in names:
        path, warning = story_page_refs.resolve_reference(str(root), name, main)
        if path is not None and len(refs) < 16:
            refs.append({"path": str(path), "kind": "identity", "name": name})
        elif warning:
            warnings.append(warning)
    mapping = "; ".join(f"Image {number} = {ref['name']} ({ref['kind']} reference)" for number, ref in enumerate(refs, 1))
    insertion_point = (f"INSERTION POINT: after page {after}, before page {next_label}."
                       if next_label is not None else f"INSERTION POINT: after page {after}, at the end of the saved pages."
                       if after is not None else "INSERTION POINT: first page; no existing pages precede or follow it.")
    prompt = (insertion_point + " This selected gap is authoritative; the new page label is a filing identifier only.\n\n"
              "Create a NEW complete graphic novel page for this exact insertion point. Output only the new finished page. "
              "Previous page images are continuity references: preserve the art style, palette, characters' faces, current wardrobe, "
              "setting and reading order, but do not reproduce, edit, extend or collage the old page. "
              "The selected anchor page is the current narrative moment. Earlier artwork is background continuity only. "
              "Future boundary artwork shows a later page, not the current action; do not reproduce it or advance into its events. "
              "Character identity images define appearance only; do not copy their poses, costumes or backgrounds. "
              "Continue directly from the selected anchor and fit within the gap before its next saved page if present. "
              "Choose clear panel pacing and readable lettering; never repeat previous dialogue or print these instructions, "
              "reference labels or page numbers. Preserve the existing non-explicit visual adaptation.\n\n"
              + ("Current input image order: " + mapping + ".\n\n" if mapping else "")
              + f"New page label (filing only): {label}.\n\n"
              + "\n\n".join(contexts)
              + "\n\nNEW PAGE DIRECTION:\n" + (instructions or "Continue the established scene naturally with its next meaningful visual beat."))
    if len(prompt) > _MAX_PROMPT:
        raise ValueError("The combined page context and direction are too long. Shorten the new page direction.")
    return {"prompt": prompt, "references": refs, "after": after, "before": next_label,
            "position": {"after": after, "before": next_label, "previous_labels": [page["label"] for page in previous]},
            "aspect": _aspect(previous[-1] if previous else None, sources), "warnings": warnings,
            "metadata": {key: main[key] for key in ("chapter", "scene", "character_stages", "context") if key in main}
                        | {"after": after, "before": next_label, "references": [{"name": name} for name in names],
                           "direction": instructions or "Continue the established scene naturally with its next meaningful visual beat."}}


def _freeze(base, snapshot, identifier):
    folder = _folder(base, "inputs")
    paths = []
    for number, ref in enumerate(snapshot["references"], 1):
        data = Path(ref["path"]).read_bytes()
        extension, _, _ = manga_library._image_info(data)
        digest = hashlib.sha256(data).hexdigest()
        path = manga_library._safe(folder, digest + extension)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            manga_library._write(path, data, replace=path.exists())
        ref.update(image=number, sha256=digest, path=str(path))
        paths.append(str(path))
    manga_library._write(manga_library._safe(folder, identifier + ".json"), json.dumps(snapshot, ensure_ascii=False, indent=2).encode(), replace=False)
    return paths


def start(project_dir, label, after=None, prompt="", options=None, client_factory=None, finished=None, before=_UNSET):
    root = _root(project_dir)
    label = manga_library.normalize_label(label)
    if after is not None:
        after = manga_library.normalize_label(after)
    if before is not _UNSET and before is not None:
        before = manga_library.normalize_label(before)
    if not isinstance(prompt, str) or len(prompt) > 8000 or "\x00" in prompt:
        raise ValueError("New page direction must be text of at most 8,000 characters.")
    with _LOCK:
        if _live(root):
            raise manga_library.PageConflictError("A manga page is already being generated for this project.")
        previous = _read(root)
        settings = story_page_images._options(options, previous.get("options"))
        if client_factory is None and not story_page_images._connection()["configured"]:
            raise ValueError("Configure the Image Harness MCP connection before generating a page.")
        snapshot = _context(root, label, after, prompt.strip(), before=before)
        identifier = uuid.uuid4().hex
        state = {"id": identifier, "status": "running", "label": label, "after": snapshot["after"], "before": snapshot["before"],
                 "options": settings, "message": f"Preparing page {label} from saved story context…", "error": "", "error_details": {},
                 "warnings": snapshot["warnings"]}
        manga_library.reserve_label(root, label, identifier)
        lock = None
        try:
            base = _base(root, True)
            lock = manga_library._safe(base, "worker.lock").open("a+b")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise manga_library.PageConflictError("A manga page is already being generated for this project.") from exc
            references = _freeze(base, snapshot, identifier)
            _RUNNING.add(str(root))
            _save(root, state)
            threading.Thread(target=_run, args=(root, state, snapshot, references, client_factory or ImageMCPClient, lock, finished),
                             daemon=True, name="insert-manga-page").start()
        except Exception:
            _RUNNING.discard(str(root))
            manga_library.release_label(root, label, identifier)
            if lock:
                lock.close()
            raise
    return status(root)


@activity.tracked("render", "Inserted manga page generation", directory=True)
def _run(project_dir, state, snapshot, references, client_factory, lock, finished):
    label = state["label"]
    try:
        base = _base(project_dir, True)
        # A unique provider directory prevents a failed/repeated request from
        # accidentally accepting another generation's output file.
        output_dir = _folder(_folder(base, "mcp"), state["id"])
        arguments = {"prompt": snapshot["prompt"], **state["options"], "aspect": snapshot["aspect"],
                     "output_format": "png", "background": "opaque", "output_dir": str(output_dir),
                     "n": 1, "include_image_data": False}
        if references:
            arguments["images"] = references
        _save(project_dir, state, message=f"Generating page {label} with {state['options']['model']}…")
        with client_factory() as client:
            result = client.call_tool("edit_image" if references else "generate_image", arguments, timeout=900)
        data = story_page_images._result_png(result, output_dir)
        destination = manga_library._safe(_folder(base, "renders"), state["id"] + ".png")
        manga_library._write(destination, data, replace=False)
        metadata = dict(snapshot["metadata"], id=state["id"], source="Image Harness", after=state["after"], before=state["before"],
                        prompt=snapshot["metadata"]["direction"], options=state["options"],
                        input_file=f".generation/inputs/{state['id']}.json",
                        file=str(destination.relative_to(manga_library._base(project_dir))))
        manga_library.save_generated(project_dir, label, data, metadata, token=state["id"])
        _save(project_dir, state, status="ready", message=f"Page {label} generated and saved.", error="", error_details={})
    except Exception as exc:
        error = (activity.redact(str(exc))[:500] if isinstance(exc, (MCPError, manga_library.PageConflictError)) else
                 "The image service could not generate or save this page. Check the connection and retry; existing pages are kept.")
        details = dict(getattr(exc, "diagnostic", {}) or {}) if isinstance(exc, MCPError) else {}
        _save(project_dir, state, status="failed", message=f"Page {label} could not be generated.", error=error, error_details=details)
    finally:
        try:
            with _LOCK:
                manga_library.release_label(project_dir, label, state["id"])
                lock.close()
            if finished:
                finished()
        finally:
            with _LOCK:
                _RUNNING.discard(str(project_dir))
