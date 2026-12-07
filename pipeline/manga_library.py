"""Finished manga pages with stable user labels, independent of generation caches."""
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from urllib.parse import quote

from PIL import Image

MAX_IMAGE_BYTES = 50 * 1024 * 1024
_LABEL = re.compile(r"([0-9]{1,9})(?:_([a-z]{1,8}))?", re.I)
_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
_LOCK = threading.RLock()
_RESERVATIONS = {}
_UNSET = object()


class StorageError(ValueError):
    """Library storage is not a safe local directory or supported image."""


class PageConflictError(ValueError):
    """The requested label is already occupied."""


def normalize_label(value):
    if not isinstance(value, str):
        raise ValueError("Use a page number such as 123, 123_a or 123_b.")
    match = _LABEL.fullmatch(value.strip())
    if not match or int(match[1]) < 1:
        raise ValueError("Use a page number such as 123, 123_a or 123_b.")
    return str(int(match[1])) + ("_" + match[2].lower() if match[2] else "")


def label_key(value):
    number, _, suffix = normalize_label(value).partition("_")
    return int(number), len(suffix), suffix


def _ordered_labels(pages, index):
    """Preserve explicit insertion positions; legacy pages keep label order."""
    natural = sorted(pages, key=label_key)
    saved = index.get("order")
    if not isinstance(saved, list):
        return natural
    order, seen = [], set()
    positioned = index.get("positioned_labels", [])
    positioned = {label for label in positioned if isinstance(label, str)} if isinstance(positioned, list) else set()
    for label in saved:
        if isinstance(label, str) and label in pages and label not in seen:
            order.append(label)
            seen.add(label)
    # Drop-in files and new automatic imports still find their natural place.
    for label in natural:
        if label in seen:
            continue
        anchors = [other for other in order if other not in positioned]
        successor = min((other for other in anchors if label_key(other) > label_key(label)), key=label_key, default=None)
        predecessor = max((other for other in anchors if label_key(other) < label_key(label)), key=label_key, default=None)
        position = order.index(successor) if successor is not None else len(order)
        # Older order indexes may not identify positioned labels. A later-numbered
        # custom label must not pull a new import ahead of its natural predecessor.
        if predecessor is not None and order.index(predecessor) >= position:
            position = order.index(predecessor) + 1
        order.insert(position, label)
        seen.add(label)
    return order


def _place(index, pages, label, after, before=_UNSET):
    """Choose the requested gap without interpreting the new filename as context."""
    order = _ordered_labels(pages, index)
    if after is None:
        if order:
            raise ValueError("Choose the page to insert after before adding this page.")
        position = 0
    else:
        after = normalize_label(after)
        if after not in order:
            raise FileNotFoundError("The selected insertion page no longer exists. Refresh pages and choose it again.")
        position = order.index(after) + 1
    actual_before = order[position] if position < len(order) else None
    if before is not _UNSET:
        before = normalize_label(before) if before is not None else None
        if before != actual_before:
            raise PageConflictError("The insertion point changed. Refresh pages and select the gap again.")
    order.insert(position, label)
    index["order"] = order
    positioned = index.get("positioned_labels", [])
    positioned = [value for value in positioned if isinstance(value, str)] if isinstance(positioned, list) else []
    index["positioned_labels"] = list(dict.fromkeys([*positioned, label]))


def _safe(root, *parts):
    path = root.joinpath(*parts)
    if not path.is_relative_to(root) or any(part in ("..", ".") for part in Path(*parts).parts):
        raise StorageError("Invalid manga page storage path.")
    current = root
    for part in Path(*parts).parts:
        current /= part
        if current.is_symlink():
            raise StorageError("Manga page storage cannot use symbolic links.")
    return path


def _base(project_dir, create=True):
    root = Path(project_dir).absolute()
    if root.is_symlink() or not root.is_dir():
        raise StorageError("The project must be a local directory.")
    folder = _safe(root, "manga_pages")
    if folder.exists() and not folder.is_dir():
        raise StorageError("Manga page storage must be a directory.")
    if create:
        folder.mkdir(exist_ok=True)
    return folder


def _read(path, default, strict=False):
    try:
        if path.is_symlink():
            raise StorageError("Manga page metadata cannot use symbolic links.")
        if not path.exists():
            return default
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Invalid metadata")
        return value
    except (OSError, ValueError) as exc:
        if strict:
            raise StorageError("Manga page metadata could not be read. Preserve its index before retrying.") from exc
        return default


def _write(path, data, replace=True):
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".manga-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        if replace:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise PageConflictError("That page label is already in use. Choose another label.") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _index(folder):
    data = _read(_safe(folder, ".library.json"), {"sources": {}}, strict=True)
    if not isinstance(data.get("sources"), dict):
        raise StorageError("Manga page index is invalid.")
    return data


def _save_index(folder, index):
    _write(_safe(folder, ".library.json"), json.dumps(index, ensure_ascii=False, indent=2).encode())


def _image_info(data):
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Page images must be smaller than 50 MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            kind, width, height = image.format, image.width, image.height
            if kind not in _FORMATS:
                raise ValueError("Use a PNG, JPEG or WebP page image.")
            image.verify()
        return _FORMATS[kind], width, height
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Upload a readable PNG, JPEG or WebP page image.") from exc


@lru_cache(maxsize=2048)
def _dimensions(filename, size, modified):
    del size, modified
    with Image.open(filename) as image:
        if image.format not in _FORMATS:
            raise ValueError("Unsupported image")
        return image.width, image.height


def _scan(folder):
    pages = {}
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in _EXTENSIONS:
            continue
        try:
            label = normalize_label(path.stem)
            stat = path.stat()
            if stat.st_size > MAX_IMAGE_BYTES:
                continue
            width, height = _dimensions(str(path), stat.st_size, stat.st_mtime_ns)
            pages.setdefault(label, {"label": label, "filename": path.name, "width": width, "height": height})
        except (ValueError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            continue
    return pages


def _signature(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def _reserved_labels(folder, include_pending=True):
    """Unfinished images and symlinks still reserve their filenames."""
    labels = set()
    for path in folder.iterdir():
        if path.suffix.lower() in _EXTENSIONS:
            try:
                labels.add(normalize_label(path.stem))
            except ValueError:
                pass
    if include_pending:
        labels.update(_RESERVATIONS.get(str(folder), {}))
    return labels


def _record_number(record, field):
    value = record.get(field) if isinstance(record, dict) else None
    return value if type(value) is int and 0 < value < 1_000_000_000 else 0


def _source_records(project_dir):
    """Read durable manifests only; never query providers, references or models."""
    root = Path(project_dir).absolute()
    for name, relative, field in (("Page prompts", ("story_pages", "images"), "renders"),
                                   ("Local manga", ("local_manga",), "pages")):
        try:
            folder = _safe(root, *relative)
            state = _read(_safe(folder, "run.json"), {})
            rows = state.get(field, {})
            rows = rows.values() if isinstance(rows, dict) else rows if isinstance(rows, list) else []
            for record in sorted(rows, key=lambda row: _record_number(row, "number")):
                if not _record_number(record, "number") or record.get("superseded"):
                    continue
                file = record.get("file")
                if not isinstance(file, str) or not re.fullmatch(r"renders/[A-Za-z0-9_.-]+\.png", file):
                    continue
                try:
                    path = _safe(folder, file)
                    if path.is_file():
                        yield f"{name}:{record['number']}", str(record["number"]), path, {"source": name, **{key: record[key] for key in ("chapter", "scene") if type(record.get(key)) is int}}
                except (StorageError, OSError):
                    continue
        except (StorageError, OSError):
            continue
    try:
        chapters = _safe(root, "chapters")
        renders = _safe(root, "manga", "renders")
        if not chapters.is_dir() or not renders.is_dir():
            return
        offset = 0
        seen_chapters = set()
        for chapter in sorted(chapters.iterdir()):
            match = re.fullmatch(r"chapter_(\d+)\.(?:md|txt)", chapter.name)
            if not match or chapter.is_symlink() or not chapter.is_file():
                continue
            if int(match[1]) in seen_chapters:
                continue
            seen_chapters.add(int(match[1]))
            # Match text-mode chapter readers, including CRLF normalization.
            digest = hashlib.sha256(chapter.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            records = _read(_safe(renders, digest + ".lettered.json"), {})
            max_page = 0
            for record in sorted(records.values(), key=lambda row: _record_number(row, "page")):
                if not _record_number(record, "page"):
                    continue
                number, file = record["page"], record.get("file", "")
                max_page = max(max_page, number)
                if not isinstance(file, str) or not re.fullmatch(digest + r"_p\d+_lettered\.png", file):
                    continue
                try:
                    path = _safe(renders, file)
                    if path.is_file():
                        yield f"Manga:{int(match[1])}:{number}", str(offset + number), path, {"source": "Manga", "chapter": int(match[1])}
                except (StorageError, OSError):
                    continue
            offset += max_page
    except (StorageError, OSError, UnicodeError):
        return


def _next_label(preferred, occupied):
    if preferred not in occupied:
        return preferred
    number = preferred.partition("_")[0]
    index = 1
    while True:
        value, suffix = index, ""
        while value:
            value, remainder = divmod(value - 1, 26)
            suffix = chr(97 + remainder) + suffix
        label = number + "_" + suffix
        if label not in occupied:
            return label
        index += 1


def sync_generated(project_dir):
    """Copy finished current renders into the library; preserve labels and manual edits."""
    with _LOCK:
        folder = _base(project_dir)
        index, occupied = _index(folder), _scan(folder)
        reserved = _reserved_labels(folder)
        changed = False
        for key, preferred, source, metadata in _source_records(project_dir):
            try:
                previous = index["sources"].get(key, {})
                if not isinstance(previous, dict):
                    previous = {}
                label = previous.get("label")
                if not isinstance(label, str):
                    label = None
                existing = occupied.get(label)
                signature = _signature(source)
                if signature[1] > MAX_IMAGE_BYTES:
                    continue
                if existing and previous.get("signature") == signature:
                    continue
                if existing and previous.get("copied_stat") != _signature(folder / existing["filename"])[1:]:
                    # A dropped-in replacement belongs to the user, even if a render advances.
                    continue
                data = source.read_bytes()
                extension, width, height = _image_info(data)
                if not existing:
                    label = _next_label(preferred, reserved)
                filename = existing["filename"] if existing else label + extension
                destination = _safe(folder, filename)
                _write(destination, data, replace=bool(existing))
                occupied[label] = {"label": label, "filename": filename, "width": width, "height": height}
                reserved.add(label)
                index["sources"][key] = dict(metadata, label=label, signature=signature,
                                              copied_stat=_signature(destination)[1:])
                changed = True
            except (OSError, ValueError):
                continue
        if changed:
            _save_index(folder, index)


def payload(project_dir, synchronize=True):
    with _LOCK:
        if synchronize:
            sync_generated(project_dir)
        folder = _base(project_dir)
        pages, index = _scan(folder), _index(folder)
        for record in index["sources"].values():
            if isinstance(record, dict) and isinstance(record.get("label"), str) and record["label"] in pages:
                pages[record["label"]].update({key: record[key] for key in ("source", "chapter", "scene") if key in record})
        project = quote(Path(project_dir).name, safe="")
        for label, page in pages.items():
            stat = (folder / page["filename"]).stat()
            page["url"] = f"/api/project/{project}/manga-pages/{label}/image?v={stat.st_mtime_ns}"
        return {"folder": f"projects/{Path(project_dir).name}/manga_pages", "count": len(pages),
                "pages": [pages[label] for label in _ordered_labels(pages, index)]}


def upload(project_dir, label, data, after=None, before=_UNSET):
    label = normalize_label(label)
    extension, _, _ = _image_info(data)
    with _LOCK:
        folder = _base(project_dir)
        if label in _reserved_labels(folder):
            raise PageConflictError("That page label is already in use. Choose another label.")
        index = None
        if after is not None or before is not _UNSET:
            index = _index(folder)
            _place(index, _scan(folder), label, after, before)
        destination = _safe(folder, label + extension)
        _write(destination, data, replace=False)
        if index is not None:
            try:
                _save_index(folder, index)
            except (OSError, ValueError):
                destination.unlink()
                raise
        return payload(project_dir, synchronize=False)


def reserve_label(project_dir, label, token):
    """Keep an in-flight page's label free of uploads, renames and imports."""
    label = normalize_label(label)
    if not isinstance(token, str) or not token:
        raise ValueError("A page generation identifier is required.")
    with _LOCK:
        sync_generated(project_dir)
        folder = _base(project_dir)
        if label in _reserved_labels(folder):
            raise PageConflictError("That page label is already in use. Choose another label.")
        _RESERVATIONS.setdefault(str(folder), {})[label] = token


def release_label(project_dir, label, token):
    with _LOCK:
        key = str(Path(project_dir).absolute() / "manga_pages")
        pending = _RESERVATIONS.get(key, {})
        if pending.get(label) == token:
            pending.pop(label)
        if not pending:
            _RESERVATIONS.pop(key, None)


def save_generated(project_dir, label, data, metadata, token=None):
    """Publish a new image and its continuity metadata without replacing a page."""
    label = normalize_label(label)
    extension, _, _ = _image_info(data)
    if not isinstance(metadata, dict):
        raise ValueError("Generated page metadata must be an object.")
    with _LOCK:
        folder = _base(project_dir)
        pending = _RESERVATIONS.get(str(folder), {})
        reserved = _reserved_labels(folder)
        if token is not None and pending.get(label) != token:
            raise PageConflictError("This page generation no longer owns its reserved label. Choose another label.")
        if label in reserved and not (token is not None and pending.get(label) == token):
            raise PageConflictError("That page label is already in use. Choose another label.")
        # A file dropped into the folder during generation belongs to the user.
        if label in _reserved_labels(folder, include_pending=False):
            raise PageConflictError("That page label is already in use. Choose another label.")
        index = _index(folder)
        if "after" in metadata or "before" in metadata:
            _place(index, _scan(folder), label, metadata.get("after"), metadata.get("before", _UNSET))
        destination = _safe(folder, label + extension)
        _write(destination, data, replace=False)
        try:
            key = "Image Harness:" + (token or label)
            index["sources"][key] = dict(metadata, source="Image Harness", label=label)
            _save_index(folder, index)
        except (OSError, ValueError):
            destination.unlink()
            raise
        return payload(project_dir, synchronize=False)


def rename(project_dir, old, new):
    old, new = normalize_label(old), normalize_label(new)
    with _LOCK:
        folder = _base(project_dir)
        pages, index = _scan(folder), _index(folder)
        if old not in pages:
            raise FileNotFoundError("Manga page not found.")
        if old == new:
            return payload(project_dir, synchronize=False)
        if new in _reserved_labels(folder):
            raise PageConflictError("That page label is already in use. Choose another label.")
        source = _safe(folder, pages[old]["filename"])
        destination = _safe(folder, new + source.suffix.lower())
        try:
            os.link(source, destination)
        except FileExistsError as exc:
            raise PageConflictError("That page label is already in use. Choose another label.") from exc
        try:
            source.unlink()
            for record in index["sources"].values():
                if isinstance(record, dict) and record.get("label") == old:
                    record["label"] = new
            if isinstance(index.get("order"), list):
                index["order"] = [new if label == old else label for label in index["order"]]
            if isinstance(index.get("positioned_labels"), list):
                index["positioned_labels"] = [new if label == old else label for label in index["positioned_labels"]]
            _save_index(folder, index)
        except (OSError, ValueError):
            # An unsuccessful rename must not let the next sync recreate the old label.
            if not source.exists():
                os.link(destination, source)
            destination.unlink()
            raise
        return payload(project_dir, synchronize=False)


def image_path(project_dir, label):
    with _LOCK:
        folder = _base(project_dir)
        page = _scan(folder).get(normalize_label(label))
        return _safe(folder, page["filename"]) if page else None


def ensure_folder(project_dir):
    """Create the dedicated page folder for a newly created project."""
    with _LOCK:
        return _base(project_dir)


def publish_generated(project_dir):
    """A completed render stays successful even if library publication needs retrying."""
    try:
        sync_generated(project_dir)
    except (OSError, ValueError):
        import logging
        logging.getLogger(__name__).warning("Finished manga pages could not be published to the library; opening Manga pages will retry.")
