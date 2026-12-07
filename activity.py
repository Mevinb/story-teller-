"""Persistent system activity, shared by HTTP requests, workers and Python logging.

SQLite supplies stable cursors across browser/app restarts. Logging failures must
never fail the operation being observed. Payloads are bounded and secrets redacted
before storage; request bodies and generated token streams are never collected.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import traceback
import uuid

SOURCES = {"generation": "Story generation", "page-prompts": "Page prompts", "manga": "Manga", "local-manga": "Local manga",
           "render": "Image rendering", "models": "Models", "vision": "Vision", "polish": "Polish",
           "premise": "Premise", "memory": "Story memory", "api": "Requests", "system": "System"}
_CONTEXT = ContextVar("story_activity", default={})
_LOCK = threading.RLock()
_READY = set()
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_TOKEN = re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{15,}|AIza[A-Za-z0-9_-]{25,}|"
                    r"sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{15,}|gh[pousr]_[A-Za-z0-9]{20,}|"
                    r"github_pat_[A-Za-z0-9_]{20,})")
_SECRET = re.compile(r"(?i)((?:api[_ -]?key|access[_ -]?token|authorization|password|secret)"
                     r"[\"']?\s*[:=]\s*[\"']?)(?:Bearer\s+)?[^\s,;\"'}]+")


def redact(value):
    text = _ANSI.sub("", str(value))
    text = _TOKEN.sub("[redacted]", text)
    text = _SECRET.sub(r"\1[redacted]", text)
    for key, secret in tuple(os.environ.items()):
        if len(secret) >= 8 and any(word in key.upper() for word in ("API_KEY", "TOKEN", "PASSWORD", "SECRET")):
            text = text.replace(secret, "[redacted]")
    return text[:16000]


def _details(value):
    def clean(item):
        if isinstance(item, dict):
            return {key: "[redacted]" if any(word in str(key).lower() for word in ("password", "secret", "api_key", "authorization", "access_token"))
                    else clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        return item
    return redact(json.dumps(clean(value or {}), ensure_ascii=False, default=str))


def _path():
    return os.getenv("STORY_ACTIVITY_DB") or str(Path(__file__).parent / "logs" / "activity.sqlite3")


@contextmanager
def database():
    path = _path()
    with _LOCK:
        if path not in _READY or not os.path.isfile(path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(path, timeout=5) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, level TEXT,
                        source TEXT, project TEXT, operation TEXT, message TEXT, details TEXT);
                    CREATE INDEX IF NOT EXISTS events_filter ON events(source, project, id);
                    CREATE TABLE IF NOT EXISTS operations (
                        id TEXT PRIMARY KEY, pid INTEGER, source TEXT, project TEXT, title TEXT,
                        status TEXT, message TEXT, started REAL, updated REAL, details TEXT);
                    CREATE TABLE IF NOT EXISTS tails (path TEXT PRIMARY KEY, inode INTEGER, offset INTEGER);
                ''')
            _READY.add(path)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    finally:
        db.close()


def source_for(name):
    name = name.lower()
    for tokens, source in ((('local_manga', 'local-manga'), 'local-manga'),
                           (('story_pages', 'image_prompts', 'page-prompts'), 'page-prompts'),
                           (('llm', 'llama', 'groq', 'gemini', 'rotator', 'quota', 'openrouter', 'model'), 'models'),
                           (('comfy', 'render', 'letter'), 'render'), (('vision',), 'vision'),
                           (('manga',), 'manga'), (('premise',), 'premise'),
                           (('memory', 'vector', 'retriev', 'bible'), 'memory'),
                           (('pipeline', 'writer', 'planner', 'consistency', 'editor', 'verifier'), 'generation'),
                           (('api', 'werkzeug'), 'api')):
        if any(token in name for token in tokens):
            return source
    return 'system'


def record(message, *, level="info", source=None, project=None, operation=None, details=None, timestamp=None):
    context = _CONTEXT.get()
    level = {"warn": "warning", "success": "info", "header": "info"}.get(level.lower(), level.lower())
    try:
        with database() as db:
            row = db.execute("INSERT INTO events(timestamp,level,source,project,operation,message,details) VALUES(?,?,?,?,?,?,?)",
                             (timestamp or datetime.now(timezone.utc).isoformat(), level,
                              source or context.get("source", "system"), project if project is not None else context.get("project", ""),
                              operation or context.get("operation", ""), redact(message), _details(details)))
            if row.lastrowid % 500 == 0:
                db.execute("DELETE FROM events WHERE id < ?", (row.lastrowid - 100000,))
                db.execute("DELETE FROM operations WHERE status NOT IN ('running','stopping','queued','waiting') AND updated<?", (time.time() - 30 * 86400,))
            return row.lastrowid
    except (OSError, sqlite3.Error):
        return None


def _operation_update(operation, status, message, details=None):
    with database() as db:
        db.execute("UPDATE operations SET status=?,message=?,updated=?,details=? WHERE id=?",
                   (status, redact(message), time.time(), _details(details), operation))


@contextmanager
def operation(source, project, title):
    identifier = uuid.uuid4().hex
    token = _CONTEXT.set({"operation": identifier, "source": source, "project": project})
    try:
        try:
            with database() as db:
                db.execute("INSERT INTO operations VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (identifier, os.getpid(), source, project, title, "running", title, time.time(), time.time(), "{}"))
        except (OSError, sqlite3.Error):
            # Keep user work running if activity storage is unavailable.
            yield identifier
            return
        record(title + " started", details={"status": "running"})
        try:
            yield identifier
        except BaseException as exc:
            progress(title + " failed", status="failed", details={"error": str(exc), "traceback": traceback.format_exc()})
            raise
        finally:
            try:
                with database() as db:
                    row = db.execute("SELECT status FROM operations WHERE id=?", (identifier,)).fetchone()
                if row and row["status"] in ("running", "stopping"):
                    progress(title + " completed", status="done")
            except (OSError, sqlite3.Error):
                pass
    finally:
        _CONTEXT.reset(token)


def progress(message, *, status=None, details=None):
    context = _CONTEXT.get()
    identifier = context.get("operation")
    if not identifier:
        return
    status = {"ready": "done", "stopped": "stopped", "generating": "running"}.get(status, status) or "running"
    try:
        with database() as db:
            prior = db.execute("SELECT status,message FROM operations WHERE id=?", (identifier,)).fetchone()
        if prior:
            _operation_update(identifier, status, message, details)
            if prior["message"] != message or prior["status"] != status:
                record(message, level="error" if status == "failed" else "info", details=dict(details or {}, status=status))
    except (OSError, sqlite3.Error):
        pass


def external(identifier, *, project, title, status, message, details):
    """A render runs in ComfyUI, so it survives the web worker that queued it."""
    try:
        with database() as db:
            prior = db.execute("SELECT status,message,started FROM operations WHERE id=?", (identifier,)).fetchone()
            db.execute("INSERT OR REPLACE INTO operations VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (identifier, 0, "render", project, title, status, redact(message),
                        prior["started"] if prior else time.time(), time.time(), _details(details)))
        if not prior or prior["status"] != status or prior["message"] != message:
            record(message, level="error" if status == "failed" else "info", source="render", project=project,
                   operation=identifier, details=dict(details, status=status))
    except (OSError, sqlite3.Error):
        pass


def pending_renders():
    with database() as db:
        rows = db.execute("SELECT * FROM operations WHERE pid=0 AND status IN ('queued','running','waiting')").fetchall()
    return [{**dict(row), "details": _decode(row["details"])} for row in rows]


def task(fn, *, source, project, title):
    @wraps(fn)
    def run(*args, **kwargs):
        with operation(source, project, title):
            result = fn(*args, **kwargs)
            if isinstance(result, dict) and result.get("status") in ("failed", "cancelled", "stopped"):
                progress(title + ": " + result["status"], status=result["status"], details={"error": result.get("error", "")})
            return result
    return run


def tracked(source, title, *, project_arg=0, directory=False):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            project = str(args[project_arg] if len(args) > project_arg else kwargs.get("project_dir", kwargs.get("project", "")))
            if directory:
                project = os.path.basename(os.path.normpath(project))
            return task(fn, source=source, project=project, title=title)(*args, **kwargs)
        return run
    return decorate


class ActivityHandler(logging.Handler):
    def emit(self, log):
        try:
            context = _CONTEXT.get()
            details = {"logger": log.name}
            details.update(getattr(log, "activity_details", None) or {})
            for key in ("model", "provider", "elapsed", "duration", "max_tokens", "temperature"):
                if hasattr(log, key):
                    details[key] = getattr(log, key)
            if log.exc_info:
                details["traceback"] = "".join(traceback.format_exception(*log.exc_info))
            record(log.getMessage(), level=log.levelname, source=getattr(log, "activity_source", None) or
                   (source_for(log.name) if source_for(log.name) != "system" else context.get("source", "system")),
                   project=getattr(log, "project", None), details=details,
                   timestamp=datetime.fromtimestamp(log.created, timezone.utc).isoformat())
        except Exception:
            # Diagnostics must not interrupt model calls or user work.
            pass


def query(*, limit=100, before=0, project="", source="", level="", search=""):
    clauses, params = [], []
    for column, value in (("project", project), ("source", source), ("level", level)):
        if value:
            clauses.append(column + "=?")
            params.append(value)
    if before:
        clauses.append("id<?")
        params.append(before)
    if search:
        clauses.append("(instr(lower(message),lower(?))>0 OR instr(lower(details),lower(?))>0)")
        params.extend([search, search])
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with database() as db:
        rows = db.execute("SELECT * FROM events" + where + " ORDER BY id DESC LIMIT ?", (*params, limit + 1)).fetchall()
        projects = [r[0] for r in db.execute("SELECT DISTINCT project FROM events WHERE project<>'' ORDER BY project")]
        active = [dict(row) for row in db.execute("SELECT * FROM operations WHERE status IN ('running','stopping','queued','waiting') ORDER BY started DESC")]
        interrupted = []
        for item in active:
            try:
                os.kill(item["pid"], 0)
            except ProcessLookupError:
                db.execute("UPDATE operations SET status='interrupted' WHERE id=?", (item["id"],))
                interrupted.append(item)
                item["status"] = "interrupted"
            except PermissionError:
                pass
        active = [item for item in active if item["status"] != "interrupted" and (not project or item["project"] == project)]
        for item in active:
            item["details"] = _decode(item["details"])
        counts = dict(db.execute("SELECT level,count(*) FROM events GROUP BY level").fetchall())
    for item in interrupted:
        record(item["title"] + " interrupted when the application stopped", level="warning", source=item["source"],
               project=item["project"], operation=item["id"])
    events = [{**dict(row), "details": _decode(row["details"])} for row in rows[:limit]]
    return {"events": events, "has_more": len(rows) > limit, "next_before": events[-1]["id"] if events else None,
            "active": active, "projects": projects, "counts": counts, "sources": SOURCES,
            "server_time": datetime.now(timezone.utc).isoformat()}


def _decode(text):
    try:
        return json.loads(text)
    except ValueError:
        return {"text": text}


def ingest_process_logs(logs_dir):
    """Read only appended process output, with durable offsets and bounded initial tails."""
    for file, source in (("comfyui.log", "render"), ("llama_server.log", "models")):
        path = Path(logs_dir) / file
        if not path.is_file():
            continue
        with _LOCK, database() as db:
            stat = path.stat()
            prior = db.execute("SELECT inode,offset FROM tails WHERE path=?", (str(path),)).fetchone()
            offset = prior["offset"] if prior and prior["inode"] == stat.st_ino and prior["offset"] <= stat.st_size else max(0, stat.st_size - 65536)
            with path.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(131072)
            end = max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
            if not end:
                continue
            # Commit offsets and events together so polling cannot duplicate process lines.
            for line in data[:end].decode("utf-8", errors="replace").splitlines():
                if line.strip():
                    level = "error" if re.search(r"\b(error|exception|failed)\b", line, re.I) else "warning" if "warning" in line.lower() else "info"
                    db.execute("INSERT INTO events(timestamp,level,source,project,operation,message,details) VALUES(?,?,?,?,?,?,?)",
                               (datetime.now(timezone.utc).isoformat(), level, source, "", "", redact(line),
                                _details({"process_log": file, "timestamp_basis": "observed when collected; original process output is preserved"})))
            db.execute("INSERT OR REPLACE INTO tails VALUES(?,?,?)", (str(path), stat.st_ino, offset + end))
            last_id = db.execute("SELECT max(id) FROM events").fetchone()[0] or 0
            db.execute("DELETE FROM events WHERE id < ?", (last_id - 100000,))
