"""Continuous manga production for a whole project.

Every chapter, in order, is storyboarded (when it has no storyboard yet), rendered page by page
in ComfyUI and lettered. Pages whose lettered version is already up to date are skipped, so
Start after Stop (or after an app restart) resumes at the first unfinished page. Stop lets the
current step finish, so no GPU work is thrown away. Progress is kept in
``projects/<p>/manga/batch.json``.
"""
import glob
import logging
import os
import re
import threading
import time
import activity

from pipeline import manga, manga_comfy
from pipeline.manga_render import flatten

POLL_SECONDS = 5
RETRIES = 2
_RETRYABLE = re.compile(r"out of GPU memory|no longer has this job", re.IGNORECASE)
_LOCK = threading.Lock()
_RUNNING = {}  # project_dir -> {"stop": Event, "state": dict}


def _path(project_dir):
    return manga._dir(project_dir, "batch.json")


def status(project_dir):
    with _LOCK:
        run = _RUNNING.get(project_dir)
        if run:
            return dict(run["state"], status="stopping" if run["stop"].is_set() else "running")
    state = manga._read_json(_path(project_dir), {"status": "idle"})
    if state.get("status") in ("running", "stopping"):
        state = dict(state, status="stopped", message="Interrupted when the app stopped. Press Start to resume.")
    return state


def chapter_numbers(project_dir):
    found = (re.fullmatch(r"chapter_(\d+)\.md", os.path.basename(p))
             for p in glob.glob(os.path.join(project_dir, "chapters", "chapter_*.md")))
    return sorted(int(m.group(1)) for m in found if m)


def start(project, project_dir, storyboard_chapter, client, log_path):
    """Run the batch in a background thread. ``storyboard_chapter(number, text)`` returns the
    storyboard for a chapter that has none yet; ``client`` is ``pipeline.comfy_client``."""
    with _LOCK:
        if project_dir in _RUNNING:
            raise ValueError("Manga production is already running for this project.")
        state = {"status": "running", "started_at": time.time(), "updated_at": time.time(), "step": "starting",
                 "chapter": None, "chapters": len(chapter_numbers(project_dir)), "page": None, "pages": None,
                 "pages_done": 0, "pages_rendered": 0, "message": "Starting…", "error": "", "skipped": []}
        _RUNNING[project_dir] = {"stop": threading.Event(), "state": state}
        manga._write_json(_path(project_dir), state)
    threading.Thread(target=_run, args=(project, project_dir, storyboard_chapter, client, log_path),
                     daemon=True, name=f"manga-batch-{project}").start()
    return status(project_dir)


def stop(project_dir):
    with _LOCK:
        run = _RUNNING.get(project_dir)
        if run:
            run["stop"].set()
    return status(project_dir)


def _update(project_dir, **changes):
    with _LOCK:
        state = _RUNNING[project_dir]["state"]
        state.update(changes, updated_at=time.time())
        manga._write_json(_path(project_dir), state)
    activity.progress(state.get("message", "Making manga"), status=state.get("status"),
                      details={key: state[key] for key in ("chapter", "page", "pages", "pages_done", "step", "error") if key in state})


def _bump(project_dir, field, **changes):
    with _LOCK:
        value = _RUNNING[project_dir]["state"][field] + 1
    _update(project_dir, **{field: value}, **changes)


def _stopping(project_dir):
    with _LOCK:
        return _RUNNING[project_dir]["stop"].is_set()


@activity.tracked("manga", "Whole-project manga production")
def _run(project, project_dir, storyboard_chapter, client, log_path):
    final = {}
    try:
        _update(project_dir, step="comfyui", message="Checking ComfyUI…")
        if client.start_local(log_path):
            _update(project_dir, message="Started ComfyUI.")
        numbers = chapter_numbers(project_dir)
        for index, number in enumerate(numbers):
            if _stopping(project_dir):
                break
            with open(os.path.join(project_dir, "chapters", f"chapter_{number:03d}.md"), encoding="utf-8") as f:
                text = f.read()
            _update(project_dir, chapter=number, chapters=len(numbers), chapter_index=index + 1, page=None, pages=None)
            storyboard = manga.read(project_dir, text)
            if storyboard["status"] != "ready":
                _update(project_dir, step="storyboard", message=f"Storyboarding chapter {number}…")
                try:
                    storyboard = storyboard_chapter(number, text)
                except Exception as exc:
                    storyboard = {"status": "failed", "error": str(exc)}
                if storyboard.get("status") != "ready":
                    _skip(project_dir, f"Chapter {number}: storyboard failed ({str(storyboard.get('error'))[:160]})")
                    continue
            pages = flatten(storyboard)
            for page in pages:
                if _stopping(project_dir):
                    break
                _update(project_dir, page=page["number"], pages=len(pages))
                _page(project, project_dir, text, number, page, client, log_path)
        stopped = _stopping(project_dir)
        with _LOCK:
            skipped = len(_RUNNING[project_dir]["state"]["skipped"])
        final = {"status": "stopped" if stopped else "done", "step": "",
                 "message": "Stopped. Press Start to resume." if stopped else
                 f"Finished with {skipped} skipped chapter(s). Review the warnings." if skipped else
                 "Every chapter is rendered and lettered."}
    except Exception as exc:
        logging.getLogger(__name__).exception("Manga production failed")
        final = {"status": "failed", "step": "", "error": str(exc)[:400],
                 "message": "Stopped on an error. Fix it and press Start to resume."}
    finally:
        _update(project_dir, **final)
        with _LOCK:
            _RUNNING.pop(project_dir, None)


def _skip(project_dir, note):
    activity.record(note, level="warning", source="manga", project=os.path.basename(project_dir))
    with _LOCK:
        skipped = _RUNNING[project_dir]["state"]["skipped"] + [note]
    _update(project_dir, skipped=skipped)


def _page(project, project_dir, text, number, page, client, log_path):
    """Render (when needed) and letter one page; already up-to-date pages are skipped."""
    where = f"chapter {number} page {page['number']}"
    style = manga.read_style(project_dir)
    jobs = manga_comfy.read_jobs(project_dir, text)
    record = manga_comfy.read_lettered(project_dir, text).get(str(page["number"]))
    if record and not manga_comfy.lettered_stale(project_dir, text, page, style, record, jobs):
        _bump(project_dir, "pages_done", step="skip", message=f"{where.capitalize()} is already done.")
        return
    sources = manga_comfy.panel_sources(project_dir, text, page, style, jobs)
    if not all(s and s[2] for s in sources):
        key = manga_comfy.job_key(page["number"])
        for attempt in range(RETRIES + 1):
            _update(project_dir, step="render", message=f"Rendering {where} in ComfyUI"
                    + (f" (retry {attempt})…" if attempt else "…"))
            job = manga_comfy.read_jobs(project_dir, text).get(key) or {}
            if job.get("status") not in ("queued", "running") or job.get("source") != manga_comfy.source_hash(page):
                job = manga_comfy.queue_render(project, project_dir, text, number, page, None, client)
            job = _wait(project_dir, text, key, client, log_path)
            if job["status"] == "done":
                _bump(project_dir, "pages_rendered")
                break
            if attempt == RETRIES or not _RETRYABLE.search(job["error"]):
                raise RuntimeError(f"{where.capitalize()} failed in ComfyUI: {job['error']}")
    _update(project_dir, step="letter", message=f"Lettering {where}…")
    manga_comfy.build_lettered(project_dir, text, page, manga.read_style(project_dir))
    _bump(project_dir, "pages_done")


def _wait(project_dir, text, key, client, log_path):
    """Poll until the job finishes; restarts a local ComfyUI that went away."""
    while True:
        jobs, reachable = manga_comfy.refresh_jobs(project_dir, text, client)
        job = jobs[key]
        if job["status"] in ("done", "failed"):
            return job
        if not reachable:
            client.start_local(log_path)
        time.sleep(POLL_SECONDS)
