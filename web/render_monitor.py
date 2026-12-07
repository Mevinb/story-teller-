"""Keep queued image renders observable while the Manga view is closed."""
import os
import threading
import time

import activity
from pipeline import manga_comfy, comfy_client

_LOCK = threading.Lock()
_RUNNING = False


def start():
    global _RUNNING
    with _LOCK:
        if _RUNNING or not activity.pending_renders():
            return
        _RUNNING = True
    threading.Thread(target=_run, daemon=True, name="activity-render-monitor").start()


def refresh():
    for op in activity.pending_renders():
        details = op["details"]
        path = details.get("chapter_path", "")
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            project_dir = os.path.dirname(os.path.dirname(path))
            jobs, reachable = manga_comfy.refresh_jobs(project_dir, text, comfy_client)
            job = next((job for job in jobs.values() if job["prompt_id"] == details["prompt_id"]), None)
            if not job:
                status, message = "failed", "Render record is no longer available."
            elif not reachable:
                status, message = "waiting", "Waiting for ComfyUI to reconnect."
            else:
                status = job["status"]
                message = f"{op['title']}: {status}" + (f" — {job['error']}" if job.get("error") else "")
        except (OSError, ValueError) as exc:
            status, message = "failed", f"Could not read render source: {exc}"
        activity.external(op["id"], project=op["project"], title=op["title"], status=status, message=message, details=details)


def _run():
    global _RUNNING
    try:
        while activity.pending_renders():
            refresh()
            time.sleep(5)
    except Exception as exc:
        activity.record(f"Render monitoring failed: {exc}", level="error", source="render")
    finally:
        with _LOCK:
            _RUNNING = False
