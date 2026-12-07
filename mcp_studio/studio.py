"""HTTP access to a running Story Teller studio for model-backed and background features.

Writing with Story Teller's own models, manga/page jobs, polishing, settings and
vision live inside the studio process (in-memory sessions, durable job leases,
live event streams), so the MCP server drives them through the studio's API.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.parse import urlsplit

import httpx

from mcp_studio import ActionError

REPO = Path(__file__).resolve().parent.parent
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
TERMINAL_EVENTS = ("done", "error", "combine_done", "combine_error")


def _dotenv(path):
    values = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def configured_port(repo=REPO):
    return str(os.getenv("FLASK_PORT") or _dotenv(Path(repo) / ".env").get("FLASK_PORT") or "5000")


def resolve_url(explicit=None, repo=REPO):
    """Explicit URL, STORYTELLER_STUDIO_URL, or the studio address configured in .env."""
    url = explicit or os.getenv("STORYTELLER_STUDIO_URL")
    if not url:
        host = os.getenv("FLASK_HOST") or _dotenv(Path(repo) / ".env").get("FLASK_HOST") or "127.0.0.1"
        host = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
        url = f"http://{'[' + host + ']' if ':' in host else host}:{configured_port(repo)}"
    parts = urlsplit(url)
    if (parts.scheme not in {"http", "https"} or not parts.hostname
            or parts.username or parts.password or parts.query or parts.fragment):
        raise ValueError("Studio URL must be an http(s) URL without credentials, query or fragment")
    return url.rstrip("/")


def compact(value, depth=0):
    """Bound event payloads so a progress read never floods the agent's context."""
    if isinstance(value, str):
        return value if len(value) <= 600 else value[:600] + f"… [{len(value) - 600} more chars]"
    if depth >= 4:
        return "…" if isinstance(value, (dict, list)) else value
    if isinstance(value, dict):
        return {key: compact(item, depth + 1) for key, item in value.items()
                if key not in ("event", "data")}
    if isinstance(value, list):
        items = [compact(item, depth + 1) for item in value[:20]]
        return items + ([f"… {len(value) - 20} more"] if len(value) > 20 else [])
    return value


class StudioClient:
    def __init__(self, url=None, client: httpx.Client | None = None, repo=REPO):
        self._explicit = url
        self.client = client
        self.repo = Path(repo)
        self._process = None

    @property
    def url(self):
        return resolve_url(self._explicit, self.repo)

    def _offline(self):
        return ActionError(
            f"The Story Teller studio is not running at {self.url}. This feature uses the studio's own models "
            "or background workers. Call studio_server with action='start' (or run ./start.sh), then retry.")

    def _send(self, method, path, *, timeout=60.0, **kwargs):
        try:
            if self.client is not None:
                return self.client.request(method, self.url + path, **kwargs)
            with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
                return client.request(method, self.url + path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ActionError(
                f"The studio did not answer {method} {path} within {int(timeout)} s. Long model calls may still be "
                "running; check generation_status or activity_log before retrying.") from exc
        except httpx.RequestError as exc:
            raise self._offline() from exc

    @staticmethod
    def _failure(response, data):
        message = ""
        if isinstance(data, dict):
            message = data.get("error") or data.get("message") or ""
            if not message and data.get("success") is False:
                message = "Request failed"
        message = message or response.reason_phrase or "Request failed"
        hint = " Another studio operation owns this project; wait for it or stop it, then retry." \
            if response.status_code == 409 else ""
        return ActionError(f"Studio API ({response.status_code}): {str(message).rstrip('.')}.{hint}")

    def json(self, method, path, *, timeout=60.0, **kwargs) -> dict:
        response = self._send(method, path, timeout=timeout, **kwargs)
        try:
            data = response.json()
        except ValueError as exc:
            raise ActionError(f"The studio returned a non-JSON response for {path}; check the studio URL.") from exc
        if not response.is_success or (isinstance(data, dict) and data.get("success") is False):
            raise self._failure(response, data)
        return data if isinstance(data, dict) else {"result": data}

    def reachable(self):
        try:
            data = self.json("GET", "/api/authoring", timeout=3)
        except ActionError:
            return False
        return data.get("service") == "story-teller-authoring"

    def require(self):
        if not self.reachable():
            raise self._offline()

    def status(self) -> dict:
        result = {"url": self.url, "running": self.reachable(), "started_by_this_server": self._alive()}
        if result["running"]:
            for key, path in (("models", "/api/models"), ("jobs", "/api/jobs")):
                try:
                    result[key] = self.json("GET", path, timeout=10)
                except ActionError as exc:
                    result[key] = {"error": str(exc)}
        return result

    def events(self, path, *, after=None, wait=0.0, terminal=TERMINAL_EVENTS, limit=40) -> dict:
        """Read buffered and live studio events (Server-Sent Events) for up to ``wait`` seconds.

        ``after`` is a previous ``last_event_id``; only newer events are returned.
        """
        wait = max(0.0, float(wait))
        deadline = time.monotonic() + wait
        timeout = httpx.Timeout(5.0, read=max(1.0, min(wait, 10.0)))
        events, last_id, finished, inactive, closed = [], after, False, "", False
        owned = None
        client = self.client
        if client is None:
            owned = client = httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)
        try:
            while True:
                try:
                    finished, inactive, closed, last_id = self._read_events(
                        client, path, last_id, timeout, deadline, terminal, events)
                except httpx.ReadTimeout:
                    pass
                if finished or inactive or closed or time.monotonic() >= deadline:
                    break
        except httpx.RequestError as exc:
            raise self._offline() from exc
        finally:
            if owned is not None:
                owned.close()
        return {"active": not inactive, "message": inactive, "finished": finished,
                "events": events[-limit:], "event_count": len(events),
                "omitted_older_events": max(0, len(events) - limit), "last_event_id": last_id}

    def _read_events(self, client, path, last_id, timeout, deadline, terminal, events):
        headers = {"Last-Event-ID": last_id} if last_id else {}
        with client.stream("GET", self.url + path, headers=headers, timeout=timeout) as response:
            if not response.is_success:
                response.read()
                try:
                    data = response.json()
                except ValueError:
                    data = None
                raise self._failure(response, data)
            lines, event_id = [], None
            for line in response.iter_lines():
                if line.startswith("id:"):
                    event_id = line[3:].strip()
                    continue
                if line.startswith("data:"):
                    lines.append(line[5:].lstrip())
                    continue
                if line or not lines:
                    continue
                try:
                    message = json.loads("\n".join(lines))
                except ValueError:
                    message = {"type": "unparsed", "content": "\n".join(lines)}
                lines = []
                kind = message.get("type") if isinstance(message, dict) else None
                if kind == "heartbeat":
                    # Heartbeats only arrive once the replay buffer is exhausted.
                    if time.monotonic() >= deadline:
                        return False, "", False, last_id
                    continue
                if not event_id and not last_id and kind in ("error", "combine_error") \
                        and str(message.get("content", "")).startswith("No active"):
                    return False, message["content"], True, last_id
                last_id = event_id or last_id
                event_id = None
                events.append(compact(message))
                if kind in terminal:
                    return True, "", True, last_id
                if time.monotonic() >= deadline + 2:
                    return False, "", False, last_id
        return False, "", True, last_id

    # ─── Lifecycle ───────────────────────────────────────────────────────────

    def _alive(self):
        return bool(self._process and self._process.poll() is None)

    def start(self, wait=180) -> dict:
        if self.reachable():
            return {"status": "already_running", **self.status()}
        parts = urlsplit(self.url)
        if parts.hostname not in LOOPBACK or str(parts.port or 80) != configured_port(self.repo):
            raise ActionError(f"The studio URL {self.url} is not this machine's configured studio "
                              f"(port {configured_port(self.repo)} from .env), so it cannot be started here.")
        script = self.repo / "start.sh"
        if not script.is_file():
            raise ActionError(f"Cannot find {script}; start the studio manually.")
        log_path = self.repo / "logs" / "studio.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as log:
            self._process = subprocess.Popen(
                ["bash", str(script)], cwd=self.repo, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + max(5, wait)
        while time.monotonic() < deadline:
            if self.reachable():
                return {"status": "started", "pid": self._process.pid, "log": str(log_path), **self.status()}
            if self._process.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                raise ActionError(f"start.sh exited with code {self._process.returncode}. Last log lines:\n"
                                  + "\n".join(tail))
            time.sleep(2)
        return {"status": "starting", "pid": self._process.pid, "log": str(log_path),
                "message": f"The studio has not answered yet after {wait} s (a first start may build the frontend "
                           "or load a model). Check again with action='status'."}

    def stop(self) -> dict:
        if not self._alive():
            raise ActionError("Only a studio started by this MCP server can be stopped here. "
                              "Stop other studio instances from their terminal.")
        os.killpg(self._process.pid, signal.SIGTERM)
        try:
            self._process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(self._process.pid, signal.SIGKILL)
            self._process.wait(timeout=5)
        return {"status": "stopped", "exit_code": self._process.returncode}
