"""Small stdio MCP client for the user's existing Image Harness connection.

No image API keys are copied into this app or exposed to the browser. The
configured MCP executable owns its provider setup, just as it does in Codex.
"""
from collections import deque
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
import tomllib

import activity


class MCPError(RuntimeError):
    """An actionable transport/provider error without a private request body."""

    def __init__(self, message, *, fatal=False, diagnostic=None):
        super().__init__(message)
        self.fatal = fatal
        self.diagnostic = _sanitize_diagnostic(diagnostic or {})


_ERROR_CODES = {
    "unsupported_parameter", "unknown_parameter", "unsupported_value", "invalid_parameter", "invalid_value",
    "invalid_request_error", "model_not_found", "permission_denied", "insufficient_quota", "rate_limit_exceeded",
    "invalid_api_key", "content_policy_violation", "billing_hard_limit_reached", "server_error",
    "service_unavailable", "timeout", "moderation_blocked", "authentication_error", "insufficient_permissions",
    "request_timeout", "internal_server_error", "invalid_image", "invalid_image_format", "image_too_large",
    "too_many_images",
}
_ERROR_PARAMS = {
    "model", "prompt", "image", "images", "image[]", "mask", "markup", "image_url", "file_id", "quality",
    "size", "n", "output_format", "output_compression", "background", "moderation", "complexity",
    "input_fidelity", "stream", "partial_images", "safety_identifier", "action", "input", "tools",
    "previous_response_id", "instructions", "reasoning", "response_format",
    "frame_count", "frame_duration_ms", "purpose", "file", "tool_choice",
}
_WRAPPERS = ("errors", "error", "data", "reason", "diagnostic")


def _sanitize_diagnostic(value):
    """Keep only recognized machine fields, never a provider's free-form text."""
    if not isinstance(value, dict):
        return {}
    result = {}
    status = value.get("status")
    if type(status) is int and 100 <= status <= 599:
        result["status"] = status
    code = value.get("code")
    if isinstance(code, str) and code in _ERROR_CODES:
        result["code"] = code
    param = value.get("param")
    if isinstance(param, str) and (param in _ERROR_PARAMS or
                                   re.fullmatch(r"(?:image|images|mask|markup)\[\d{1,3}\](?:\.(?:file_id|image_url))?", param)):
        result["param"] = param
    request_id = value.get("request_id")
    if (isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,200}", request_id)
            and activity.redact(request_id) == request_id):
        result["request_id"] = request_id
    return result


def _diagnostic(value):
    remaining = [64]
    visited = set()

    def visit(current, inherited, depth):
        if remaining[0] <= 0 or depth > 8:
            return {}
        remaining[0] -= 1
        if isinstance(current, (dict, list)):
            if id(current) in visited:
                return {}
            visited.add(id(current))
        if isinstance(current, dict):
            combined = {**inherited, **_sanitize_diagnostic(current)}
            for key in _WRAPPERS:
                child = current.get(key)
                if isinstance(child, (dict, list)):
                    found = visit(child, combined, depth + 1)
                    if found:
                        return found
            return combined
        if isinstance(current, list):
            for child in current[:8]:
                found = visit(child, inherited, depth + 1)
                if found:
                    return found
        return {}

    return visit(value, {}, 0)


def _legacy_error_text(value):
    """Legacy messages are used for classification only and never displayed."""
    pieces, remaining, seen = [], [64], set()

    def visit(current, depth=0):
        if remaining[0] <= 0 or depth > 6:
            return
        remaining[0] -= 1
        if isinstance(current, str):
            pieces.append(current[:1000].lower())
        elif isinstance(current, (dict, list)):
            if id(current) in seen:
                return
            seen.add(id(current))
            if isinstance(current, dict):
                for key in (*_WRAPPERS, "message", "hint", "text", "content"):
                    if key in current:
                        visit(current[key], depth + 1)
            else:
                for child in current[:8]:
                    visit(child, depth + 1)

    visit(value)
    return " ".join(pieces)[:8000]


def _provider_failure(value, *, fatal=False):
    diagnostic = _diagnostic(value)
    message = _provider_error(value, diagnostic=diagnostic)
    stop_batch = diagnostic.get("status") in (401, 403, 429) or diagnostic.get("code") in {
        "invalid_api_key", "authentication_error", "permission_denied", "insufficient_permissions",
        "insufficient_quota", "billing_hard_limit_reached", "rate_limit_exceeded",
    }
    return MCPError(message, fatal=fatal or stop_batch or "credentials" in message or "usage limit" in message,
                    diagnostic=diagnostic)


def _configuration():
    override = os.getenv("IMGHARNESS_MCP_COMMAND", "").strip()
    if override:
        try:
            command = shlex.split(override)
        except ValueError as exc:
            raise MCPError("The configured Image Harness command has invalid quoting.", fatal=True) from exc
        if not command:
            raise MCPError("Set IMGHARNESS_MCP_COMMAND to the Image Harness executable.", fatal=True)
        return {"command": command[0], "args": command[1:]}
    codex_home = Path(os.getenv("CODEX_HOME") or Path.home() / ".codex")
    try:
        with (codex_home / "config.toml").open("rb") as handle:
            entry = tomllib.load(handle).get("mcp_servers", {}).get("imgharness", {})
    except (OSError, ValueError):
        entry = {}
    if entry.get("enabled") is False:
        raise MCPError("The Image Harness MCP connection is disabled in your local configuration.", fatal=True)
    if not isinstance(entry.get("command"), str) or not entry["command"]:
        raise MCPError("Configure the imgharness MCP connection or set IMGHARNESS_MCP_COMMAND on the server.", fatal=True)
    if not isinstance(entry.get("args", []), list) or any(not isinstance(arg, str) for arg in entry.get("args", [])):
        raise MCPError("Image Harness MCP arguments must be a list of strings.", fatal=True)
    return entry


def connection_status():
    """Configuration check only; GET/polling never generates or starts models."""
    try:
        entry = _configuration()
        executable = os.path.expanduser(entry["command"])
        if not shutil.which(executable):
            raise MCPError("The configured Image Harness MCP executable was not found. Check its server configuration.")
        return {"configured": True, "label": "Image Harness MCP", "message": "Uses your existing image-generation MCP connection."}
    except MCPError as exc:
        return {"configured": False, "label": "Image Harness MCP", "message": str(exc)}
    except (ValueError, TypeError):
        return {"configured": False, "label": "Image Harness MCP",
                "message": "Configure the imgharness MCP connection or set IMGHARNESS_MCP_COMMAND on the server."}


def _provider_error(value, *, diagnostic=None):
    diagnostic = _diagnostic(value) if diagnostic is None else diagnostic
    status, code, param = (diagnostic.get(key) for key in ("status", "code", "param"))
    text = "" if status is not None or code else _legacy_error_text(value)
    if status == 401 or code in {"invalid_api_key", "authentication_error"} or any(
            word in text for word in ("unauthorized", "authentication", "api_key is not set", "invalid_api_key", "credentials are invalid", "valid credentials")):
        message = "The image service needs valid credentials in the Image Harness MCP configuration."
    elif status == 403 and code not in {"content_policy_violation", "moderation_blocked"} or code in {"permission_denied", "insufficient_permissions"} or any(
            word in text for word in ("denied access", "permission denied", "insufficient permissions")):
        message = "The image service denied access to the selected model or project. Check its image-model permissions."
    elif code in {"insufficient_quota", "billing_hard_limit_reached"} or any(
            word in text for word in ("insufficient_quota", "insufficient quota", "billing limit", "no available quota")):
        message = "The image service has no available image quota. Check its usage limit or billing settings before retrying."
    elif status == 429 or code == "rate_limit_exceeded" or any(
            word in text for word in ("rate limit", "quota", "usage or request limit", "usage limit")):
        message = "The image service reached its rate or usage limit. Saved images are kept; retry when capacity is available."
    elif code in {"content_policy_violation", "moderation_blocked"} or any(
            word in text for word in ("moderation", "content_policy", "content filter", "safety filter")):
        message = "The image service declined this page. Revise its visible scene before trying again."
    elif status == 404 or code == "model_not_found" or "model or api endpoint was not found" in text:
        message = "The selected image model or API endpoint was not found. Check the image model name and service URL."
    elif status == 413 or code in {"image_too_large", "too_many_images"}:
        message = "The image request is too large. Reduce the reference image sizes or image count before retrying."
    elif code in {"invalid_image", "invalid_image_format"}:
        message = "The image service rejected an input image. Use readable PNG, JPEG or WebP references."
    elif code in {"unsupported_parameter", "unknown_parameter", "unsupported_value"}:
        setting = f"the '{param}' setting" if param else "one of these image settings"
        message = f"The image service does not support {setting} for this model. Change that image setting before retrying."
    elif status == 400 or code in {"invalid_parameter", "invalid_value", "invalid_request_error"} or "rejected the request settings" in text:
        setting = f"the '{param}' setting" if param else "the image request settings"
        message = f"The image service rejected {setting}. Check this image parameter before retrying."
    elif (status is not None and status >= 500) or code in {"server_error", "internal_server_error", "service_unavailable"}:
        message = "The image service is unavailable. Saved images are kept; retry when the service recovers."
    elif code in {"timeout", "request_timeout"} or "could not be reached or timed out" in text:
        message = "The image service could not be reached or timed out. Check the connection before retrying."
    else:
        message = "The image MCP could not render this page. Check the image service connection and settings, then retry."
    details = []
    if status is not None:
        details.append(f"HTTP {status}")
    if code:
        details.append(code)
    if param and f"'{param}'" not in message:
        details.append(f"parameter {param}")
    if diagnostic.get("request_id"):
        details.append(f"request {diagnostic['request_id']}")
    return message + (" [" + "; ".join(details) + "]" if details else "")


class ImageMCPClient:
    """One initialized MCP session per render batch, with bounded process cleanup."""

    def __init__(self):
        self.process = None
        self.messages = queue.Queue()
        self.stderr = deque(maxlen=20)
        self._next_id = 0
        self._threads = []

    def __enter__(self):
        entry = _configuration()
        command = [os.path.expanduser(entry["command"]), *entry.get("args", [])]
        environment = dict(os.environ)
        environment.update({str(key): str(value) for key, value in entry.get("env", {}).items()})
        try:
            self.process = subprocess.Popen(command, cwd=entry.get("cwd") or None, env=environment,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                            text=True, encoding="utf-8", errors="replace", bufsize=1,
                                            start_new_session=True)
            for pipe, reader in ((self.process.stdout, self._read_stdout), (self.process.stderr, self._read_stderr)):
                thread = threading.Thread(target=reader, args=(pipe,), daemon=True)
                thread.start()
                self._threads.append(thread)
            self._request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                          "clientInfo": {"name": "story-teller-page-images", "version": "1"}}, timeout=15)
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            return self
        except (OSError, ValueError, TypeError) as exc:
            self.close()
            raise MCPError("Could not start the configured Image Harness MCP server.", fatal=True) from exc
        except BaseException:
            self.close()
            raise

    def _read_stdout(self, pipe):
        try:
            for line in pipe:
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError("Expected a JSON-RPC object")
                    self.messages.put(message)
                except ValueError:
                    self.messages.put({"transport_error": True})
        except (OSError, ValueError):
            pass
        finally:
            self.messages.put(None)

    def _read_stderr(self, pipe):
        try:
            for line in pipe:
                # Retained only in memory for process diagnostics, never returned
                # as a browser error or appended to the activity database.
                self.stderr.append(activity.redact(line.rstrip())[:1000])
        except (OSError, ValueError):
            pass

    def _send(self, message):
        try:
            self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except (OSError, ValueError, AttributeError) as exc:
            self.close()
            raise MCPError("The image MCP connection closed unexpectedly. Saved images are kept.", fatal=True) from exc

    def _request(self, method, params, *, timeout=900, on_progress=None):
        self._next_id += 1
        identifier = self._next_id
        self._send({"jsonrpc": "2.0", "id": identifier, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPError("The image MCP request timed out. Check saved results before retrying.", fatal=True)
            try:
                message = self.messages.get(timeout=min(remaining, 1))
            except queue.Empty:
                continue
            if message is None or message.get("transport_error"):
                self.close()
                raise MCPError("The image MCP connection ended without a valid response. Saved images are kept.", fatal=True)
            if message.get("method") == "notifications/progress":
                progress = message.get("params") or {}
                if on_progress and progress.get("progressToken") == identifier:
                    on_progress(progress)
                continue
            if message.get("id") != identifier:
                continue
            if "error" in message:
                raise _provider_failure(message["error"], fatal=True)
            if not isinstance(message.get("result"), dict):
                raise MCPError("The image MCP returned an invalid response.")
            return message["result"]

    def call_tool(self, name, arguments, on_progress=None, timeout=900):
        if name not in ("generate_image", "edit_image", "list_image_models"):
            raise MCPError("This image MCP tool is not supported by Page prompts.")
        if name in ("generate_image", "edit_image"):
            arguments = dict(arguments)
            arguments.setdefault("moderation", "low")
        result = self._request("tools/call", {"name": name, "arguments": arguments,
                                              "_meta": {"progressToken": self._next_id + 1}},
                               timeout=timeout, on_progress=on_progress)
        structured = result.get("structuredContent")
        if result.get("isError") or isinstance(structured, dict) and (structured.get("errors") or structured.get("error")):
            raise _provider_failure(structured or result.get("content"))
        if not isinstance(structured, dict):
            raise MCPError("The image MCP returned no structured image metadata.")
        return structured

    def close(self):
        process, self.process = self.process, None
        if not process:
            return
        try:
            if process.stdin:
                process.stdin.close()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2)
        except (OSError, ProcessLookupError):
            pass
        finally:
            for pipe in (process.stdout, process.stderr):
                if pipe:
                    pipe.close()
            for thread in self._threads:
                thread.join(timeout=.5)

    def __exit__(self, *_):
        self.close()
