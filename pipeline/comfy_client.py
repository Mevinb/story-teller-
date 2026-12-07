"""Minimal client for a ComfyUI server the user runs (default http://127.0.0.1:8188)."""
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import config

_START_LOCK = threading.Lock()

# Loader node -> (options key, model input). GGUF unets share the "unets" list.
_MODEL_NODES = (("CheckpointLoaderSimple", "checkpoints", "ckpt_name"), ("LoraLoader", "loras", "lora_name"),
                ("UNETLoader", "unets", "unet_name"), ("UnetLoaderGGUF", "unets", "unet_name"),
                ("CLIPLoader", "clips", "clip_name"), ("VAELoader", "vaes", "vae_name"))
_PROBED_NODES = ("KSampler", "TextEncodeQwenImage21")


class ComfyError(RuntimeError):
    """ComfyUI rejected a request (for example an invalid workflow)."""


def base_url():
    url = (config.COMFYUI_URL or "").rstrip("/")
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        raise ComfyError("COMFYUI_URL must be an http:// or https:// address.")
    return url


def _request(path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base_url() + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _json(path, body=None, timeout=10):
    return json.loads(_request(path, body, timeout) or b"{}")


def _combo(info, node, field):
    spec = info.get(node, {}).get("input", {}).get("required", {}).get(field) or [[]]
    if spec and spec[0] == "COMBO":
        return list((spec[1] if len(spec) > 1 else {}).get("options", []))
    return list(spec[0]) if isinstance(spec[0], list) else []


def options():
    """Model and sampler choices installed in ComfyUI (raises OSError when unreachable).

    ``nodes`` lists which of the probed node types exist; unknown nodes return no info.
    """
    info = {}
    for node in [n for n, _, _ in _MODEL_NODES] + list(_PROBED_NODES):
        info.update(_json(f"/object_info/{node}", timeout=5))
    found = {}
    for node, key, field in _MODEL_NODES:
        found.setdefault(key, [])
        found[key] += [name for name in _combo(info, node, field) if name not in found[key]]
    return dict(found, samplers=_combo(info, "KSampler", "sampler_name"), schedulers=_combo(info, "KSampler", "scheduler"),
                nodes=sorted(info))


def upload_image(filename, data):
    """Store an image in ComfyUI's input folder under exactly ``filename``."""
    boundary = uuid.uuid4().hex
    fields = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                     for k, v in (("overwrite", "true"), ("type", "input")))
    body = (fields + f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n").encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(base_url() + "/upload/image", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        name = json.loads(response.read() or b"{}").get("name")
    if name != filename:
        raise ComfyError(f"ComfyUI stored the reference image as '{name}' instead of '{filename}'.")
    return name


def reachable():
    try:
        _json("/system_stats", timeout=3)
        return True
    except (OSError, ValueError):
        return False


def can_start_local():
    """Whether the configured server can be launched here, without probing or starting it."""
    try:
        parsed = urllib.parse.urlparse(base_url())
        if parsed.port is not None and parsed.port < 1:
            return False
        launcher = config.COMFYUI_LAUNCHER
        return (parsed.hostname in ("127.0.0.1", "localhost", "::1")
                and bool(launcher) and os.path.isfile(launcher) and os.access(launcher, os.X_OK))
    except (OSError, ValueError, ComfyError):
        return False


def start_local(log_path, wait=300, launch_args=()):
    """Launch ComfyUI with COMFYUI_LAUNCHER when COMFYUI_URL is on this machine and offline.

    Returns True when it was started, False when it was already running. The process gets its
    own session so it keeps running if Story Teller restarts. Optional ``launch_args`` are
    passed directly to the launcher as arguments, without a shell.
    """
    parsed = urllib.parse.urlparse(base_url())
    with _START_LOCK:
        if reachable():
            return False
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ComfyError(f"ComfyUI at {base_url()} is not reachable and is not on this machine, so it cannot be "
                             "started automatically.")
        launcher = config.COMFYUI_LAUNCHER
        if not (launcher and os.path.isfile(launcher) and os.access(launcher, os.X_OK)):
            raise ComfyError(f"ComfyUI is not running and COMFYUI_LAUNCHER ({launcher or 'unset'}) is not an "
                             "executable file. Start ComfyUI yourself or set COMFYUI_LAUNCHER.")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "ab") as log:
            process = subprocess.Popen([launcher, "--port", str(parsed.port or 80), *launch_args], stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + wait
        while time.time() < deadline:
            if reachable():
                return True
            if process.poll() is not None:
                raise ComfyError(f"The ComfyUI launcher exited with code {process.returncode}; see {log_path}.")
            time.sleep(3)
        raise ComfyError(f"ComfyUI did not answer within {wait} s of starting; see {log_path}.")


def queue_prompt(workflow):
    try:
        result = _json("/prompt", {"prompt": workflow, "client_id": "storyteller"}, timeout=30)
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read() or b"{}")
        except ValueError:
            detail = {}
        error = detail.get("error") or {}
        nodes = [f"{e.get('class_type', 'node')}: {err.get('message', '')} {err.get('details', '')}".strip()
                 for e in (detail.get("node_errors") or {}).values() for err in e.get("errors", [])]
        message = error.get("message", str(exc)) if isinstance(error, dict) else str(error)
        raise ComfyError("; ".join([message] + nodes)[:500]) from exc
    if not result.get("prompt_id"):
        raise ComfyError("ComfyUI did not return a prompt id.")
    return result["prompt_id"]


def queue_ids():
    """Prompt ids currently running and waiting in the ComfyUI queue."""
    queue = _json("/queue", timeout=5)
    return tuple({item[1] for item in queue.get(key) or [] if isinstance(item, list) and len(item) > 1}
                 for key in ("queue_running", "queue_pending"))


def history(prompt_id):
    """The history entry for a prompt; ComfyUI only adds one once execution has finished or failed."""
    return _json("/history/" + urllib.parse.quote(prompt_id, safe=""), timeout=5).get(prompt_id) or None


def fetch(image):
    query = urllib.parse.urlencode({"filename": image.get("filename", ""), "subfolder": image.get("subfolder", ""),
                                    "type": image.get("type", "output")})
    return _request("/view?" + query, timeout=60)
