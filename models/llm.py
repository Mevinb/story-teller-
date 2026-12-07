"""
llama.cpp (local GGUF) wrapper and high-performance inference engine.
Supports both dedicated llama-server (OpenAI-compatible HTTP with shared prefix KV cache)
and direct in-process llama_cpp_python with full GPU offload, Flash Attention, and Q8_0 KV cache.
"""
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
from typing import Optional

import config
from .base import LLMInterface, LLMResponse
from logger import log_llm_call

logger = logging.getLogger(__name__)

try:
    import llama_cpp
    from llama_cpp import Llama
except Exception:  # pragma: no cover - import can fail before dependency install
    llama_cpp = None
    Llama = None


def _resolve_ggml_type(t_name: str, fallback=None):
    if llama_cpp is None:
        return fallback
    name = (t_name or "").lower().strip()
    mapping = {
        "q8_0": getattr(llama_cpp, "GGML_TYPE_Q8_0", 8),
        "q4_0": getattr(llama_cpp, "GGML_TYPE_Q4_0", 2),
        "q4_1": getattr(llama_cpp, "GGML_TYPE_Q4_1", 3),
        "q5_0": getattr(llama_cpp, "GGML_TYPE_Q5_0", 6),
        "q5_1": getattr(llama_cpp, "GGML_TYPE_Q5_1", 7),
        "f16": getattr(llama_cpp, "GGML_TYPE_F16", 1),
        "f32": getattr(llama_cpp, "GGML_TYPE_F32", 0),
    }
    return mapping.get(name, fallback)


def _model_scan_dirs() -> list[str]:
    dirs = [os.path.abspath(config.LLAMA_MODELS_DIR)]
    for extra in getattr(config, "LLAMA_EXTRA_MODEL_DIRS", []):
        path = os.path.abspath(os.path.expanduser(extra))
        if path not in dirs:
            dirs.append(path)
    return dirs


def resolve_model_path(model: str = "") -> str:
    candidate = os.path.expanduser((model or "").strip())
    if not candidate:
        candidate = os.path.expanduser((getattr(config, "LLAMA_MODEL_PATH", "") or "").strip())
    if not candidate:
        return ""
    if os.path.isabs(candidate):
        return os.path.abspath(candidate)

    root_candidate = os.path.abspath(os.path.join(config.PROJECT_ROOT, candidate))
    if os.path.exists(root_candidate):
        return root_candidate

    scan_dirs = _model_scan_dirs()
    for base in scan_dirs:
        path = os.path.abspath(os.path.join(base, candidate))
        if os.path.exists(path):
            return path
    return os.path.abspath(os.path.join(scan_dirs[0], candidate))


def to_model_id(model_path: str) -> str:
    resolved = resolve_model_path(model_path)
    if not resolved:
        return ""

    base = os.path.abspath(config.LLAMA_MODELS_DIR)
    try:
        rel = os.path.relpath(resolved, base)
    except ValueError:
        return os.path.basename(resolved)

    if rel == ".." or rel.startswith(f"..{os.sep}"):
        return os.path.basename(resolved)
    return rel.replace(os.sep, "/")


def list_gguf_models() -> list[str]:
    models = []
    for base in _model_scan_dirs():
        if os.path.isdir(base):
            for root, _, files in os.walk(base):
                for name in files:
                    if name.lower().endswith(".gguf") and os.path.isfile(os.path.join(root, name)):
                        models.append(to_model_id(os.path.join(root, name)))

    configured = resolve_model_path(config.LLAMA_MODEL_PATH)
    if configured.lower().endswith(".gguf") and os.path.isfile(configured):
        models.append(to_model_id(configured))

    return sorted(dict.fromkeys(models))


class LlamaServerUnreachable(ConnectionError):
    """llama-server could not be contacted (safe to fall back in-process)."""


class LocalModelNotReadyError(RuntimeError):
    """A reachable local server cannot serve its configured model; do not load a duplicate."""


class LlamaCPP(LLMInterface):
    """Local LLM engine with dual llama-server / in-process execution."""
    _MODEL_CACHE = {}
    _MODEL_LOCK = threading.Lock()
    _INFERENCE_LOCKS = {}
    _SERVER_HEALTH = {}  # url -> (expires_monotonic, available)
    _SERVER_HEALTH_LOCK = threading.Lock()
    _SERVER_PROBE_TTL = 15.0
    _SERVER_LOAD_WAIT = 120.0
    _SERVER_READ_TIMEOUT = 180.0

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_gpu_layers: Optional[int] = None,
        n_ctx: Optional[int] = None,
        n_threads: Optional[int] = None,
        n_batch: Optional[int] = None,
        n_ubatch: Optional[int] = None,
        flash_attn: Optional[bool] = None,
        type_k: Optional[str] = None,
        type_v: Optional[str] = None,
        f16_kv: Optional[bool] = None,
        server_url: Optional[str] = None,
    ):
        self.model_path = resolve_model_path(model_path or config.LLAMA_MODEL_PATH)
        self.model = to_model_id(self.model_path) or os.path.basename(self.model_path) or "local-gguf"
        self.n_gpu_layers = config.LLAMA_CPP_PARAMS.get("n_gpu_layers", 999) if n_gpu_layers is None else n_gpu_layers
        self.n_ctx = config.LOCAL_MODEL_PARAMS.get("num_ctx", 16384) if n_ctx is None else n_ctx
        self.n_threads = config.LLAMA_CPP_PARAMS.get("n_threads", 12) if n_threads is None else n_threads
        self.n_batch = config.LLAMA_CPP_PARAMS.get("n_batch", 512) if n_batch is None else n_batch
        self.n_ubatch = config.LLAMA_CPP_PARAMS.get("n_ubatch", 256) if n_ubatch is None else n_ubatch
        self.flash_attn = config.LLAMA_CPP_PARAMS.get("flash_attn", True) if flash_attn is None else flash_attn
        self.type_k = config.LLAMA_CPP_PARAMS.get("type_k", "q8_0") if type_k is None else type_k
        self.type_v = config.LLAMA_CPP_PARAMS.get("type_v", "q8_0") if type_v is None else type_v
        self.f16_kv = config.LLAMA_CPP_PARAMS.get("f16_kv", False) if f16_kv is None else f16_kv
        self.prompt_template = config.LLAMA_PROMPT_TEMPLATE
        self.server_url = (server_url or getattr(config, "LLAMA_SERVER_URL", "http://127.0.0.1:8080")).rstrip("/")
        self.last_usage = {}

        self._cache_key = (
            self.model_path,
            int(self.n_gpu_layers),
            int(self.n_ctx),
            int(self.n_threads),
            int(self.n_batch),
            int(self.n_ubatch),
            bool(self.flash_attn),
            str(self.type_k),
            str(self.type_v),
            bool(self.f16_kv),
            self.prompt_template,
        )

    def is_server_available(self, refresh: bool = False) -> bool:
        """Return whether a llama-server answers at ``server_url``.

        The probe result is cached per URL for ``_SERVER_PROBE_TTL`` seconds so
        generation calls do not pay an HTTP round-trip each time. A server that
        is still loading weights (HTTP 503) counts as present: requests wait for
        it instead of loading a second copy of the model in-process.
        """
        if not self.server_url:
            return False
        now = time.monotonic()
        with self._SERVER_HEALTH_LOCK:
            cached = self._SERVER_HEALTH.get(self.server_url)
        if cached and not refresh and cached[0] > now:
            return cached[1]
        available = False
        try:
            req = urllib.request.Request(f"{self.server_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8") or "{}")
                available = resp.status == 200 and data.get("status", "ok") == "ok"
        except urllib.error.HTTPError as he:
            available = he.code == 503
        except Exception:
            available = False
        with self._SERVER_HEALTH_LOCK:
            self._SERVER_HEALTH[self.server_url] = (now + self._SERVER_PROBE_TTL, available)
        return available

    def _mark_server_down(self) -> None:
        with self._SERVER_HEALTH_LOCK:
            self._SERVER_HEALTH[self.server_url] = (time.monotonic() + self._SERVER_PROBE_TTL, False)

    @property
    def llm(self):
        """In-process Llama instance fallback."""
        with self._MODEL_LOCK:
            cached = self._MODEL_CACHE.get(self._cache_key)
            if cached is not None:
                return cached

            if Llama is None:
                raise RuntimeError(
                    "llama-cpp-python is not installed. Run: pip install llama-cpp-python"
                )
            if not os.path.isfile(self.model_path):
                raise RuntimeError(
                    f"GGUF model file not found: {self.model_path}. "
                    "Set LLAMA_MODEL_PATH or LLAMA_MODELS_DIR correctly."
                )

            logger.info(
                "Loading GGUF model in-process with optimizations",
                extra={
                    "model": self.model,
                    "n_gpu_layers": self.n_gpu_layers,
                    "n_ctx": self.n_ctx,
                    "n_batch": self.n_batch,
                    "n_ubatch": self.n_ubatch,
                    "flash_attn": self.flash_attn,
                    "type_k": self.type_k,
                    "type_v": self.type_v,
                },
            )

            kwargs = {
                "model_path": self.model_path,
                "n_gpu_layers": self.n_gpu_layers,
                "n_ctx": self.n_ctx,
                "n_threads": self.n_threads,
                "n_batch": self.n_batch,
                "verbose": False,
            }
            if hasattr(Llama, "__init__"):
                import inspect
                sig = inspect.signature(Llama.__init__)
                if "n_ubatch" in sig.parameters:
                    kwargs["n_ubatch"] = self.n_ubatch
                if "flash_attn" in sig.parameters:
                    kwargs["flash_attn"] = self.flash_attn
                if "type_k" in sig.parameters:
                    resolved_k = _resolve_ggml_type(self.type_k)
                    if resolved_k is not None:
                        kwargs["type_k"] = resolved_k
                if "type_v" in sig.parameters:
                    resolved_v = _resolve_ggml_type(self.type_v)
                    if resolved_v is not None:
                        kwargs["type_v"] = resolved_v
                if "f16_kv" in sig.parameters and self.f16_kv:
                    kwargs["f16_kv"] = self.f16_kv

            llm = Llama(**kwargs)
            self._MODEL_CACHE[self._cache_key] = llm
            self._INFERENCE_LOCKS[self._cache_key] = threading.Lock()
            return llm

    @property
    def inference_lock(self):
        lock = self._INFERENCE_LOCKS.get(self._cache_key)
        if lock is not None:
            return lock
        _ = self.llm
        return self._INFERENCE_LOCKS[self._cache_key]

    @staticmethod
    def _schema_instruction(schema: dict) -> str:
        return (
            "You MUST respond with ONLY valid JSON matching this schema. "
            "No additional text, no thoughts, and no markdown fences.\n"
            f"Schema:\n{json.dumps(schema, ensure_ascii=False, indent=2)}"
        )

    def _format_prompt(
        self,
        prompt: str,
        system: str = "",
        schema: Optional[dict] = None,
    ) -> str:
        system_text = (system or "").strip()
        if schema:
            schema_text = self._schema_instruction(schema)
            system_text = f"{system_text}\n\n{schema_text}".strip() if system_text else schema_text
        user_text = (prompt or "").strip()

        if self.prompt_template == "chatml":
            parts = []
            if system_text:
                parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
            parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        if self.prompt_template == "llama3":
            parts = []
            if system_text:
                parts.append(
                    "<|start_header_id|>system<|end_header_id|>\n\n"
                    f"{system_text}<|eot_id|>"
                )
            parts.append(
                "<|start_header_id|>user<|end_header_id|>\n\n"
                f"{user_text}<|eot_id|>"
            )
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return "".join(parts)

        merged = user_text
        if system_text:
            merged = f"{system_text}\n\n{user_text}".strip()
        return f"<s>[INST] {merged} [/INST]"

    def _build_generation_kwargs(
        self,
        prompt: str,
        system: str = "",
        schema: Optional[dict] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> dict:
        prompt_text = self._format_prompt(prompt=prompt, system=system, schema=schema)
        max_out = max_tokens
        if max_out is None:
            max_out = (
                config.LOCAL_MODEL_PARAMS.get("structured_max_tokens", 1536)
                if schema
                else config.LOCAL_MODEL_PARAMS.get("max_tokens", 2048)
            )

        temp = temperature
        if temp is None:
            temp = 0.2 if schema else config.LOCAL_MODEL_PARAMS.get("temperature", 0.75)

        top_p = 0.85 if schema else config.LOCAL_MODEL_PARAMS.get("top_p", 0.9)
        min_p = 0.0 if schema else config.LOCAL_MODEL_PARAMS.get("min_p", 0.05)

        kwargs = {
            "prompt": prompt_text,
            "max_tokens": max(1, int(max_out)),
            "temperature": float(temp),
            "top_p": float(top_p),
            "stream": stream,
        }
        if min_p > 0:
            kwargs["min_p"] = float(min_p)

        if self.prompt_template == "chatml":
            kwargs["stop"] = ["<|im_end|>", "<|end_of_text|>", "<|eot_id|>", "</s>"]
        elif self.prompt_template == "llama3":
            kwargs["stop"] = ["<|eot_id|>", "<|end_of_text|>"]
        else:
            kwargs["stop"] = ["</s>", "[/INST]"]
        return kwargs

    def _server_payload(self, prompt, system, schema, temperature, max_tokens):
        system_text = (system or "").strip()
        if schema:
            schema_inst = self._schema_instruction(schema)
            system_text = f"{system_text}\n\n{schema_inst}".strip() if system_text else schema_inst

        messages = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": (prompt or "").strip()})

        temp = temperature
        if temp is None:
            temp = 0.2 if schema else config.LOCAL_MODEL_PARAMS.get("temperature", 0.75)
        max_out = max_tokens
        if max_out is None:
            max_out = (
                config.LOCAL_MODEL_PARAMS.get("structured_max_tokens", 1536)
                if schema
                else config.LOCAL_MODEL_PARAMS.get("max_tokens", 2048)
            )

        # Router-mode llama-servers (--models-dir + presets) require a model
        # field; a dedicated single-model server ignores it. Strip the .gguf
        # suffix so the id matches the router's preset name.
        payload = {
            "model": self.model.removesuffix(".gguf"),
            "messages": messages,
            "temperature": float(temp),
            "top_p": 0.85 if schema else float(config.LOCAL_MODEL_PARAMS.get("top_p", 0.9)),
            "min_p": 0.0 if schema else float(config.LOCAL_MODEL_PARAMS.get("min_p", 0.05)),
            "max_tokens": max(1, int(max_out)),
            "stop": ["<|im_end|>", "<|end_of_text|>", "<|eot_id|>", "</s>"],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if schema:
            # Grammar-constrained JSON. Agents sometimes pass an example object
            # rather than a real JSON Schema; only forward real schemas.
            response_format = {"type": "json_object"}
            if isinstance(schema.get("type"), str):
                response_format["schema"] = schema
            payload["response_format"] = response_format
        return payload

    def prepare_for_generation(self, on_status=None, should_cancel=None):
        """Check the actual model, rather than mistaking a healthy router for ready weights.

        Router loading is requested through its asynchronous management endpoint,
        then polled with short timeouts so Stop works before any scene tokens exist.
        Dedicated servers and older servers without router metadata keep their
        existing generation behavior.
        """
        model_id = self.model.removesuffix(".gguf")

        def check_cancel():
            self._raise_if_cancelled()
            if should_cancel and should_cancel():
                from pipeline.errors import PipelineCancelledError
                raise PipelineCancelledError("Stopped while waiting for the local model")

        def report(phase, message, **details):
            if on_status:
                on_status(phase, message, model=model_id, **details)

        def fetch(path, body=None):
            request = urllib.request.Request(self.server_url + path,
                                             data=json.dumps(body).encode() if body is not None else None,
                                             headers={"Content-Type": "application/json"} if body is not None else {})
            with urllib.request.urlopen(request, timeout=3) as response:
                return json.loads(response.read() or b"{}")

        check_cancel()
        report("initializing_model", f"Checking local model {model_id}…")
        try:
            properties = fetch("/props")
        except (urllib.error.URLError, TimeoutError, ValueError):
            # A missing router-management API is normal for other compatible servers.
            return
        if properties.get("role") != "router":
            return
        started = time.monotonic()
        requested = False
        while True:
            check_cancel()
            try:
                candidates = fetch("/models").get("data", [])
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                raise LocalModelNotReadyError(f"Could not check local model {model_id}. Check llama-server at {self.server_url}, then resume.") from exc
            selected = next((item for item in candidates if item.get("id") == model_id or model_id in (item.get("aliases") or [])), None)
            if selected is None:
                raise LocalModelNotReadyError(f"Local model {model_id} is not listed by llama-server. Check its preset name and GGUF path, then resume.")
            state = selected.get("status") or {}
            value = state.get("value", "unknown")
            if value in ("loaded", "sleeping"):
                report("model_ready", f"Local model {model_id} is ready.", model_state=value)
                return
            # On a local router a preset without a real weight binding starts
            # another empty router and remains 'loading' forever.
            host = urllib.parse.urlparse(self.server_url).hostname
            args = state.get("args") or []
            preset = state.get("preset") or ""
            bound = any(arg in ("-m", "--model", "-hf", "--hf-repo", "--model-url") or
                        str(arg).startswith(("--model=", "--hf-repo=", "--model-url=")) for arg in args)
            bound = bound or bool(re.search(r"(?m)^\s*(?:model|hf-repo|model-url)\s*=\s*\S+", preset))
            if host in ("localhost", "127.0.0.1", "::1") and selected.get("source") == "preset" and not bound:
                if not os.path.isfile(self.model_path):
                    target = os.path.realpath(self.model_path)
                    raise LocalModelNotReadyError(f"Local model weights are missing: {target}. Restore the GGUF file and set its model path in the {model_id} llama-server preset, then resume.")
                raise LocalModelNotReadyError(f"The {model_id} llama-server preset has no model file configured. Set model = {self.model_path} in the preset, then resume after the server is ready.")
            if state.get("failed"):
                raise LocalModelNotReadyError(f"Local model {model_id} failed to load (exit code {state.get('exit_code', 'unknown')}). Check llama-server diagnostics for the model path or GPU-memory error, then resume.")
            elapsed = time.monotonic() - started
            if elapsed >= self._SERVER_LOAD_WAIT:
                raise LocalModelNotReadyError(f"Local model {model_id} is still {value} after {int(self._SERVER_LOAD_WAIT)} seconds. Check llama-server diagnostics and its GGUF path, then resume when it is ready.")
            report("waiting_for_model", f"Waiting for local model {model_id} to load ({int(elapsed)}s)…",
                   model_state=value, wait_seconds=round(elapsed, 1))
            if value in ("unloaded", "downloaded") and not requested:
                try:
                    fetch("/models/load", {"model": model_id})
                except urllib.error.HTTPError as exc:
                    if exc.code != 400:  # Another request may have started the same load.
                        raise LocalModelNotReadyError(f"Could not start local model {model_id}. Check llama-server diagnostics, then resume.") from exc
                    exc.close()
                except (urllib.error.URLError, TimeoutError) as exc:
                    raise LocalModelNotReadyError(f"Local model {model_id} did not acknowledge loading. Check llama-server diagnostics, then resume.") from exc
                requested = True
            end = time.monotonic() + 1
            while time.monotonic() < end:
                check_cancel()
                time.sleep(min(0.1, max(0, end - time.monotonic())))

    def _open_server_stream(self, payload: dict):
        """POST to llama-server and return the open streaming response.

        Waits (cancellably) while the server is loading weights. Raises
        ``LlamaServerUnreachable`` only for connection-level failures, which is
        the one case where an in-process fallback is safe.
        """
        url = f"{self.server_url}/v1/chat/completions"
        deadline = time.monotonic() + self._SERVER_LOAD_WAIT
        while True:
            self._raise_if_cancelled()
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                return urllib.request.urlopen(req, timeout=self._SERVER_READ_TIMEOUT)
            except urllib.error.HTTPError as he:
                if he.code == 503 and time.monotonic() < deadline:
                    he.close()
                    self._sleep_interruptible(1.0)
                    continue
                if he.code == 400 and "response_format" in payload:
                    he.close()
                    logger.warning("llama-server rejected response_format; retrying with prompt-only JSON")
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    continue
                raise
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                    raise LocalModelNotReadyError(f"Local model {self.model} did not respond before the server timeout. Check llama-server loading and queue diagnostics, then resume.") from e
                self._mark_server_down()
                raise LlamaServerUnreachable(f"llama-server at {self.server_url} is unreachable: {e}") from e

    def _iter_server_stream(self, prompt, system, schema, temperature, max_tokens):
        """Yield text chunks from llama-server, checking for cancellation per chunk."""
        payload = self._server_payload(prompt, system, schema, temperature, max_tokens)
        self.last_usage = {}
        resp = self._open_server_stream(payload)
        finished = False
        try:
            for raw_line in resp:
                self._raise_if_cancelled()
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    finished = True
                    break
                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    self.last_usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices and choices[0].get("finish_reason"):
                    finished = True
                text = (choices[0].get("delta") or {}).get("content") if choices else None
                if text:
                    yield text
        finally:
            resp.close()
        if not finished:
            self._mark_server_down()
            raise RuntimeError("llama-server stream ended before completion (server crashed or restarted?)")

    def _generate_server(self, prompt, system="", schema=None, temperature=None, max_tokens=None) -> LLMResponse:
        """Collect a full llama-server response (streamed internally so Stop works)."""
        started = time.time()
        payload_preview = self._server_payload(prompt, system, schema, temperature, max_tokens)
        log_kwargs = {
            "provider": "llama.cpp", "model": self.model, "prompt": prompt, "system": system,
            "max_tokens": payload_preview["max_tokens"], "temperature": payload_preview["temperature"],
        }
        try:
            content = "".join(self._iter_server_stream(prompt, system, schema, temperature, max_tokens))
            if not content.strip():
                raise RuntimeError(f"llama-server returned empty response for '{self.model}'")
        except Exception as e:
            log_llm_call(error=e, latency=time.time() - started, **log_kwargs)
            raise
        usage = dict(self.last_usage)
        log_llm_call(response=content, latency=time.time() - started, usage=usage, **log_kwargs)
        return LLMResponse(content=content, model=self.model, provider="llama.cpp", usage=usage, raw=None)

    def generate(
        self,
        prompt: str,
        system: str = "",
        schema: Optional[dict] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
    ) -> LLMResponse:
        self._raise_if_cancelled()

        # Prefer llama-server (shared prefix KV cache). Fall back to in-process
        # inference only when the server cannot be reached at all; other errors
        # propagate so a second model is never loaded while the server owns VRAM.
        if self.is_server_available():
            try:
                return self._generate_server(prompt, system, schema, temperature, max_tokens)
            except LlamaServerUnreachable as e:
                logger.warning("%s; falling back to in-process llama.cpp", e)

        if stream:
            content = "".join(self._iter_in_process(prompt, system, schema, temperature, max_tokens))
            return LLMResponse(content=content, model=self.model, provider="llama.cpp", usage={}, raw=None)

        kwargs = self._build_generation_kwargs(
            prompt=prompt,
            system=system,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        started = time.time()
        logger.info(
            "llama.cpp in-process generation started",
            extra={
                "model": self.model,
                "prompt_chars": len(str(kwargs.get("prompt", ""))),
                "max_tokens": kwargs.get("max_tokens"),
                "temperature": kwargs.get("temperature"),
            },
        )
        try:
            with self.inference_lock:
                response = self.llm(**kwargs)
            elapsed = time.time() - started
            usage = response.get("usage", {})
            choice = (response.get("choices") or [{}])[0]
            content = choice.get("text", "")
            if not content.strip():
                raise RuntimeError(
                    f"llama.cpp returned empty output for '{self.model}'. "
                    "Check quantization and context limits."
                )
            log_llm_call(
                provider="llama.cpp",
                model=self.model,
                prompt=prompt,
                system=system,
                response=content,
                latency=elapsed,
                usage=usage,
                max_tokens=kwargs.get("max_tokens"),
                temperature=kwargs.get("temperature"),
            )
            return LLMResponse(
                content=content,
                model=self.model,
                provider="llama.cpp",
                usage=usage,
                raw=response,
            )
        except Exception as e:
            elapsed = time.time() - started
            log_llm_call(
                provider="llama.cpp",
                model=self.model,
                prompt=prompt,
                system=system,
                error=e,
                latency=elapsed,
                max_tokens=kwargs.get("max_tokens"),
                temperature=kwargs.get("temperature"),
            )
            raise

    def _iter_in_process(self, prompt, system, schema, temperature, max_tokens):
        kwargs = self._build_generation_kwargs(
            prompt=prompt,
            system=system,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        with self.inference_lock:
            for chunk in self.llm(**kwargs):
                self._raise_if_cancelled()
                choices = chunk.get("choices") or []
                text = choices[0].get("text", "") if choices else ""
                if text:
                    yield text

    def generate_streaming(
        self,
        prompt: str,
        system: str = "",
        schema: Optional[dict] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        self._raise_if_cancelled()

        if self.is_server_available():
            try:
                # LlamaServerUnreachable is only raised before the first token,
                # so a fallback can never duplicate already-streamed prose.
                yield from self._iter_server_stream(prompt, system, schema, temperature, max_tokens)
                return
            except LlamaServerUnreachable as e:
                logger.warning("%s; falling back to in-process stream", e)

        yield from self._iter_in_process(prompt, system, schema, temperature, max_tokens)

    def is_available(self) -> bool:
        if self.is_server_available():
            return True
        try:
            _ = self.llm
            return True
        except Exception as e:
            logger.error(f"[llama.cpp] Availability check failed: {e}")
            return False

    def get_name(self) -> str:
        # Stable across server/in-process mode: ResilientModel hashes this into
        # checkpoint keys, so it must not change with server availability.
        return f"llama.cpp ({self.model})"
