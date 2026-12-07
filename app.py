"""
Story Teller — Web UI Server
Flask application with REST API and Server-Sent Events for live generation.
"""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["DISABLE_TQDM"] = "1"
os.environ["TQDM_DISABLE"] = "1"
import sys
import json
import threading
import queue
import logging
import re
import time
import uuid
import activity
from collections import deque
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, request, jsonify, Response
import config
from pipeline.orchestrator import PipelineOrchestrator, normalize_project_name
from pipeline.premise_architect import PremiseArchitect
from pipeline.gemini_combiner import combine_chapters, analyze_and_polish, generate_whole_story
from pipeline.errors import PipelineCancelledError
from pipeline.project_lock import ProjectBusy, ProjectClaimDict, ProjectClaimSet, project_busy
from models.base import ModelUnavailableError, RateLimitExhaustedError, QuotaExhaustedError
from models.groq_model import GroqModel, GroqKeyManager
from models.gemini_model import GeminiModel, GeminiKeyManager
from models.openrouter_model import OpenRouterModel, OpenRouterKeyManager
from models.llm import LlamaCPP, list_gguf_models, resolve_model_path, to_model_id
from vision.router import vision_bp
from web import env_store, routes_system, routes_projects, routes_generation, routes_combine, routes_manga, routes_story_pages, routes_activity, routes_local_manga, routes_manga_library
from web import routes_agent_authoring
import logger as sys_logger

sys_logger.init_logging()
logger = sys_logger.get_logger("api")


class _EventSubscription:
    def __init__(self, channel, cursor=None):
        self.channel = channel
        self.cursor = channel._base_index if cursor is None else cursor

    def get(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.channel._condition:
            while True:
                self.cursor = max(self.cursor, self.channel._base_index)
                offset = self.cursor - self.channel._base_index
                if offset < len(self.channel._messages):
                    message = self.channel._messages[offset]
                    self.cursor += 1
                    return message
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise queue.Empty
                self.channel._condition.wait(remaining)


class _EventChannel:
    """Broadcast live events while keeping a bounded, rolling replay history.

    Reading doesn't consume another subscriber's events. When replay fills,
    expire its oldest entry instead of rejecting every subsequent live event.
    A subscriber that falls behind the replay window resumes at its start.
    """
    def __init__(self, maxsize=0):
        self.maxsize = max(1, int(maxsize or 100))
        self._messages = deque()
        self._base_index = 0
        self._stream_id = uuid.uuid4().hex
        self._condition = threading.Condition()
        self._compat_subscription = None

    def subscribe(self, last_event_id=None):
        with self._condition:
            cursor = self._base_index
            if last_event_id:
                stream_id, separator, index = str(last_event_id).partition(":")
                if separator and stream_id == self._stream_id:
                    try:
                        cursor = max(self._base_index, min(
                            int(index), self._base_index + len(self._messages),
                        ))
                    except ValueError:
                        pass
            return _EventSubscription(self, cursor)

    def put_nowait(self, message):
        with self._condition:
            if len(self._messages) >= self.maxsize:
                self._messages.popleft()
                self._base_index += 1
            self._messages.append(message)
            self._condition.notify_all()

    def get_nowait(self):
        with self._condition:
            if not self._messages:
                raise queue.Empty
            self._base_index += 1
            return self._messages.popleft()

    def clear(self):
        with self._condition:
            self._base_index += len(self._messages)
            self._messages.clear()

    def get(self, timeout=None):
        if self._compat_subscription is None:
            self._compat_subscription = self.subscribe()
        return self._compat_subscription.get(timeout)

# Global state for active generation
_active_pipelines = ProjectClaimDict(lambda: config.PROJECTS_DIR)
_event_queues = {}
_cancel_requests = set()
_generation_lock = threading.Lock()
_selected_local_model_path = resolve_model_path(config.LLAMA_MODEL_PATH)
_initial_backend_mode = os.getenv(
    "BACKEND_MODE",
    "hybrid" if config.USE_CLOUD_MODEL else ("groq" if config.GROQ_API_KEY else "local"),
).strip().lower()
if _initial_backend_mode not in {"local", "hybrid", "groq", "gemini", "openrouter"}:
    _initial_backend_mode = "groq" if config.GROQ_API_KEY else "local"
config.USE_CLOUD_MODEL = _initial_backend_mode == "hybrid"
if _initial_backend_mode == "gemini":
    _selected_backend = "gemini"
elif _initial_backend_mode == "groq":
    _selected_backend = "groq"
elif _initial_backend_mode == "openrouter":
    _selected_backend = "openrouter"
else:
    _selected_backend = "local"
_model_health_cache = {}
_combine_queues = {}
_active_combines = ProjectClaimDict(lambda: config.PROJECTS_DIR)
_combine_results = {}
_combine_cancel_requests = set()
_manual_sessions = ProjectClaimDict(lambda: config.PROJECTS_DIR)  # project_name -> session
_maintenance_projects = ProjectClaimSet(lambda: config.PROJECTS_DIR)
_CHAPTER_FILE_RE = re.compile(r"^chapter_(\d{3,})\.md$")
_GROQ_MODEL_OPTION = "__groq_api__"
_GEMINI_MODEL_OPTION = "__gemini_api__"
_OPENROUTER_MODEL_OPTION = "__openrouter_api__"
_ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
_SENSITIVE_SETTING_KEYS = {
    "GROQ_API_KEY", "GROQ_API_KEYS",
    "GEMINI_API_KEY", "GEMINI_API_KEYS",
    "OPENROUTER_API_KEY", "OPENROUTER_API_KEYS",
}
_REDACTED_VALUE = "********"

# Editable settings exposed by /api/settings. Defaults are sourced from
# `config` so the UI can never drift from the actual runtime configuration.
_SETTING_DEFS = {
    "BACKEND_MODE": {"type": "str", "default": "local"},
    "GROQ_API_KEY": {"type": "str", "default": ""},
    "GROQ_API_KEYS": {"type": "str", "default": ""},
    "GROQ_MODEL": {"type": "str", "default": config.GROQ_MODEL},
    "GEMINI_API_KEY": {"type": "str", "default": ""},
    "GEMINI_API_KEYS": {"type": "str", "default": ""},
    "GEMINI_MODEL": {"type": "str", "default": config.GEMINI_MODEL},
    "OPENROUTER_API_KEY": {"type": "str", "default": ""},
    "OPENROUTER_API_KEYS": {"type": "str", "default": ""},
    "OPENROUTER_MODEL": {"type": "str", "default": config.OPENROUTER_MODEL},
    "OPENROUTER_MIN_REQUEST_INTERVAL": {
        "type": "float", "default": config.OPENROUTER_MIN_REQUEST_INTERVAL,
    },
    "USE_CLOUD_MODEL": {"type": "bool", "default": False},
    "KEY_ROTATION_STRATEGY": {"type": "str", "default": getattr(config, "KEY_ROTATION_STRATEGY", "round_robin")},
    "GEMINI_ROTATE_ON_RATE_LIMIT": {"type": "bool", "default": getattr(config, "GEMINI_ROTATE_ON_RATE_LIMIT", True)},
    "GEMINI_PROACTIVE_ROTATION": {"type": "bool", "default": getattr(config, "GEMINI_PROACTIVE_ROTATION", False)},
    "OPENROUTER_ROTATE_ON_RATE_LIMIT": {"type": "bool", "default": getattr(config, "OPENROUTER_ROTATE_ON_RATE_LIMIT", True)},
    "OPENROUTER_PROACTIVE_ROTATION": {"type": "bool", "default": getattr(config, "OPENROUTER_PROACTIVE_ROTATION", False)},
    "LLAMA_MODELS_DIR": {"type": "str", "default": config.LLAMA_MODELS_DIR},
    "LLAMA_MODEL_PATH": {"type": "str", "default": config.LLAMA_MODEL_PATH},
    "LLAMA_PROMPT_TEMPLATE": {"type": "str", "default": config.LLAMA_PROMPT_TEMPLATE},
    "LLAMA_N_GPU_LAYERS": {"type": "int", "default": config.LLAMA_CPP_PARAMS["n_gpu_layers"]},
    "LLAMA_N_BATCH": {"type": "int", "default": config.LLAMA_CPP_PARAMS["n_batch"]},
    "LLAMA_N_UBATCH": {"type": "int", "default": config.LLAMA_CPP_PARAMS.get("n_ubatch", 256)},
    "LLAMA_N_THREADS": {"type": "int", "default": config.LLAMA_CPP_PARAMS["n_threads"]},
    "LLAMA_FLASH_ATTN": {"type": "bool", "default": config.LLAMA_CPP_PARAMS.get("flash_attn", True)},
    "LLAMA_TYPE_K": {"type": "str", "default": config.LLAMA_CPP_PARAMS.get("type_k", "q8_0")},
    "LLAMA_TYPE_V": {"type": "str", "default": config.LLAMA_CPP_PARAMS.get("type_v", "q8_0")},
    "LLAMA_F16_KV": {"type": "bool", "default": config.LLAMA_CPP_PARAMS["f16_kv"]},
    "LLAMA_SERVER_URL": {"type": "str", "default": getattr(config, "LLAMA_SERVER_URL", "http://127.0.0.1:8080")},
    "COMFYUI_URL": {"type": "str", "default": config.COMFYUI_URL},
    "LOCAL_NUM_CTX": {"type": "int", "default": config.LOCAL_MODEL_PARAMS["num_ctx"]},
    "LOCAL_MIN_P": {"type": "float", "default": config.LOCAL_MODEL_PARAMS.get("min_p", 0.05)},
    "LOCAL_TEMPERATURE": {"type": "float", "default": config.LOCAL_MODEL_PARAMS["temperature"]},
    "LOCAL_TOP_P": {"type": "float", "default": config.LOCAL_MODEL_PARAMS["top_p"]},
    "LOCAL_MAX_TOKENS": {"type": "int", "default": config.LOCAL_MODEL_PARAMS["max_tokens"]},
    "LOCAL_STRUCTURED_MAX_TOKENS": {
        "type": "int", "default": config.LOCAL_MODEL_PARAMS["structured_max_tokens"],
    },
    "CLOUD_TEMPERATURE": {"type": "float", "default": config.CLOUD_MODEL_PARAMS["temperature"]},
    "CLOUD_TOP_P": {"type": "float", "default": config.CLOUD_MODEL_PARAMS["top_p"]},
    "CLOUD_MAX_TOKENS": {"type": "int", "default": config.CLOUD_MODEL_PARAMS["max_tokens"]},
    "GROQ_MIN_REQUEST_INTERVAL": {"type": "float", "default": config.GROQ_MIN_REQUEST_INTERVAL},
    "GROQ_RATE_LIMIT_BUFFER": {"type": "float", "default": config.GROQ_RATE_LIMIT_BUFFER},
    "GROQ_ROTATE_ON_RATE_LIMIT": {"type": "bool", "default": config.GROQ_ROTATE_ON_RATE_LIMIT},
    "GROQ_CONTINUATION_ATTEMPTS": {"type": "int", "default": config.GROQ_CONTINUATION_ATTEMPTS},
    "GROQ_TPM_LIMIT": {"type": "int", "default": config.GROQ_TPM_LIMIT},
    "GROQ_TPM_WINDOW_SECONDS": {"type": "float", "default": config.GROQ_TPM_WINDOW_SECONDS},
    "GROQ_TPM_SAFETY_MARGIN": {"type": "float", "default": config.GROQ_TPM_SAFETY_MARGIN},
    "GROQ_TPM_RESERVE_DEFAULT": {"type": "int", "default": config.GROQ_TPM_RESERVE_DEFAULT},
    "GROQ_TPM_PACING": {"type": "bool", "default": config.GROQ_TPM_PACING},
    "GROQ_PROACTIVE_ROTATION": {"type": "bool", "default": config.GROQ_PROACTIVE_ROTATION},
    "HYBRID_ROUTING": {"type": "bool", "default": config.HYBRID_ROUTING},
    "RETRY_BASE_DELAY": {"type": "float", "default": config.RETRY_BASE_DELAY},
    "RETRY_MAX_DELAY": {"type": "float", "default": config.RETRY_MAX_DELAY},
    "RETRY_BACKOFF_FACTOR": {"type": "float", "default": config.RETRY_BACKOFF_FACTOR},
    "WORDS_PER_SCENE_MIN": {"type": "int", "default": config.WORDS_PER_SCENE_MIN},
    "WORDS_PER_SCENE_MAX": {"type": "int", "default": config.WORDS_PER_SCENE_MAX},
    "MIN_SCENE_WORDS": {"type": "int", "default": config.MIN_SCENE_WORDS},
    "MAX_SCENE_ITERATIONS": {"type": "int", "default": config.MAX_SCENE_ITERATIONS},
    "BEST_OF_N_KEY_SCENES": {"type": "int", "default": config.BEST_OF_N_KEY_SCENES},
    "BEST_OF_N_NORMAL_SCENES": {"type": "int", "default": config.BEST_OF_N_NORMAL_SCENES},
    "MAX_PIPELINE_STEPS": {"type": "int", "default": config.MAX_PIPELINE_STEPS},
    "MAX_TOKEN_BUDGET": {"type": "int", "default": config.MAX_TOKEN_BUDGET},
    "TOP_K_RETRIEVAL": {"type": "int", "default": config.TOP_K_RETRIEVAL},
    "CONTEXT_TOKEN_BUDGET": {"type": "int", "default": config.CONTEXT_TOKEN_BUDGET},
    "SSE_QUEUE_MAXSIZE": {"type": "int", "default": config.SSE_QUEUE_MAXSIZE},
    "FLASK_HOST": {"type": "str", "default": config.FLASK_HOST},
    "FLASK_PORT": {"type": "int", "default": config.FLASK_PORT},
    "FLASK_DEBUG": {"type": "bool", "default": config.FLASK_DEBUG},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_event(event_type: str, data=None) -> dict:
    data = data if data is not None else {}
    agent = data.get("agent") if isinstance(data, dict) else None
    content = (
        data
        if isinstance(data, str)
        else (
            data.get("content")
            or data.get("step")
            or data.get("error")
            or ""
        )
        if isinstance(data, dict)
        else ""
    )
    payload = {
        "type": event_type,
        "agent": agent,
        "content": content,
        "timestamp": _now_iso(),
        "payload": data,
        # Compatibility for current frontend
        "event": event_type,
        "data": data,
    }
    return payload


def _list_local_models() -> list:
    return list_gguf_models()


def _probe_local_model(model: str, force: bool = False) -> tuple[bool, str]:
    """Quick runtime probe to detect unavailable GGUF models."""
    resolved = resolve_model_path(model)
    model_key = to_model_id(resolved)
    cached = _model_health_cache.get(model_key)
    if (not force) and cached is not None:
        return cached

    try:
        probe = LlamaCPP(model_path=resolved)
        if not probe.is_available():
            result = (
                False,
                f"Model '{model_key}' could not be loaded by llama.cpp. "
                "Check that the GGUF file is valid and your llama-cpp-python build supports your hardware.",
            )
            _model_health_cache[model_key] = result
            return result
    except Exception as e:
        result = (False, f"llama.cpp probe failed for '{model_key}': {e}")
        _model_health_cache[model_key] = result
        return result

    result = (True, "")
    _model_health_cache[model_key] = result
    return result


def _queue_event(eq: queue.Queue, message: dict, force: bool = False) -> bool:
    event_type = message.get("type", "")
    if event_type in ("status", "error", "done", "combine_status", "combine_error", "combine_done", "chapter_complete", "agent_start", "agent_complete"):
        payload = message.get("payload")
        detail = payload if isinstance(payload, dict) else {}
        text = payload if isinstance(payload, str) else detail.get("step") or detail.get("error") or event_type.replace("_", " ")
        final = "failed" if "error" in event_type else detail.get("status", "done") if event_type in ("done", "combine_done") else None
        activity.progress(text, status=final, details={key: detail[key] for key in ("agent", "chapter_number", "scene", "words", "model") if key in detail})
    try:
        eq.put_nowait(message)
        return True
    except queue.Full:
        if not force:
            return False
        try:
            eq.get_nowait()
        except queue.Empty:
            pass
        try:
            eq.put_nowait(message)
            return True
        except queue.Full:
            return False


def _is_groq_selection(selected: str) -> bool:
    """Return True if the model selection string refers to Groq."""
    if not selected:
        return False
    s = selected.lower().strip()
    return s in (_GROQ_MODEL_OPTION, "groq") or s.startswith("groq:") or "groq" in s


def _groq_model_from_selection(selected: str) -> str:
    """Extract the Groq model ID from a selection string."""
    if not selected:
        return config.GROQ_MODEL
    if selected.startswith("groq:"):
        return selected.split(":", 1)[1]
    if selected == _GROQ_MODEL_OPTION or selected == "groq":
        return config.GROQ_MODEL
    return selected


def _is_gemini_selection(selected: str) -> bool:
    """Return True if the model selection string refers to Gemini."""
    if not selected:
        return False
    s = selected.lower().strip()
    return s in (_GEMINI_MODEL_OPTION, "gemini") or s.startswith("gemini:") or "gemini" in s


def _gemini_model_from_selection(selected: str) -> str:
    """Extract the Gemini model ID from a selection string."""
    if not selected:
        return config.GEMINI_MODEL
    if selected.startswith("gemini:"):
        return selected.split(":", 1)[1]
    if selected == _GEMINI_MODEL_OPTION or selected == "gemini":
        return config.GEMINI_MODEL
    return selected


def _is_openrouter_selection(selected: str) -> bool:
    """Return True if the model selection string refers to OpenRouter."""
    if not selected:
        return False
    s = selected.lower().strip()
    return s in (_OPENROUTER_MODEL_OPTION, "openrouter") or s.startswith("openrouter:") or "openrouter" in s


def _openrouter_model_from_selection(selected: str) -> str:
    """Extract the OpenRouter model ID from a selection string."""
    if not selected:
        return config.OPENROUTER_MODEL
    if selected.startswith("openrouter:"):
        return selected.split(":", 1)[1]
    if selected == _OPENROUTER_MODEL_OPTION or selected == "openrouter":
        return config.OPENROUTER_MODEL
    return selected


def _active_model_selection() -> str:
    if _selected_backend == "gemini":
        return f"gemini:{config.GEMINI_MODEL}"
    if _selected_backend == "openrouter":
        return f"openrouter:{config.OPENROUTER_MODEL}"
    if _selected_backend == "groq":
        return f"groq:{config.GROQ_MODEL}"
    if config.USE_CLOUD_MODEL:
        return "hybrid"
    return to_model_id(_selected_local_model_path)


def _get_llm_for_premise(requested_model=None):
    selected = (requested_model or "").strip() or _active_model_selection()
    if _is_groq_selection(selected):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set. Add it to .env before using Groq.")
        return GroqModel(model=_groq_model_from_selection(selected))
    if _is_gemini_selection(selected):
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY not set. Add it to .env before using Gemini.")
        return GeminiModel(model=_gemini_model_from_selection(selected))
    if _is_openrouter_selection(selected):
        if not config.OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY not set. Add it to .env before using OpenRouter.")
        return OpenRouterModel(model=_openrouter_model_from_selection(selected))
    if selected == "hybrid":
        if config.GROQ_API_KEY:
            return GroqModel(model=config.GROQ_MODEL)
    
    requested_model_path = resolve_model_path(selected)
    if not os.path.isfile(requested_model_path):
        raise RuntimeError(f"Local model not found at: {requested_model_path}")
    return LlamaCPP(model_path=requested_model_path)


def _handle_llm_exception(e: Exception, context_msg: str):
    if isinstance(e, ModelUnavailableError):
        logger.error("%s - Model unavailable: %s (status=%d, temporary=%s)", context_msg, e, e.status_code, e.is_temporary)
        return jsonify({
            "error": str(e),
            "error_type": "model_unavailable" if e.is_temporary else "model_not_found",
            "is_temporary": e.is_temporary,
            "status_code": e.status_code,
        }), e.status_code
    if isinstance(e, RateLimitExhaustedError):
        logger.error("%s - Rate limit exhausted: %s (wait=%.1fs, daily=%s)", context_msg, e, e.wait_seconds, e.is_daily)
        return jsonify({
            "error": str(e),
            "error_type": "rate_limit",
            "wait_seconds": e.wait_seconds,
            "is_daily": e.is_daily,
        }), 429
    if isinstance(e, QuotaExhaustedError):
        logger.error("%s - Quota exhausted: %s", context_msg, e)
        return jsonify({
            "error": str(e),
            "error_type": "quota_exhausted",
        }), 429
    logger.exception("%s: %s", context_msg, e)
    return jsonify({"error": str(e), "error_type": "internal_error"}), 500


def _active_generation_mode() -> str:
    if _selected_backend == "groq":
        return "groq"
    if _selected_backend == "gemini":
        return "gemini"
    if _selected_backend == "openrouter":
        return "openrouter"
    return "hybrid" if config.USE_CLOUD_MODEL else "local"


def _current_pipeline_kwargs() -> dict:
    kwargs = {"local_model": _selected_local_model_path}
    if _selected_backend == "groq":
        kwargs["backend"] = "groq"
        kwargs["groq_model"] = config.GROQ_MODEL
    elif _selected_backend == "gemini":
        kwargs["backend"] = "gemini"
        kwargs["gemini_model"] = config.GEMINI_MODEL
    elif _selected_backend == "openrouter":
        kwargs["backend"] = "openrouter"
        kwargs["openrouter_model"] = config.OPENROUTER_MODEL
    elif config.USE_CLOUD_MODEL:
        kwargs["groq_model"] = config.GROQ_MODEL
    return kwargs


_setting_to_env = env_store.setting_to_env


def _coerce_setting(key: str, value):
    spec = _SETTING_DEFS[key]
    kind = spec["type"]
    if value is None:
        value = ""
    if kind == "bool":
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return str(value).strip()


def _read_env_values() -> dict:
    return env_store.read_env_values(_ENV_PATH)


def _write_env_values(updates: dict) -> None:
    env_store.write_env_values(_ENV_PATH, updates)


def _apply_runtime_settings(settings: dict) -> None:
    global _selected_local_model_path, _selected_backend

    for key, value in settings.items():
        os.environ[key] = _setting_to_env(value)

    config.GROQ_API_KEY = settings.get("GROQ_API_KEY", config.GROQ_API_KEY)
    if "GROQ_API_KEYS" in settings or "GROQ_API_KEY" in settings:
        raw_keys = settings.get("GROQ_API_KEYS", ",".join(config.GROQ_API_KEYS))
        groq_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if config.GROQ_API_KEY and config.GROQ_API_KEY not in groq_keys:
            groq_keys.insert(0, config.GROQ_API_KEY)
        if not config.GROQ_API_KEY and groq_keys:
            config.GROQ_API_KEY = groq_keys[0]
        config.GROQ_API_KEYS = groq_keys
        GroqKeyManager.sync_keys(groq_keys)
    config.GROQ_MODEL = settings.get("GROQ_MODEL", config.GROQ_MODEL)

    config.GEMINI_API_KEY = settings.get("GEMINI_API_KEY", config.GEMINI_API_KEY)
    if "GEMINI_API_KEYS" in settings or "GEMINI_API_KEY" in settings:
        raw_keys = settings.get("GEMINI_API_KEYS", ",".join(getattr(config, "GEMINI_API_KEYS", [])))
        gemini_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if config.GEMINI_API_KEY and config.GEMINI_API_KEY not in gemini_keys:
            gemini_keys.insert(0, config.GEMINI_API_KEY)
        if not config.GEMINI_API_KEY and gemini_keys:
            config.GEMINI_API_KEY = gemini_keys[0]
        config.GEMINI_API_KEYS = gemini_keys
        GeminiKeyManager.sync_keys(gemini_keys)
    config.GEMINI_MODEL = settings.get("GEMINI_MODEL", config.GEMINI_MODEL)

    config.OPENROUTER_API_KEY = settings.get("OPENROUTER_API_KEY", config.OPENROUTER_API_KEY)
    if "OPENROUTER_API_KEYS" in settings or "OPENROUTER_API_KEY" in settings:
        raw_keys = settings.get("OPENROUTER_API_KEYS", ",".join(getattr(config, "OPENROUTER_API_KEYS", [])))
        or_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if config.OPENROUTER_API_KEY and config.OPENROUTER_API_KEY not in or_keys:
            or_keys.insert(0, config.OPENROUTER_API_KEY)
        if not config.OPENROUTER_API_KEY and or_keys:
            config.OPENROUTER_API_KEY = or_keys[0]
        config.OPENROUTER_API_KEYS = or_keys
        OpenRouterKeyManager.sync_keys(or_keys)
    config.OPENROUTER_MODEL = settings.get("OPENROUTER_MODEL", config.OPENROUTER_MODEL)
    config.OPENROUTER_MIN_REQUEST_INTERVAL = settings.get(
        "OPENROUTER_MIN_REQUEST_INTERVAL",
        config.OPENROUTER_MIN_REQUEST_INTERVAL,
    )
    config.USE_CLOUD_MODEL = bool(settings.get("USE_CLOUD_MODEL", config.USE_CLOUD_MODEL))

    if "KEY_ROTATION_STRATEGY" in settings:
        strat = settings["KEY_ROTATION_STRATEGY"]
        GroqKeyManager.rotator.strategy = strat
        GeminiKeyManager.rotator.strategy = strat
        OpenRouterKeyManager.rotator.strategy = strat

    config.LLAMA_MODELS_DIR = os.path.abspath(settings.get("LLAMA_MODELS_DIR", config.LLAMA_MODELS_DIR))
    config.LLAMA_MODEL_PATH = settings.get("LLAMA_MODEL_PATH", config.LLAMA_MODEL_PATH)
    config.LLAMA_PROMPT_TEMPLATE = settings.get("LLAMA_PROMPT_TEMPLATE", config.LLAMA_PROMPT_TEMPLATE).lower()
    config.LLAMA_CPP_PARAMS.update({
        "n_gpu_layers": settings.get("LLAMA_N_GPU_LAYERS", config.LLAMA_CPP_PARAMS["n_gpu_layers"]),
        "n_batch": settings.get("LLAMA_N_BATCH", config.LLAMA_CPP_PARAMS["n_batch"]),
        "n_ubatch": settings.get("LLAMA_N_UBATCH", config.LLAMA_CPP_PARAMS.get("n_ubatch", 256)),
        "n_threads": settings.get("LLAMA_N_THREADS", config.LLAMA_CPP_PARAMS["n_threads"]),
        "flash_attn": settings.get("LLAMA_FLASH_ATTN", config.LLAMA_CPP_PARAMS.get("flash_attn", True)),
        "type_k": settings.get("LLAMA_TYPE_K", config.LLAMA_CPP_PARAMS.get("type_k", "q8_0")),
        "type_v": settings.get("LLAMA_TYPE_V", config.LLAMA_CPP_PARAMS.get("type_v", "q8_0")),
        "f16_kv": settings.get("LLAMA_F16_KV", config.LLAMA_CPP_PARAMS["f16_kv"]),
    })
    if "LLAMA_SERVER_URL" in settings:
        config.LLAMA_SERVER_URL = str(settings["LLAMA_SERVER_URL"]).rstrip("/")
    if "COMFYUI_URL" in settings:
        config.COMFYUI_URL = str(settings["COMFYUI_URL"]).rstrip("/")
    config.LOCAL_MODEL_PARAMS.update({
        "num_ctx": settings.get("LOCAL_NUM_CTX", config.LOCAL_MODEL_PARAMS["num_ctx"]),
        "temperature": settings.get("LOCAL_TEMPERATURE", config.LOCAL_MODEL_PARAMS["temperature"]),
        "top_p": settings.get("LOCAL_TOP_P", config.LOCAL_MODEL_PARAMS["top_p"]),
        "min_p": settings.get("LOCAL_MIN_P", config.LOCAL_MODEL_PARAMS.get("min_p", 0.05)),
        "max_tokens": settings.get("LOCAL_MAX_TOKENS", config.LOCAL_MODEL_PARAMS["max_tokens"]),
        "structured_max_tokens": settings.get(
            "LOCAL_STRUCTURED_MAX_TOKENS",
            config.LOCAL_MODEL_PARAMS["structured_max_tokens"],
        ),
    })
    config.CLOUD_MODEL_PARAMS.update({
        "temperature": settings.get("CLOUD_TEMPERATURE", config.CLOUD_MODEL_PARAMS["temperature"]),
        "top_p": settings.get("CLOUD_TOP_P", config.CLOUD_MODEL_PARAMS["top_p"]),
        "max_tokens": settings.get("CLOUD_MAX_TOKENS", config.CLOUD_MODEL_PARAMS["max_tokens"]),
    })

    for key in (
        "GROQ_MIN_REQUEST_INTERVAL",
        "GROQ_RATE_LIMIT_BUFFER",
        "GROQ_ROTATE_ON_RATE_LIMIT",
        "GROQ_CONTINUATION_ATTEMPTS",
        "GROQ_TPM_LIMIT",
        "GROQ_TPM_WINDOW_SECONDS",
        "GROQ_TPM_SAFETY_MARGIN",
        "GROQ_TPM_RESERVE_DEFAULT",
        "GROQ_TPM_PACING",
        "GROQ_PROACTIVE_ROTATION",
        "HYBRID_ROUTING",
        "RETRY_BASE_DELAY",
        "RETRY_MAX_DELAY",
        "RETRY_BACKOFF_FACTOR",
        "WORDS_PER_SCENE_MIN",
        "WORDS_PER_SCENE_MAX",
        "MIN_SCENE_WORDS",
        "MAX_SCENE_ITERATIONS",
        "BEST_OF_N_KEY_SCENES",
        "BEST_OF_N_NORMAL_SCENES",
        "MAX_PIPELINE_STEPS",
        "MAX_TOKEN_BUDGET",
        "TOP_K_RETRIEVAL",
        "CONTEXT_TOKEN_BUDGET",
        "KEY_ROTATION_STRATEGY",
        "GEMINI_ROTATE_ON_RATE_LIMIT",
        "GEMINI_PROACTIVE_ROTATION",
        "OPENROUTER_ROTATE_ON_RATE_LIMIT",
        "OPENROUTER_PROACTIVE_ROTATION",
        "FLASK_HOST",
        "FLASK_PORT",
        "FLASK_DEBUG",
    ):
        if key in settings:
            setattr(config, key, settings[key])

    _selected_local_model_path = resolve_model_path(config.LLAMA_MODEL_PATH)
    mode = settings.get("BACKEND_MODE")
    if mode:
        if mode == "gemini":
            _selected_backend = "gemini"
        elif mode == "groq":
            _selected_backend = "groq"
        elif mode == "openrouter":
            _selected_backend = "openrouter"
        else:
            _selected_backend = "local"
        config.USE_CLOUD_MODEL = mode == "hybrid"


def _settings_payload() -> dict:
    env_values = _read_env_values()
    values = {}
    for key, spec in _SETTING_DEFS.items():
        if key in env_values:
            try:
                values[key] = _coerce_setting(key, env_values[key])
            except (TypeError, ValueError):
                values[key] = env_values[key]
        else:
            values[key] = getattr(config, key, spec["default"])

    values["BACKEND_MODE"] = _active_generation_mode()
    values["ACTIVE_MODEL"] = _active_model_selection()
    public_values = {
        key: (_REDACTED_VALUE if key in _SENSITIVE_SETTING_KEYS and value else value)
        for key, value in values.items()
    }
    return {
        "settings": public_values,
        "local_models": _list_local_models(),
        "groq_models": config.GROQ_MODELS,
        "cloud_options": [_GROQ_MODEL_OPTION, _GEMINI_MODEL_OPTION, _OPENROUTER_MODEL_OPTION],
        "active_model": _active_model_selection(),
        "backend_mode": _active_generation_mode(),
        "env_path": _ENV_PATH,
    }


# Process-wide set of (project, source) image-prompt jobs in flight.
_prompt_jobs = ProjectClaimSet(lambda: config.PROJECTS_DIR, project_key=lambda key: key[0])


def _storage_pipeline(name: str) -> PipelineOrchestrator:
    """Construct project storage without requiring a usable inference backend."""
    return PipelineOrchestrator(name, initialize_models=False)


def _project_busy(name: str) -> bool:
    return (
        name in _active_pipelines
        or name in _manual_sessions
        or name in _active_combines
        or name in _maintenance_projects
        or any(key[0] == name for key in _prompt_jobs)
        or project_busy(config.PROJECTS_DIR, name)
    )


def _busy_response(name: str):
    if _project_busy(name):
        return jsonify({"error": "Another operation is active for this project"}), 409
    return None


def _claim_maintenance(name: str) -> bool:
    with _generation_lock:
        if _project_busy(name):
            return False
        _maintenance_projects.add(name)
        # A queued outage retry must not resurrect deleted/rewound prose
        # or continue with settings that the user has just replaced.
        from pipeline.job_store import JobStore
        JobStore().cancel(name)
        return True


def _release_maintenance(name: str) -> None:
    with _generation_lock:
        _maintenance_projects.discard(name)


def _premise_request_context(name: str, data: dict) -> tuple[dict, str, object]:
    """Use canonical project context unless the caller explicitly overrides it."""
    state_path = os.path.join(config.PROJECTS_DIR, name, "state.json")
    state = {}
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as handle:
            state = json.load(handle)
    metadata = state.get("metadata", {})
    characters = data.get("characters", state.get("characters", {}))
    setting = data.get("setting", metadata.get("setting", ""))
    themes = data.get("themes", metadata.get("themes", []))
    return characters, setting, themes


def _resolve_generation_pipeline_kwargs(requested_model: str):
    global _selected_local_model_path, _selected_backend
    pipeline_kwargs = {"local_model": _selected_local_model_path}
    selected = (requested_model or "").strip() or _active_model_selection()

    if _is_groq_selection(selected):
        if not config.GROQ_API_KEY:
            return None, jsonify({"error": "GROQ_API_KEY not set. Add it to .env before using Groq."}), 400
        groq_m = _groq_model_from_selection(selected)
        config.GROQ_MODEL = groq_m
        pipeline_kwargs.update({"backend": "groq", "groq_model": groq_m})
        _selected_backend = "groq"
        return pipeline_kwargs, None, None

    if _is_gemini_selection(selected):
        if not config.GEMINI_API_KEY:
            return None, jsonify({"error": "GEMINI_API_KEY not set. Add it to .env before using Gemini."}), 400
        gemini_m = _gemini_model_from_selection(selected)
        config.GEMINI_MODEL = gemini_m
        pipeline_kwargs.update({"backend": "gemini", "gemini_model": gemini_m})
        _selected_backend = "gemini"
        return pipeline_kwargs, None, None

    if _is_openrouter_selection(selected):
        if not config.OPENROUTER_API_KEY:
            return None, jsonify({"error": "OPENROUTER_API_KEY not set. Add it to .env before using OpenRouter."}), 400
        openrouter_m = _openrouter_model_from_selection(selected)
        config.OPENROUTER_MODEL = openrouter_m
        pipeline_kwargs.update({"backend": "openrouter", "openrouter_model": openrouter_m})
        _selected_backend = "openrouter"
        return pipeline_kwargs, None, None

    if selected == "hybrid":
        if not config.GROQ_API_KEY:
            return None, jsonify({"error": "GROQ_API_KEY not set. Add it to .env for Hybrid mode."}), 400
        config.USE_CLOUD_MODEL = True
        _selected_backend = "local"
        pipeline_kwargs.update({"local_model": _selected_local_model_path, "groq_model": config.GROQ_MODEL})
        return pipeline_kwargs, None, None

    requested_model_path = resolve_model_path(selected)
    if not requested_model_path.lower().endswith(".gguf"):
        return None, jsonify({"error": "Model must be a .gguf file"}), 400
    if not os.path.isfile(requested_model_path):
        return None, jsonify({"error": f"Model file not found: {requested_model_path}"}), 400

    ok, probe_error = _probe_local_model(requested_model_path)
    if not ok:
        return None, jsonify({
            "error": (
                f"{probe_error} Try a different GGUF file, lower LLAMA_N_GPU_LAYERS, "
                "or choose a smaller quantized model (e.g., 7B Q4_K_M)."
            )
        }), 400

    _selected_backend = "local"
    _selected_local_model_path = requested_model_path
    config.LLAMA_MODEL_PATH = requested_model_path
    pipeline_kwargs["local_model"] = requested_model_path
    return pipeline_kwargs, None, None


# ─── API: Generation (SSE) ────────────────────────────────────
def launch_durable_job(name, pacing, chapter_count, pipeline_kwargs, requested_model, manual_spec=None):
    from pipeline.job_store import JobStore
    store = JobStore()
    state_path = os.path.join(config.PROJECTS_DIR, name, "state.json")
    try:
        with open(state_path, encoding="utf-8") as handle:
            current = int(json.load(handle).get("metadata", {}).get("current_chapter", 0))
    except (OSError, ValueError):
        return jsonify({"error": "Project state is missing or invalid"}), 404
    params = {"pacing": pacing, "chapter_count": chapter_count, "model": requested_model,
              "pipeline_kwargs": pipeline_kwargs, "manual_spec": manual_spec}
    with _generation_lock:
        if _project_busy(name):
            return jsonify({"error": "Generation already active"}), 409
        _active_pipelines[name] = None
        try:
            job = store.claim(name, params, current)
            if not job:
                _active_pipelines.pop(name, None)
                return jsonify({"error": "Job already owned or awaiting recovery"}), 409
        except Exception:
            _active_pipelines.pop(name, None)
            raise
        _cancel_requests.discard(name)
        eq = _event_queues.get(name) if job['attempts'] else None
        if eq is None:
            eq = _EventChannel(maxsize=config.SSE_QUEUE_MAXSIZE)
        _event_queues[name] = eq
    params = job['request']
    finished = threading.Event()

    def progress_cb(event, data=None, **kwargs):
        _queue_event(eq, _normalize_event(event, data))

    def keep_lease():
        while not finished.wait(10):
            if not store.heartbeat(name, job['owner']):
                with _generation_lock:
                    pipeline = _active_pipelines.get(name)
                    if pipeline: pipeline.cancel()
                return

    def run_pipeline():
        try:
            pipeline = PipelineOrchestrator(name, progress_cb, **params['pipeline_kwargs'])
            pipeline.load_project()
            with _generation_lock:
                cancel_requested = name in _cancel_requests
                if not cancel_requested: _active_pipelines[name] = pipeline
            if cancel_requested:
                store.finish(name, job['owner'], 'cancelled')
                _queue_event(eq, _normalize_event('done', {'status': 'cancelled'}), force=True)
                return
            count = job['remaining']
            if params.get('manual_spec'):
                result = pipeline.generate_chapter_manual(pacing=params['pacing'], **params['manual_spec'])
            elif count > 1 or count in (-1, -2):
                results = pipeline.generate_chapters(count=count, pacing=params['pacing'])
                result = results[-1] if results else {}
            else:
                result = pipeline.generate_chapter(pacing=params['pacing'])
            status = 'cancelled' if result.get('status') == 'cancelled' else 'done'
            store.finish(name, job['owner'], status)
            _queue_event(eq, _normalize_event('done', result), force=True)
        except PipelineCancelledError:
            store.finish(name, job['owner'], 'cancelled')
            _queue_event(eq, _normalize_event('done', {'status': 'cancelled'}), force=True)
        except Exception as error:
            from models.base import QuotaExhaustedError
            from openai import APIConnectionError, APIStatusError
            # Retries are for capacity/outage failures; invalid inputs stay visible.
            transient = isinstance(error, (QuotaExhaustedError, APIConnectionError)) or (
                isinstance(error, APIStatusError) and error.status_code >= 500)
            transient = transient or any(term in str(error).lower() for term in (
                'rate limit', 'quota', 'connection lost', 'timed out', 'temporarily unavailable'))
            if transient:
                store.finish(name, job['owner'], 'retry', type(error).__name__)
                _queue_event(eq, _normalize_event('status', 'Job saved; automatically retrying after the provider recovers.'))
                activity.progress('Job saved; waiting to retry after the provider recovers.', status='retry')
            else:
                store.finish(name, job['owner'], 'failed', type(error).__name__)
                _queue_event(eq, _normalize_event('error', {'error': str(error)}), force=True)
        finally:
            finished.set()
            with _generation_lock:
                _active_pipelines.pop(name, None)

    threading.Thread(target=keep_lease, daemon=True).start()
    threading.Thread(target=activity.task(run_pipeline, source="generation", project=name, title="Story generation"), daemon=True).start()
    return jsonify({"status": "started", "chapters": job['remaining']})


def _list_combine_versions(name):
    from pipeline import story_versions
    return story_versions.list_versions(os.path.join(config.PROJECTS_DIR, name))


def _recover_page_prompt_jobs():
    """Recover interrupted text intents; explicit stops and paid images stay paused."""
    try:
        projects = sorted(os.scandir(config.PROJECTS_DIR), key=lambda entry: entry.name)
    except OSError:
        return 0
    recovered = 0
    server = sys.modules[__name__]
    for entry in projects:
        try:
            if not entry.is_dir(follow_symlinks=False) or normalize_project_name(entry.name) != entry.name:
                continue
            project_dir = entry.path
            with open(os.path.join(project_dir, "story_pages", "run.json"), encoding="utf-8") as handle:
                saved = json.load(handle)
            if not isinstance(saved, dict) or saved.get("status") != "running":
                continue
            with open(os.path.join(project_dir, "state.json"), encoding="utf-8") as handle:
                state = json.load(handle)
            if not isinstance(state, dict):
                continue
            routes_story_pages.start_page_prompts(server, entry.name, project_dir,
                                                  saved.get("settings"), recover=True)
            recovered += 1
            activity.record("Interrupted whole-story page prompts resumed automatically", source="page-prompts", project=entry.name)
        except (OSError, ValueError, TypeError):
            # A deleted project, an explicit Stop racing startup, or a busy
            # worker must not prevent another project's recovery.
            continue
        except Exception:
            logger.exception("Page-prompt recovery failed for %s; other projects will still be checked", entry.name)
    return recovered


def create_app():
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", os.urandom(24).hex())
    app.register_blueprint(vision_bp)

    @app.errorhandler(ProjectBusy)
    def _project_lease_busy(error):
        return jsonify({"error": str(error), "code": "conflict"}), 409

    @app.before_request
    def _log_req_start():
        request._start_time = time.monotonic()
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.path.startswith("/api/"):
            project = (request.view_args or {}).get("name", "")
            path = request.path.lower()
            source = next((value for key, value in (("local-manga", "local-manga"), ("page-prompts", "page-prompts"), ("image-prompts", "page-prompts"),
                          ("manga", "manga"), ("vision", "vision"), ("premise", "premise"),
                          ("combine", "polish"), ("generate", "generation"), ("model", "models"),
                          ("bible", "memory")) if key in path), "api")
            title = (request.endpoint or request.path).replace("_api", "").replace("_", " ").capitalize()
            request._activity_scope = activity.operation(source, project, title)
            request._activity_scope.__enter__()

    @app.after_request
    def _log_req_end(response):
        scope = getattr(request, "_activity_scope", None)
        if scope:
            activity.progress(f"{request.method} {request.path} → {response.status_code}",
                              status="failed" if response.status_code >= 400 else "done",
                              details={"method": request.method, "path": request.path, "status_code": response.status_code,
                                       "duration_seconds": round(time.monotonic() - request._start_time, 3)})
            scope.__exit__(None, None, None)
            request._activity_scope = None
        if request.path.startswith("/api/activity") or request.path == "/api/logs":
            return response
        if request.path.startswith("/static/"):
            return response
        duration = time.monotonic() - getattr(request, "_start_time", time.monotonic())
        if request.method != "GET" or duration > 0.4 or response.status_code >= 400:
            logger.log(logging.ERROR if response.status_code >= 500 else logging.WARNING if response.status_code >= 400 else logging.INFO,
                "HTTP %s %s -> %s (%.2fs)",
                request.method, request.path, response.status_code, duration
            )
        return response

    @app.teardown_request
    def _activity_teardown(error):
        scope = getattr(request, "_activity_scope", None)
        if scope:
            scope.__exit__(type(error) if error else None, error, error.__traceback__ if error else None)
            request._activity_scope = None

    server = sys.modules[__name__]
    routes_system.register(app, server)
    routes_projects.register(app, server)
    routes_generation.register(app, server)
    routes_combine.register(app, server)
    routes_manga.register(app, server)
    routes_story_pages.register(app, server)
    routes_local_manga.register(app, server)
    routes_manga_library.register(app, server)
    routes_activity.register(app, server)
    routes_agent_authoring.register(app, server)

    # ─── Pages ────────────────────────────────────────────────────
    from web_ui import register_ui
    register_ui(app)

    if os.getenv("STORY_AUTO_RESUME", "false").lower() in ("1", "true", "yes"):
        def recover_jobs():
            while True:
                # Run independently before prose recovery: a malformed/deleted
                # orphaned prose job must not starve text adaptation recovery.
                _recover_page_prompt_jobs()
                try:
                    from pipeline.job_store import JobStore
                    store = JobStore()
                    for saved in store.recoverable():
                        try:
                            name = normalize_project_name(saved['project'])
                            params = json.loads(saved['request'])
                            with app.app_context():
                                launch_durable_job(name, params['pacing'], params['chapter_count'],
                                                   params['pipeline_kwargs'], params.get('model', ''), params.get('manual_spec'))
                        except Exception:
                            logger.exception("Prose job recovery failed; other projects will still be checked")
                except Exception:
                    logger.exception("Job recovery failed; checking again shortly")
                time.sleep(10)
        threading.Thread(target=recover_jobs, daemon=True).start()

    return app


app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)
