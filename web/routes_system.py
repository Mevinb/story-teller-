"""Settings, model selection, API-key pools, logs and job status.

Routes are registered on the Flask app directly (endpoint names are unchanged).
Shared state and helpers are read through ``server`` (the ``app`` module) at
request time, so runtime changes and test patches of ``app.*`` keep applying.
"""
import os

from flask import request, jsonify
import config
import logger as sys_logger
from models.llm import resolve_model_path, to_model_id

logger = sys_logger.get_logger("api")


def register(app, server):
    @app.route("/api/logs", methods=["GET"])
    def get_system_logs():
        """Retrieve recent logs from the unified logging system."""
        log_type = request.args.get("type", "app")
        try:
            lines = int(request.args.get("lines", 100))
        except (ValueError, TypeError):
            lines = 100
        query = request.args.get("q", "")
        lines_content = server.sys_logger.read_recent_logs(log_type=log_type, max_lines=lines, filter_query=query)
        return jsonify({
            "type": log_type,
            "count": len(lines_content),
            "lines": lines_content,
        })

    # ─── API: Model Management ────────────────────────────────────
    @app.route("/api/settings", methods=["GET"])
    def get_settings():
        """Return runtime settings and editable .env-backed values."""
        return jsonify(server._settings_payload())

    @app.route("/api/settings", methods=["PUT"])
    def update_settings():
        """Persist settings to .env and apply them to new pipelines immediately."""
        data = request.json or {}
        raw_settings = data.get("settings", data)
        if not isinstance(raw_settings, dict):
            return jsonify({"error": "settings must be an object"}), 400

        mode = str(raw_settings.get("BACKEND_MODE", server._active_generation_mode())).strip().lower()
        if mode not in {"local", "hybrid", "groq", "gemini", "openrouter"}:
            return jsonify({"error": "BACKEND_MODE must be local, hybrid, groq, gemini, or openrouter"}), 400

        updates = {}
        errors = {}
        for key in server._SETTING_DEFS:
            if key not in raw_settings:
                continue
            if key in server._SENSITIVE_SETTING_KEYS and raw_settings[key] == server._REDACTED_VALUE:
                continue
            try:
                updates[key] = server._coerce_setting(key, raw_settings[key])
            except (TypeError, ValueError) as e:
                errors[key] = str(e)

        if errors:
            return jsonify({"error": "Invalid setting value", "details": errors}), 400

        selected_model = str(raw_settings.get("ACTIVE_MODEL", "") or "").strip()
        _cloud_ids = {server._GROQ_MODEL_OPTION, server._GEMINI_MODEL_OPTION, server._OPENROUTER_MODEL_OPTION}
        is_cloud = selected_model in _cloud_ids or selected_model.startswith("groq:") or selected_model.startswith("gemini:") or selected_model.startswith("openrouter:")
        if selected_model and not is_cloud and mode not in {"groq", "gemini", "openrouter"}:
            resolved = resolve_model_path(selected_model)
            if not resolved.lower().endswith(".gguf"):
                return jsonify({"error": "ACTIVE_MODEL must be a .gguf local model, Groq API, Gemini API, or OpenRouter API"}), 400
            if not os.path.isfile(resolved):
                return jsonify({"error": f"Model file not found: {resolved}"}), 400
            updates["LLAMA_MODEL_PATH"] = resolved
        elif selected_model and selected_model.startswith("groq:"):
            updates["GROQ_MODEL"] = server._groq_model_from_selection(selected_model)
        elif selected_model and selected_model.startswith("gemini:"):
            updates["GEMINI_MODEL"] = server._gemini_model_from_selection(selected_model)
        elif selected_model and selected_model.startswith("openrouter:"):
            updates["OPENROUTER_MODEL"] = server._openrouter_model_from_selection(selected_model)
        elif mode not in {"groq", "gemini", "openrouter"} and "LLAMA_MODEL_PATH" in updates and updates["LLAMA_MODEL_PATH"]:
            resolved = resolve_model_path(updates["LLAMA_MODEL_PATH"])
            if not resolved.lower().endswith(".gguf"):
                return jsonify({"error": "LLAMA_MODEL_PATH must point to a .gguf file"}), 400
            if not os.path.isfile(resolved):
                return jsonify({"error": f"Model file not found: {resolved}"}), 400
            updates["LLAMA_MODEL_PATH"] = resolved

        primary_key = updates.get("GROQ_API_KEY", config.GROQ_API_KEY)
        raw_keys = updates.get("GROQ_API_KEYS", ",".join(config.GROQ_API_KEYS))
        has_groq_key = bool(primary_key or raw_keys.strip())
        if mode in {"hybrid", "groq"} and not has_groq_key:
            return jsonify({"error": "Groq API key is required for hybrid or full Groq mode"}), 400

        gemini_key = updates.get("GEMINI_API_KEY", config.GEMINI_API_KEY)
        gemini_raw_keys = updates.get("GEMINI_API_KEYS", ",".join(getattr(config, "GEMINI_API_KEYS", [])))
        has_gemini_key = bool(gemini_key or gemini_raw_keys.strip())
        if mode == "gemini" and not has_gemini_key:
            return jsonify({"error": "Gemini API key is required for Gemini mode"}), 400

        openrouter_key = updates.get("OPENROUTER_API_KEY", config.OPENROUTER_API_KEY)
        openrouter_raw_keys = updates.get("OPENROUTER_API_KEYS", ",".join(getattr(config, "OPENROUTER_API_KEYS", [])))
        has_openrouter_key = bool(openrouter_key or openrouter_raw_keys.strip())
        if mode == "openrouter" and not has_openrouter_key:
            return jsonify({"error": "OpenRouter API key is required for OpenRouter mode"}), 400

        updates["BACKEND_MODE"] = mode
        updates["USE_CLOUD_MODEL"] = mode == "hybrid"
        runtime_updates = {**updates, "BACKEND_MODE": mode}
        try:
            server._write_env_values(updates)
        except ValueError as e:
            return jsonify({"error": f"Invalid setting value: {e}"}), 400
        server._apply_runtime_settings(runtime_updates)
        server._model_health_cache.clear()

        return jsonify({
            "status": "ok",
            **server._settings_payload(),
        })

    @app.route("/api/keys/status", methods=["GET"])
    def get_keys_status():
        """Return live health and rotation metrics for all multi-account key pools."""
        return jsonify({
            "groq": server.GroqKeyManager.status_summary(),
            "groq_quota": __import__("models.quota_scheduler", fromlist=["QuotaScheduler"]).QuotaScheduler().status(),
            "gemini": server.GeminiKeyManager.status_summary(),
            "openrouter": server.OpenRouterKeyManager.status_summary(),
        })

    @app.route("/api/keys/rotate/<provider>", methods=["POST"])
    def rotate_provider_key(provider):
        """Manually rotate the active key for a provider to the next available account."""
        prov = str(provider).lower()
        if prov == "groq":
            success = server.GroqKeyManager.rotate()
            summary = server.GroqKeyManager.status_summary()
        elif prov == "gemini":
            success = server.GeminiKeyManager.rotate()
            summary = server.GeminiKeyManager.status_summary()
        elif prov == "openrouter":
            success = server.OpenRouterKeyManager.rotate()
            summary = server.OpenRouterKeyManager.status_summary()
        else:
            return jsonify({"error": f"Unknown provider '{provider}'. Must be groq, gemini, or openrouter"}), 400
        return jsonify({"status": "ok", "provider": prov, "rotated": success, "summary": summary})

    @app.route("/api/models", methods=["GET"])
    def list_models():
        """List available local GGUF models plus cloud API options."""
        models = server._list_local_models()
        if models:
            active_local = to_model_id(server._selected_local_model_path)
            if active_local not in models:
                server._selected_local_model_path = resolve_model_path(models[0])
        elif server._selected_backend not in {"groq", "gemini", "openrouter"}:
            server._selected_backend = "local"

        groq_model_ids = [f"groq:{m['id']}" for m in config.GROQ_MODELS]
        gemini_model_ids = [f"gemini:{m['id']}" for m in getattr(config, "GEMINI_MODELS", [])]
        openrouter_model_ids = [f"openrouter:{m['id']}" for m in getattr(config, "OPENROUTER_MODELS", [])]

        available_models = [
            *models,
            *groq_model_ids,
            *gemini_model_ids,
            *openrouter_model_ids,
        ]

        active = server._active_model_selection()

        return jsonify({
            "models": available_models,
            "active": active,
            "groq_model": config.GROQ_MODEL,
            "groq_models": config.GROQ_MODELS,
            "gemini_model": config.GEMINI_MODEL,
            "gemini_models": getattr(config, "GEMINI_MODELS", []),
            "openrouter_model": config.OPENROUTER_MODEL,
            "openrouter_models": getattr(config, "OPENROUTER_MODELS", []),
            "local_models": models,
            "local_model": to_model_id(server._selected_local_model_path) if server._selected_local_model_path else "",
            "backend_mode": server._active_generation_mode(),
        })

    @app.route("/api/models/switch", methods=["POST"])
    def switch_model():
        """Switch active model between local GGUF, Groq API, Gemini API, and OpenRouter API."""
        data = request.json or {}
        model = (data.get("model", "") or "").strip()
        if not model:
            return jsonify({"error": "No model specified"}), 400

        if model == "hybrid" or model.startswith("hybrid:"):
            if not config.GROQ_API_KEY:
                return jsonify({
                    "error": "GROQ_API_KEY not set. Hybrid mode requires a Groq key for the Writer agent.",
                }), 400
            server._selected_backend = "local"
            config.USE_CLOUD_MODEL = True
            if model.startswith("hybrid:groq:"):
                config.GROQ_MODEL = model.split("hybrid:groq:", 1)[1]
            return jsonify({
                "status": "ok",
                "active": "hybrid",
                "provider": "hybrid",
                "groq_model": config.GROQ_MODEL,
                "local_model": to_model_id(server._selected_local_model_path),
            })

        if model == server._GROQ_MODEL_OPTION or model.startswith("groq:"):
            if not config.GROQ_API_KEY:
                return jsonify({
                    "error": "GROQ_API_KEY not set. Add it to .env before selecting Groq.",
                }), 400
            groq_model = server._groq_model_from_selection(model)
            server._selected_backend = "groq"
            config.GROQ_MODEL = groq_model
            config.USE_CLOUD_MODEL = False
            logger.info("Switched backend to Groq API (%s)", groq_model)
            return jsonify({
                "status": "ok",
                "active": f"groq:{groq_model}",
                "provider": "groq",
                "groq_model": groq_model,
            })

        if model == server._GEMINI_MODEL_OPTION or model.startswith("gemini:"):
            if not config.GEMINI_API_KEY:
                return jsonify({
                    "error": "GEMINI_API_KEY not set. Add it to .env before selecting Gemini.",
                }), 400
            gemini_model = server._gemini_model_from_selection(model)
            server._selected_backend = "gemini"
            config.GEMINI_MODEL = gemini_model
            config.USE_CLOUD_MODEL = False
            logger.info("Switched backend to Gemini API (%s)", gemini_model)
            return jsonify({
                "status": "ok",
                "active": f"gemini:{gemini_model}",
                "provider": "gemini",
                "gemini_model": gemini_model,
            })

        if model == server._OPENROUTER_MODEL_OPTION or model.startswith("openrouter:"):
            if not config.OPENROUTER_API_KEY:
                return jsonify({
                    "error": "OPENROUTER_API_KEY not set. Add it to .env before selecting OpenRouter.",
                }), 400
            openrouter_model = server._openrouter_model_from_selection(model)
            server._selected_backend = "openrouter"
            config.OPENROUTER_MODEL = openrouter_model
            config.USE_CLOUD_MODEL = False
            logger.info("Switched backend to OpenRouter API (%s)", openrouter_model)
            return jsonify({
                "status": "ok",
                "active": f"openrouter:{openrouter_model}",
                "provider": "openrouter",
                "openrouter_model": openrouter_model,
            })

        resolved = resolve_model_path(model)
        if not resolved.lower().endswith(".gguf"):
            return jsonify({"error": "Model must be a .gguf file"}), 400
        if not os.path.isfile(resolved):
            return jsonify({"error": f"Model file not found: {resolved}"}), 400

        ok, probe_error = server._probe_local_model(resolved, force=True)
        if not ok:
            return jsonify({"error": probe_error}), 400

        server._selected_backend = "local"
        config.USE_CLOUD_MODEL = False
        server._selected_local_model_path = resolved
        config.LLAMA_MODEL_PATH = resolved
        active = to_model_id(resolved)
        logger.info(f"Switched local model to: {active}")
        return jsonify({"status": "ok", "active": active, "provider": "local"})

    @app.route("/api/jobs", methods=["GET"])
    def job_status():
        from pipeline.job_store import JobStore
        return jsonify({"jobs": JobStore().status()})
