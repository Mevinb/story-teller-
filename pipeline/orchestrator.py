"""
Pipeline Orchestrator — Main controller for the story generation pipeline.
Manages the full chapter generation flow from planning to storage.
"""
import os
import json
import logging
import shutil
import time
import re
from datetime import datetime
from typing import Optional, Callable

import config
from models.llm import LlamaCPP, to_model_id, resolve_model_path
from models.groq_model import GroqModel
from models.gemini_model import GeminiModel
from models.openrouter_model import OpenRouterModel
from memory.state_manager import StateManager
from memory.vector_store import VectorStore
from memory.retriever import Retriever
from memory.tension_tracker import TensionTracker
from memory.motif_tracker import MotifTracker
from agents.architect import StoryArchitect
from agents.planner import ScenePlanner
from agents.writer import SceneWriter, SceneRepairBudgetExceeded
from agents.consistency import ConsistencyEngine
from agents.editor import Editor
from agents.pacing import PacingAgent
from agents.voice import VoiceAgent
from agents.verifier import Verifier
from memory.evolution_engine import evolve_after_scene
from pipeline.quality_controller import QualityController
from pipeline.errors import PipelineCancelledError
from pipeline.orchestrator_shared import (  # noqa: F401 - re-exported
    PIPELINE_GRAPH, SCENE_GRAPH, _safe_project_dir, normalize_project_name, resolve_explicit_pronouns,
)
from pipeline.text_sanitize import TextSanitizeMixin
from pipeline.persistence import PersistenceMixin
from pipeline.premise_guard import PremiseGuardMixin
from pipeline.character_guard import CharacterGuardMixin
from pipeline.manual_mode import ManualModeMixin

logger = logging.getLogger(__name__)


class PipelineOrchestrator(
    TextSanitizeMixin, PersistenceMixin, PremiseGuardMixin, CharacterGuardMixin, ManualModeMixin,
):
    """
    Orchestrates the full story generation pipeline.

    Flow per chapter (explicit graph):
    start -> planner_context -> planner -> scene_planner -> scene_loop -> persist -> end

    Scene loop graph:
    start -> writer -> critic -> decision -> (writer | editor) -> end
    """

    def __init__(
        self,
        project_name: str,
        progress_callback: Callable = None,
        local_model: Optional[str] = None,
        backend: str = "local",
        groq_model: Optional[str] = None,
        gemini_model: Optional[str] = None,
        openrouter_model: Optional[str] = None,
        initialize_models: bool = True,
    ):
        self.project_name, self.project_dir = _safe_project_dir(project_name)
        self.chapters_dir = os.path.join(self.project_dir, "chapters")
        self.logs_dir = os.path.join(self.project_dir, "logs")
        self._progress_cb = progress_callback or (lambda *a, **kw: None)
        self._cancelled = False
        self._scene_cancelled = False
        self._backend = (backend or "local").strip().lower()
        if self._backend not in {"local", "groq", "gemini", "openrouter"}:
            raise ValueError(f"Unsupported backend: {backend}")
        selected_local = resolve_model_path(local_model or config.LLAMA_MODEL_PATH)
        self._local_model_ref = selected_local
        self._local_model_id = to_model_id(selected_local)
        self._groq_model_id = (groq_model or config.GROQ_MODEL).strip()
        self._gemini_model_id = (gemini_model or config.GEMINI_MODEL).strip()
        self._openrouter_model_id = (openrouter_model or config.OPENROUTER_MODEL).strip()
        self._active_backend = "local"
        self._active_model_id = self._local_model_id

        # Create directories
        for d in [self.project_dir, self.chapters_dir, self.logs_dir]:
            os.makedirs(d, exist_ok=True)

        # Initialize components
        self._init_memory()
        if initialize_models:
            self._init_models()
            self._init_agents()
            self._install_cancel_hooks()

    def _cancel_hook(self) -> bool:
        """True when either the whole pipeline or the current scene was cancelled."""
        return self._cancelled or self._scene_cancelled

    def _install_cancel_hook(self, model) -> None:
        """Attach this orchestrator's cancel flag to a model so its blocking
        generation / throttle waits / retry backoff can abort on Stop."""
        if model is None:
            return
        try:
            if hasattr(model, "_should_cancel"):
                model._should_cancel = self._cancel_hook
            model._quota_callback = self._quota_progress
        except Exception:
            pass

    def _quota_progress(self, phase, details):
        self._emit("quota", {"phase": phase, **details})
        if phase == "waiting":
            wait = details.get("wait_seconds", 0)
            self._emit("status", f"Waiting for quota: {details.get('reason', '')} ({wait:.0f}s)")
        elif phase == "backup":
            self._log("Using backup model", level="warn", details=details)
        elif phase == "usage":
            self._log("Model token usage", details=details)

    def _install_cancel_hooks(self) -> None:
        """Attach cancel hooks to every model this orchestrator owns."""
        candidates = []
        if getattr(self, "cloud_model", None) is not None:
            candidates.append(self.cloud_model)
        if getattr(self, "_local_model", None) is not None:
            candidates.append(self._local_model)
        for agent in (
            getattr(self, "architect", None),
            getattr(self, "planner", None),
            getattr(self, "consistency", None),
            getattr(self, "editor", None),
            getattr(self, "verifier", None),
        ):
            if agent is not None and hasattr(agent, "model"):
                candidates.append(agent.model)
        writer = getattr(self, "writer", None)
        if writer is not None:
            candidates.append(getattr(writer, "primary", None))
            candidates.append(getattr(writer, "fallback", None))
        for model in candidates:
            self._install_cancel_hook(model)

    def _init_models(self):
        self._emit("status", "Initializing models...")

        self.cloud_model = None
        self._cloud_available = False
        self._local_model = None  # Lazy-loaded only when needed
        self._active_backend = "local"
        self._active_model_id = self._local_model_id

        if self._backend == "groq":
            if not config.GROQ_API_KEY and not getattr(config, "GROQ_API_KEYS", []):
                raise RuntimeError(
                    "GROQ_API_KEY not set. Add it to your .env file before using Groq mode."
                )
            self.cloud_model = GroqModel(model=self._groq_model_id)
            self._log("Checking Groq API connectivity...", details={"model": self._groq_model_id})
            if not self._has_internet():
                raise RuntimeError("Internet unavailable. Groq mode requires network access.")
            if not self.cloud_model.is_available():
                raise RuntimeError(
                    f"Groq model '{self._groq_model_id}' is unavailable. Verify API key and model name."
                )
            self._cloud_available = True
            self._active_backend = "groq"
            self._active_model_id = self._groq_model_id
            self._emit("status", f"Groq model ready: {self.cloud_model.get_name()}")
            self._log(f"Groq model ready: {self.cloud_model.get_name()}", level="success")
            return

        if self._backend == "gemini":
            if not config.GEMINI_API_KEY and not getattr(config, "GEMINI_API_KEYS", []):
                raise RuntimeError(
                    "GEMINI_API_KEY not set. Add it to your .env file before using Gemini mode."
                )
            self.cloud_model = GeminiModel(model=self._gemini_model_id)
            self._log("Checking Gemini API connectivity...", details={"model": self._gemini_model_id})
            if not self._has_internet():
                raise RuntimeError("Internet unavailable. Gemini mode requires network access.")
            if not self.cloud_model.is_available():
                raise RuntimeError(
                    f"Gemini model '{self._gemini_model_id}' is unavailable. Verify API key and model name."
                )
            self._cloud_available = True
            self._active_backend = "gemini"
            self._active_model_id = self._gemini_model_id
            self._emit("status", f"Gemini model ready: {self.cloud_model.get_name()}")
            self._log(f"Gemini model ready: {self.cloud_model.get_name()}", level="success")
            return

        if self._backend == "openrouter":
            if not config.OPENROUTER_API_KEY and not getattr(config, "OPENROUTER_API_KEYS", []):
                raise RuntimeError(
                    "OPENROUTER_API_KEY not set. Add it to your .env file before using OpenRouter mode."
                )
            self.cloud_model = OpenRouterModel(model=self._openrouter_model_id)
            self._log("Checking OpenRouter API connectivity...", details={"model": self._openrouter_model_id})
            if not self._has_internet():
                raise RuntimeError("Internet unavailable. OpenRouter mode requires network access.")
            if not self.cloud_model.is_available():
                raise RuntimeError(
                    f"OpenRouter model '{self._openrouter_model_id}' is unavailable. Verify API key and model name."
                )
            self._cloud_available = True
            self._active_backend = "openrouter"
            self._active_model_id = self._openrouter_model_id
            self._emit("status", f"OpenRouter model ready: {self.cloud_model.get_name()}")
            self._log(f"OpenRouter model ready: {self.cloud_model.get_name()}", level="success")
            return

        # Local-only by default. Cloud can be enabled explicitly with USE_CLOUD_MODEL=true.
        if config.USE_CLOUD_MODEL and (config.GROQ_API_KEY or getattr(config, "GROQ_API_KEYS", [])):
            self.cloud_model = GroqModel()
            self._log("Checking internet connectivity...", details={"model": config.GROQ_MODEL})
            if self._has_internet():
                try:
                    self._cloud_available = self.cloud_model.is_available()
                except Exception:
                    pass

        if self._cloud_available:
            self._emit("status", f"Cloud model ready: {self.cloud_model.get_name()}")
            self._log(f"Cloud model ready: {self.cloud_model.get_name()}", level="success")
        else:
            if config.USE_CLOUD_MODEL:
                self._emit("status", "Cloud unavailable — using local model")
                self._log("Cloud model unavailable — local model will load on first generation", level="warn")
            else:
                self._emit("status", "Local-only mode enabled")
                self._log("Local-only mode enabled — skipping cloud model")
            self._ensure_local_model()

    @property
    def local_model(self):
        """Lazy-load local model only when actually needed (saves GPU/heat)."""
        if self._local_model is None:
            self._ensure_local_model()
            self._install_cancel_hook(self._local_model)
        return self._local_model

    def _ensure_local_model(self):
        """Initialize the local GGUF model on demand."""
        if self._local_model is not None:
            return
        self._local_model = LlamaCPP(model_path=self._local_model_ref)
        if not os.path.isfile(self._local_model.model_path) and not self._local_model.is_server_available():
            raise RuntimeError(
                f"Local GGUF model '{self._local_model_id}' is not available. "
                "Set LLAMA_MODEL_PATH to a valid .gguf file or ensure llama-server is running."
            )
        self._log("Local model configured; weights will load on first inference",
                  details={"model": self._local_model_id})

    @staticmethod
    def _has_internet():
        """Quick check if we can reach the internet."""
        import socket
        try:
            socket.create_connection(("8.8.8.8", 53), timeout=2)
            return True
        except OSError:
            return False

    def _init_memory(self):
        self.state_manager = StateManager(self.project_dir)
        self.vector_store = VectorStore(self.project_dir)
        self.retriever = Retriever(self.state_manager, self.vector_store)

    def _init_agents(self):
        if self._backend in {"groq", "gemini", "openrouter"}:
            if not self.cloud_model:
                raise RuntimeError(f"{self._backend.title()} backend selected but cloud model is not initialized.")

            # Hybrid routing (Groq): keep the Writer on Groq for prose quality but
            # route Planner/Critic/Editor/Verifier to the local GGUF when it's
            # usable. This cuts Groq token burn ~60-70% so free-tier TPM lasts.
            local_usable = self._backend == "groq" and config.HYBRID_ROUTING and self._hybrid_local_usable()
            support_model = None
            if self._backend == "groq":
                from models.resilient_model import ResilientModel, verified_support
                support_model = self.local_model if local_usable else verified_support()
                self.cloud_model = ResilientModel(self.cloud_model, support_model)
                if support_model and not local_usable:
                    support_model = ResilientModel(support_model, self.cloud_model)

            if self._backend == "groq" and support_model:
                self.architect = StoryArchitect(support_model, self.state_manager)
                self.planner = ScenePlanner(support_model)
                self.writer = SceneWriter(self.cloud_model, self.cloud_model)
                self.consistency = ConsistencyEngine(support_model)
                self.editor = Editor(support_model)
                self.pacing = PacingAgent()
                self.voice = VoiceAgent()
                self.verifier = Verifier(support_model)
                self._enable_compact_local_planning_prompts()
                self.writer.set_compact_mode(True)
                self._log(
                    f"Routing: Groq for prose; {support_model.get_name()} for planning and review",
                    level="success",
                )
            else:
                self.architect = StoryArchitect(self.cloud_model, self.state_manager)
                self.planner = ScenePlanner(self.cloud_model)
                self.writer = SceneWriter(self.cloud_model, self.cloud_model)
                self.consistency = ConsistencyEngine(self.cloud_model)
                self.editor = Editor(self.cloud_model)
                self.pacing = PacingAgent()
                self.voice = VoiceAgent()
                self.verifier = Verifier(self.cloud_model)
                self._enable_compact_agent_prompts()

            # Phase 2/3: Quality controller (stateless, always available)
            self.quality_ctrl = QualityController()
            return

        # All local by default; cloud can optionally be writer-primary.
        self.architect = StoryArchitect(self.local_model, self.state_manager)
        self.planner = ScenePlanner(self.local_model)
        primary_writer = self.cloud_model if self._cloud_available else self.local_model
        self.writer = SceneWriter(primary_writer, self.local_model)
        self.consistency = ConsistencyEngine(self.local_model)
        self.editor = Editor(self.local_model)
        self.pacing = PacingAgent()
        self.voice = VoiceAgent()
        self.verifier = Verifier(
            self.cloud_model if self._cloud_available else self.local_model
        )
        self._enable_compact_local_planning_prompts()
        # Phase 2/3: Quality controller (stateless, always available)
        self.quality_ctrl = QualityController()

    def _hybrid_local_usable(self) -> bool:
        """True when a local GGUF exists AND llama.cpp can actually load it.

        Local inference may be broken (missing .gguf, missing CUDA runtime) —
        hybrid must degrade gracefully to full-cloud instead of crashing.
        """
        if not config.LLAMA_MODEL_PATH:
            return False
        try:
            probe = LlamaCPP(model_path=self._local_model_ref)
            if not (os.path.isfile(self._local_model_ref) or probe.is_server_available()):
                return False
            return bool(probe.is_available())
        except Exception as e:
            logger.warning(
                "[Hybrid] Local model unusable (%s). Falling back to full cloud routing.",
                e,
            )
            return False

    def _enable_compact_agent_prompts(self):
        """Use shorter prompts/context for Groq so daily token quotas last longer."""
        for agent in (
            self.architect,
            self.planner,
            self.writer,
            self.consistency,
            self.editor,
            self.verifier,
        ):
            if hasattr(agent, "set_compact_mode"):
                agent.set_compact_mode(True)
        self._log("Groq compact prompt mode enabled", details={"backend": self._backend})

    def _enable_compact_local_planning_prompts(self):
        """Keep local planning/review calls responsive while preserving full scene prose prompts."""
        for agent in (
            self.architect,
            self.planner,
            self.consistency,
            self.editor,
            self.verifier,
        ):
            if hasattr(agent, "set_compact_mode"):
                agent.set_compact_mode(True)
        self._log("Local compact planning mode enabled", details={"backend": self._backend})

    def _emit(self, event: str, data=None, **kwargs):
        if event == "chapter_complete" and isinstance(data, dict):
            try:
                from pipeline.image_prompts import generate
                self._progress_cb(event="status", data="Writing scene image prompts...")
                text = self.read_chapter(data["chapter_number"])
                model = self.cloud_model if self._cloud_available else self.local_model
                genre = getattr(self, "state_manager", None)
                genre = genre.state.get("metadata", {}).get("genre", "") if genre else ""
                data["image_prompts"] = generate(self.project_dir, text, model, genre=genre)
            except Exception as exc:
                logger.warning("Scene prompts failed (story retained): %s", exc)
                data["image_prompts"] = {"status": "failed"}
        self._progress_cb(event=event, data=data, **kwargs)

    def _log(self, message: str, level: str = "info", details: dict = None):
        """Emit a detailed log entry for the live logs view."""
        logger.log({"error": logging.ERROR, "warn": logging.WARNING, "warning": logging.WARNING,
                    "debug": logging.DEBUG}.get(level, logging.INFO), message,
                   extra={"project": getattr(self, "project_name", ""), "activity_source": "generation",
                          "activity_details": details or {}})
        entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "level": level,
            "message": message,
        }
        if details:
            entry["details"] = details
        self._emit("log", entry)

    @staticmethod
    def _truncate(value, limit: int = 220) -> str:
        text = str(value)
        if len(text) <= limit:
            return text
        return text[: limit - 3].rstrip() + "..."

    def _run_agent_step(
        self,
        chapter_num: int,
        scene_num: int,
        trace_entries: list,
        step_counter: dict,
        agent_name: str,
        call_fn,
        agent_input: dict,
    ) -> dict:
        if step_counter["steps"] >= config.MAX_PIPELINE_STEPS:
            raise RuntimeError(
                f"Pipeline step budget exceeded ({config.MAX_PIPELINE_STEPS})"
            )
        start = time.time()
        try:
            result = call_fn()
        except PipelineCancelledError:
            raise
        except SceneRepairBudgetExceeded:
            raise
        except Exception as e:
            error_payload = {"error": str(e), "agent": agent_name}
            self._emit("error", error_payload)
            raise RuntimeError(json.dumps(error_payload))
        latency_ms = (time.time() - start) * 1000
        step_counter["steps"] += 1
        raw_output = result.get("output")
        if isinstance(raw_output, dict):
            output_summary = {k: self._truncate(v, 140) for k, v in raw_output.items()}
        else:
            output_summary = self._truncate(raw_output, 140)
        self._record_trace(
            trace_entries=trace_entries,
            chapter_num=chapter_num,
            scene_num=scene_num,
            step_idx=step_counter["steps"],
            agent=agent_name,
            agent_input=agent_input,
            agent_output={
                "output": output_summary,
                "confidence": result.get("confidence"),
                "next_action": result.get("next_action"),
            },
            latency_ms=latency_ms,
            next_action=result.get("next_action", ""),
        )
        return result

    def _run_scene_graph(
        self,
        chapter_num: int,
        scene: dict,
        scene_context: str,
        previous_ending: str,
        trace_entries: list,
        step_counter: dict,
        scenes_total: int = 0,
    ) -> dict:
        """Execute the full scene graph, converting user cancellation into a
        'cancelled' result so callers never treat it as a hard failure."""
        try:
            return self._run_scene_graph_impl(
                chapter_num=chapter_num,
                scene=scene,
                scene_context=scene_context,
                previous_ending=previous_ending,
                trace_entries=trace_entries,
                step_counter=step_counter,
                scenes_total=scenes_total,
            )
        except PipelineCancelledError:
            return {"status": "cancelled", "scene_number": scene.get("scene_number")}
        except SceneRepairBudgetExceeded as exc:
            self._log("Scene repair budget exhausted; inspecting draft for review", level="warn")
            self._emit("needs_review", {"scene": scene.get("scene_number"), "reason": str(exc)})
            text = (exc.text or "").strip()
            if len(text.split()) < 100:
                raise RuntimeError(
                    f"Scene {scene.get('scene_number')} repair budget exhausted without a valid draft "
                    f"({len(text.split())} words; expected at least 100)."
                )
            return {"status": "complete", "scene_text": text, "iterations": 1 + config.SCENE_REPAIR_CALLS,
                    "needs_review": True, "verifier_report": None, "quality_scores": None}

    def _run_scene_graph_impl(
        self,
        chapter_num: int,
        scene: dict,
        scene_context: str,
        previous_ending: str,
        trace_entries: list,
        step_counter: dict,
        scenes_total: int = 0,
    ) -> dict:
        scene_num = scene["scene_number"]
        if hasattr(self.writer, "begin_scene"):
            self.writer.begin_scene((chapter_num, scene_num), reset=True)
        graph_node = "start"
        iteration = 0
        state = {
            "scene_text": "",
            "report": {"is_consistent": True, "issues": [], "state_updates": {}},
            "consistency_context": "",
            "blocking_issues": [],
            "non_blocking_issues": [],
            "last_blocking_fingerprint": "",
            "blocking_repeat_count": 0,
            # Post-generation verifier state (fed into writer rewrites)
            "verifier_issues": [],
            "verifier_report": None,
            "verifier_repeat_count": 0,
            "last_verifier_fingerprint": "",
            "needs_review": False,
            # Deterministic quality-gate state (QualityController.score)
            "quality_issues": [],
            "quality_rewrite_done": False,
            "quality_scores": None,
            "pacing_report": None,
        }

        while graph_node != "end":
            if self._cancelled or self._scene_cancelled:
                return {"status": "cancelled"}

            if graph_node == "start":
                graph_node = SCENE_GRAPH["start"][0]
                continue

            if graph_node == "writer":
                self._emit("agent_active", {
                    "agent": "Scene Writer",
                    "step": f"scene {scene_num} iteration {iteration + 1}",
                })
                self._log(
                    f"Scene Writer: scene {scene_num}, iteration {iteration + 1}",
                    details={"graph_node": graph_node},
                )
                iteration += 1
                def stream_scene_token(chunk):
                    if self._cancelled or self._scene_cancelled:
                        return False
                    self._emit(
                        "token",
                        {
                            "scene": scene_num,
                            "content": chunk,
                            "provider": self.writer.last_provider,
                        },
                    )
                    return True

                mode = "write"
                writer_issues = list(state.get("blocking_issues", [])) + list(
                    state.get("verifier_issues", [])
                ) + list(state.get("quality_issues", []))
                # Inject deterministic pacing feedback alongside rewrite issues
                if writer_issues:
                    pacing_feedback = PacingAgent.format_pacing_feedback(
                        state.get("pacing_report") or {}
                    )
                    if pacing_feedback:
                        writer_issues.append({
                            "type": "pacing",
                            "detail": pacing_feedback,
                            "suggestion": "Adjust rhythm/density per the pacing feedback",
                        })
                if writer_issues:
                    if any(issue.get("nearest_paragraph") and issue["nearest_paragraph"] in state["scene_text"]
                           for issue in writer_issues):
                        # Start with a precise patch when the critic supplies
                        # an exact passage; recheck before escalating.
                        writer_issues.sort(key=lambda issue: not bool(issue.get("nearest_paragraph") and
                                                                       issue["nearest_paragraph"] in state["scene_text"]))
                        mode = "patch"
                    elif iteration >= config.MAX_SCENE_ITERATIONS:
                        mode = "final_patch"
                    elif (state.get("blocking_repeat_count", 0) >= 2
                          or state.get("verifier_repeat_count", 0) >= 2):
                        mode = "patch"
                    else:
                        mode = "rewrite"

                # ── Selective best-of-N: key scenes get scored candidate drafts ──
                n_candidates = self._best_of_n_count(scene, scene_num, scenes_total)
                if n_candidates > 1 and mode == "write":
                    best_text, best_scores = self._generate_best_of_n(
                        chapter_num=chapter_num,
                        scene=scene,
                        scene_context=scene_context,
                        previous_ending=previous_ending,
                        n_candidates=n_candidates,
                        trace_entries=trace_entries,
                        step_counter=step_counter,
                    )
                    if self._cancelled or self._scene_cancelled:
                        return {"status": "cancelled"}
                    if best_text:
                        state["scene_text"] = best_text
                        state["quality_scores"] = best_scores
                        words = len(best_text.split())
                        self._emit("scene_written", {
                            "scene": scene_num,
                            "words": words,
                            "provider": self.writer.last_provider,
                            "best_of_n": n_candidates,
                            "score": (best_scores or {}).get("overall"),
                        })
                        graph_node = SCENE_GRAPH["writer"][0]
                        continue
                    # All candidates failed — fall through to the normal path.

                writer_input = {
                    "mode": mode,
                    "iteration": iteration,
                    "scene_plan": scene,
                    "chapter_num": chapter_num,
                    "context": scene_context,
                    "previous_ending": previous_ending,
                    "original_text": state["scene_text"],
                    "issues": writer_issues,
                    "state_context": state.get("consistency_context", ""),
                    "stream_callback": stream_scene_token,
                }
                writer_result = self._run_agent_step(
                    chapter_num=chapter_num,
                    scene_num=scene_num,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    agent_name="writer",
                    call_fn=lambda: self.writer.run(writer_input),
                    agent_input={
                        "mode": mode,
                        "summary": self._truncate(scene.get("summary", "")),
                        "issues": len(state.get("blocking_issues", [])),
                    },
                )
                if self._cancelled or self._scene_cancelled:
                    return {"status": "cancelled"}
                state["scene_text"] = writer_result["output"]["scene_text"]
                words = len(state["scene_text"].split())
                self._emit("scene_written", {
                    "scene": scene_num,
                    "words": words,
                    "provider": writer_result["output"].get("provider", self.writer.last_provider),
                })
                graph_node = SCENE_GRAPH["writer"][0]
                continue

            if graph_node == "critic":
                self._emit("agent_active", {
                    "agent": "Consistency Engine",
                    "step": f"scene {scene_num}",
                })
                consistency_ctx = self.retriever.retrieve_for_consistency(
                    scene_text=state["scene_text"],
                    characters=scene.get("characters_present"),
                )
                critic_input = {
                    "scene_text": state["scene_text"],
                    "state_context": consistency_ctx,
                    "scene_plan": scene,
                }
                critic_result = self._run_agent_step(
                    chapter_num=chapter_num,
                    scene_num=scene_num,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    agent_name="critic",
                    call_fn=lambda: self.consistency.run(critic_input),
                    agent_input={"scene_words": len(state["scene_text"].split())},
                )
                if self._cancelled or self._scene_cancelled:
                    return {"status": "cancelled"}
                state["consistency_context"] = consistency_ctx
                state["report"] = critic_result["output"]["report"]
                state["blocking_issues"] = self.consistency.get_blocking_issues(state["report"])
                state["non_blocking_issues"] = self.consistency.get_non_blocking_issues(state["report"])
                blocking_count = len(state["blocking_issues"])
                transition_count = len(state["non_blocking_issues"])
                if blocking_count == 0 and transition_count == 0:
                    self._log("Consistency check passed (0 issues)", level="success")
                elif blocking_count == 0:
                    self._log(
                        f"Consistency check: {transition_count} non-blocking state updates detected",
                        level="info",
                        details={"updates": [i.get("detail", "") for i in state["non_blocking_issues"][:3]]},
                    )
                else:
                    self._log(
                        f"Consistency check: {blocking_count} blocking, {transition_count} non-blocking issues",
                        level="warn",
                        details={"issues": [i.get("detail", "") for i in state["blocking_issues"][:3]]},
                    )
                graph_node = SCENE_GRAPH["critic"][0]
                continue

            if graph_node == "decision":
                blocking = bool(state.get("blocking_issues"))
                reached_max_iter = iteration >= config.MAX_SCENE_ITERATIONS
                fingerprint = "|".join(
                    sorted(
                        self.consistency.issue_signature(issue)
                        for issue in state.get("blocking_issues", [])
                    )
                )
                if blocking:
                    if fingerprint and fingerprint == state.get("last_blocking_fingerprint", ""):
                        state["blocking_repeat_count"] += 1
                    else:
                        state["blocking_repeat_count"] = 0
                    state["last_blocking_fingerprint"] = fingerprint
                else:
                    state["blocking_repeat_count"] = 0
                    state["last_blocking_fingerprint"] = ""

                stuck_on_same_issues = blocking and state["blocking_repeat_count"] >= 2

                # ── Oscillation breaker ──────────────────────────────
                # If the exact same set of blocking issues has appeared
                # 3+ times, the writer cannot fix them. Downgrade to
                # non-blocking so the pipeline can proceed.
                if blocking and state["blocking_repeat_count"] >= 3:
                    self._log(
                        f"Scene {scene_num}: oscillation detected — same issues "
                        f"repeated {state['blocking_repeat_count']} times. "
                        "Downgrading remaining blockers to non-blocking.",
                        level="warn",
                        details={
                            "issues": [
                                i.get("detail", "")
                                for i in state.get("blocking_issues", [])[:3]
                            ]
                        },
                    )
                    # Move all remaining blocking issues into non-blocking
                    for issue in state.get("blocking_issues", []):
                        issue["blocking"] = False
                        issue["severity"] = "low"
                        issue["detail"] = (
                            f"[auto-downgraded after {state['blocking_repeat_count']} "
                            f"rewrite attempts] {issue.get('detail', '')}"
                        )
                    state["non_blocking_issues"].extend(state["blocking_issues"])
                    state["blocking_issues"] = []
                    blocking = False

                if step_counter["steps"] >= config.MAX_PIPELINE_STEPS:
                    raise RuntimeError(
                        f"Pipeline step budget exceeded ({config.MAX_PIPELINE_STEPS})"
                    )
                step_counter["steps"] += 1
                
                # Send to editor if no issues, or if we already did the final patch
                if not blocking or (blocking and iteration > config.MAX_SCENE_ITERATIONS):
                    next_action = "editor"
                else:
                    next_action = "writer"

                self._record_trace(
                    trace_entries=trace_entries,
                    chapter_num=chapter_num,
                    scene_num=scene_num,
                    step_idx=step_counter["steps"],
                    agent="decision",
                    agent_input={
                        "blocking": blocking,
                        "iteration": iteration,
                        "blocking_repeat_count": state["blocking_repeat_count"],
                    },
                    agent_output={
                        "blocking_issues": len(state.get("blocking_issues", [])),
                        "non_blocking_issues": len(state.get("non_blocking_issues", [])),
                        "max_iteration_reached": reached_max_iter,
                        "stuck_on_same_issues": stuck_on_same_issues,
                        "next_action": next_action
                    },
                    latency_ms=0.0,
                    next_action=next_action,
                )
                
                if next_action == "writer":
                    if reached_max_iter:
                        self._emit("status", f"Scene {scene_num} reached max iterations; running final targeted patch...")
                        self._log(f"Scene {scene_num} reached max iterations; running final targeted patch", level="warn")
                    elif stuck_on_same_issues:
                        self._emit("status", f"Scene {scene_num} stuck on same issues; running targeted patch...")
                        self._log(f"Scene {scene_num} hit repeated blocker loop; running targeted patch", level="warn")
                    else:
                        self._emit("status", f"Consistency issues in scene {scene_num}. Rewriting (attempt {iteration})...")
                    graph_node = SCENE_GRAPH["decision"][0]
                else:
                    state_updates = state["report"].get("state_updates", {})
                    if state_updates and not blocking:
                        self.state_manager.apply_state_update(state_updates)
                    elif state_updates and blocking:
                        self._log(
                            f"Skipping state updates for scene {scene_num} until blocking issues are resolved",
                            level="warn",
                        )
                    graph_node = SCENE_GRAPH["decision"][1]
                continue

            if graph_node == "editor":
                if hasattr(self.writer, "reserve_edit") and not self.writer.reserve_edit(state["scene_text"]):
                    self._log("Skipping optional polish: scene repair allowance spent")
                    graph_node = SCENE_GRAPH["editor"][0]
                    continue
                self._emit("agent_active", {"agent": "Editor", "step": f"scene {scene_num}"})
                pre_edit_text = state["scene_text"]
                editor_input = {"scene_text": state["scene_text"]}
                editor_result = self._run_agent_step(
                    chapter_num=chapter_num,
                    scene_num=scene_num,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    agent_name="editor",
                    call_fn=lambda: self.editor.run(editor_input),
                    agent_input={"scene_words": len(state["scene_text"].split())},
                )
                if self._cancelled or self._scene_cancelled:
                    return {"status": "cancelled"}
                state["scene_text"] = self._sanitize_generated_text(
                    editor_result["output"]["scene_text"]
                )
                state["scene_text"] = self._remove_repeated_reference_sentences(
                    state["scene_text"],
                    previous_ending,
                )
                try:
                    self._validate_scene_completion(
                        scene_text=state["scene_text"],
                        scene=scene,
                        chapter_num=chapter_num,
                    )
                except RuntimeError as e:
                    self._log(
                        f"Editor output rejected for scene {scene_num}; keeping writer draft",
                        level="warn",
                        details={"reason": str(e)},
                    )
                    # Try to fix the editor output's truncation before giving up
                    fixed_editor = self._fix_truncated_ending(state["scene_text"], scene)
                    try:
                        self._validate_scene_completion(
                            scene_text=fixed_editor, scene=scene, chapter_num=chapter_num,
                        )
                        state["scene_text"] = fixed_editor
                    except RuntimeError:
                        # Editor output unfixable — fall back to writer draft
                        state["scene_text"] = pre_edit_text
                        # Try to fix truncation on the writer draft too
                        state["scene_text"] = self._fix_truncated_ending(state["scene_text"], scene)
                        # Validate the fallback draft but only WARN — never abort a
                        # chapter because the writer produced a short best-effort draft.
                        try:
                            self._validate_scene_completion(
                                scene_text=state["scene_text"],
                                scene=scene,
                                chapter_num=chapter_num,
                            )
                        except RuntimeError as fallback_err:
                            self._log(
                                f"Scene {scene_num} fallback draft also below minimum; "
                                "continuing with best available text",
                                level="warn",
                                details={"reason": str(fallback_err)},
                            )
                graph_node = SCENE_GRAPH["editor"][0]

            if graph_node == "verifier":
                self._emit("agent_active", {
                    "agent": "Verifier",
                    "step": f"scene {scene_num}",
                })
                verifier_report = self._run_verifier(
                    scene_text=state["scene_text"],
                    scene=scene,
                    chapter_num=chapter_num,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                )
                state["verifier_report"] = verifier_report
                v_blocking = verifier_report.get("blocking_issues", [])

                if v_blocking:
                    # Feed verifier issues into the next writer rewrite without
                    # colliding with fresh consistency issues from the critic.
                    known_sigs = {
                        self.consistency.issue_signature(issue)
                        for issue in state.get("blocking_issues", [])
                    }
                    for issue in v_blocking:
                        if self.consistency.issue_signature(issue) not in known_sigs:
                            state.setdefault("verifier_issues", []).append(issue)

                    v_fingerprint = "|".join(sorted(verifier_report.get("signatures", [])))
                    if v_fingerprint and v_fingerprint == state.get("last_verifier_fingerprint", ""):
                        state["verifier_repeat_count"] = state.get("verifier_repeat_count", 0) + 1
                    else:
                        state["verifier_repeat_count"] = 0
                    state["last_verifier_fingerprint"] = v_fingerprint

                    self._log(
                        f"Verifier: {len(v_blocking)} blocking issue(s) in scene {scene_num}",
                        level="warn",
                        details={
                            "issues": [i.get("detail", "") for i in v_blocking[:3]],
                            "repeat_count": state["verifier_repeat_count"],
                        },
                    )

                    if state["verifier_repeat_count"] >= config.VERIFIER_REVIEW_AFTER:
                        state["needs_review"] = True
                        self._log(
                            f"Scene {scene_num}: verifier blocked on the same issues "
                            f"{state['verifier_repeat_count']} times. Escalating to human review.",
                            level="warn",
                            details={
                                "issues": [i.get("detail", "") for i in v_blocking[:5]],
                            },
                        )
                        self._emit("needs_review", {
                            "scene": scene_num,
                            "chapter": chapter_num,
                            "issues": [i.get("detail", "") for i in v_blocking[:5]],
                        })
                        if config.VERIFIER_HARD_STOP:
                            raise RuntimeError(
                                f"Scene {scene_num} in chapter {chapter_num} failed "
                                f"verification {state['verifier_repeat_count']} times and "
                                "VERIFIER_HARD_STOP is enabled."
                            )
                        graph_node = SCENE_GRAPH["verifier"][1]
                    else:
                        graph_node = SCENE_GRAPH["verifier"][0]
                else:
                    non_blocking = verifier_report.get("non_blocking_issues", [])
                    if non_blocking:
                        self._log(
                            f"Verifier: {len(non_blocking)} non-blocking note(s)",
                            level="info",
                            details={"issues": [i.get("detail", "") for i in non_blocking[:3]]},
                        )
                    else:
                        self._log("Verifier passed", level="success")

                    # ── Deterministic quality gate (no LLM cost) ─────────
                    # Score the finished scene; below threshold triggers ONE
                    # guided rewrite with the scorer's issues, then accept.
                    if config.QUALITY_GATE_ENABLED:
                        qc_result = self.quality_ctrl.score(
                            state["scene_text"], scene,
                            previous_ending=previous_ending,
                            context=state.get("consistency_context", ""),
                        )
                        state["quality_scores"] = qc_result.as_dict()
                        # Stash pacing analysis for writer-rewrite injection.
                        state["pacing_report"] = self.pacing.analyze(
                            state["scene_text"], scene
                        )
                        if (qc_result.overall < config.QUALITY_GATE_THRESHOLD
                                and not state.get("quality_rewrite_done")
                                and not state.get("blocking_issues")
                                and iteration < config.MAX_SCENE_ITERATIONS):
                            state["quality_issues"] = [
                                {"type": "quality", "detail": issue, "suggestion": issue}
                                for issue in qc_result.issues[:5]
                            ]
                            state["quality_rewrite_done"] = True
                            self._log(
                                f"Quality gate: score {qc_result.overall:.2f} < "
                                f"{config.QUALITY_GATE_THRESHOLD:.2f} in scene {scene_num}. "
                                "Requesting one guided revision.",
                                level="warn",
                                details={"issues": qc_result.issues[:5]},
                            )
                            self._emit("status", (
                                f"Quality gate flagged scene {scene_num} "
                                f"(score {qc_result.overall:.2f}) — revising..."
                            ))
                            graph_node = SCENE_GRAPH["verifier"][0]
                            continue
                        elif not qc_result.passes:
                            self._log(
                                f"Quality gate: score {qc_result.overall:.2f} below target in "
                                f"scene {scene_num}; accepting best effort.",
                                level="info",
                                details={"scores": state["quality_scores"]},
                            )

                    graph_node = SCENE_GRAPH["verifier"][1]
                continue

        return {
            "status": "complete",
            "scene_text": self._sanitize_generated_text(state["scene_text"]),
            "iterations": iteration,
            "needs_review": bool(state.get("needs_review") or getattr(self.writer, "needs_review", False) is True),
            "verifier_report": state.get("verifier_report"),
            "quality_scores": state.get("quality_scores"),
        }

    # ─── Best-of-N candidate sampling ─────────────────────────────────────

    def _best_of_n_count(self, scene: dict, scene_num: int, scenes_total: int) -> int:
        """How many candidate drafts this scene deserves.

        Key scenes (chapter opener, 'peak' scenes, chapter finale) get
        BEST_OF_N_KEY_SCENES candidates; everything else single-sample.
        """
        n_key = max(1, int(getattr(config, "BEST_OF_N_KEY_SCENES", 1)))
        n_normal = max(1, int(getattr(config, "BEST_OF_N_NORMAL_SCENES", 1)))
        if n_key <= 1:
            return 1
        is_key = (
            scene_num == 1
            or (scene.get("type") == "peak")
            or (scenes_total and scene_num >= scenes_total)
        )
        return n_key if is_key else n_normal

    def _generate_best_of_n(
        self,
        chapter_num: int,
        scene: dict,
        scene_context: str,
        previous_ending: str,
        n_candidates: int,
        trace_entries: list,
        step_counter: dict,
    ):
        """Generate N candidate drafts sequentially and keep the best-scoring.

        Candidates are screened with the deterministic QualityController so no
        extra LLM critic calls are needed. Returns (text, scores_dict) or
        (None, None) when every candidate fails hard.
        """
        scene_num = scene.get("scene_number", "?")
        self._emit("status", (
            f"Key scene {scene_num}: drafting {n_candidates} candidates..."
        ))
        best_text, best_score, best_scores = "", -1.0, None

        for attempt in range(n_candidates):
            if self._cancelled or self._scene_cancelled:
                break
            try:
                candidate_input = {
                    "mode": "write",
                    "iteration": 1,
                    "scene_plan": scene,
                    "chapter_num": chapter_num,
                    "context": scene_context,
                    "previous_ending": previous_ending,
                    "original_text": "",
                    "issues": [],
                    "state_context": "",
                    # No streaming: only the winning draft reaches the UI feed.
                    "stream_callback": None,
                    "candidate": attempt + 1,
                }
                result = self.writer.run(candidate_input)
                text = (result or {}).get("scene_text", "") if isinstance(result, dict) else ""
                if not text or len(text.split()) < 120:
                    continue
                qc = self.quality_ctrl.score(
                    text, scene, previous_ending=previous_ending, context=scene_context,
                )
                self._record_trace(
                    trace_entries=trace_entries,
                    chapter_num=chapter_num,
                    scene_num=scene_num,
                    step_idx=step_counter["steps"] + 1,
                    agent="writer_candidate",
                    agent_input={"candidate": attempt + 1},
                    agent_output={"words": len(text.split()), **qc.as_dict()},
                    latency_ms=0.0,
                    next_action="select_best",
                )
                self._log(
                    f"Candidate {attempt + 1}/{n_candidates} scored {qc.overall:.2f}",
                    details={"issues": qc.issues[:3]},
                )
                if qc.overall > best_score:
                    best_text, best_score, best_scores = text, qc.overall, qc.as_dict()
            except Exception as exc:
                logger.warning(
                    "Best-of-N candidate %s failed for scene %s: %s",
                    attempt + 1, scene_num, exc,
                )

        if best_text:
            self._emit("status", (
                f"Selected best of {n_candidates} drafts for scene {scene_num} "
                f"(score {best_score:.2f})"
            ))
        return (best_text, best_scores) if best_text else (None, None)

    def _verifier_windows(self, chapter_num: int, state: dict) -> tuple[list[str], list[str]]:
        """Return (allowed_steps, forbidden_steps) for the verifier's LLM pass."""
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        if not steps or self._premise_exhausted_from_state(steps, state):
            return [], []
        allowed_idx = self._allowed_premise_step_index_from_state(chapter_num, steps, state)
        n = config.PREMISE_STEPS_PER_CHAPTER
        start_idx = max(0, allowed_idx - n + 1)
        return steps[start_idx:allowed_idx + 1], steps[allowed_idx + 1:]

    def _run_verifier(
        self,
        scene_text: str,
        scene: dict,
        chapter_num: int,
        trace_entries: list,
        step_counter: dict,
    ) -> dict:
        """Run the post-generation verifier. Returns the verification report."""
        if not config.VERIFIER_ENABLED:
            return {
                "is_consistent": True,
                "blocking_issues": [],
                "non_blocking_issues": [],
                "issues": [],
                "signatures": [],
                "checks": [],
                "needs_review": False,
            }
        state = self.state_manager.state
        allowed_steps, forbidden_steps = self._verifier_windows(chapter_num, state)
        run_llm = config.VERIFIER_LLM_ALWAYS or (
            self._backend in {"groq", "gemini", "openrouter"}
        )
        verifier_input = {
            "scene_text": scene_text,
            "state_manager": self.state_manager,
            "scene_plan": scene,
            "chapter_num": chapter_num,
            "allowed_steps": allowed_steps,
            "forbidden_steps": forbidden_steps,
            "narrative_phase": state.get("metadata", {}).get("narrative_phase", ""),
            "premise_violation_fn": self._future_premise_violations,
            "run_llm": run_llm,
        }
        result = self._run_agent_step(
            chapter_num=chapter_num,
            scene_num=scene.get("scene_number", "?"),
            trace_entries=trace_entries,
            step_counter=step_counter,
            agent_name="verifier",
            call_fn=lambda: self.verifier.run(verifier_input),
            agent_input={"scene_words": len(scene_text.split())},
        )
        return result["output"]["report"]

    _MAX_SCENE_RETRIES = 2

    def _resilient_scene_generation(
        self,
        scene_text: str,
        scene: dict,
        chapter_num: int,
        scene_context: str,
        previous_ending: str,
        trace_entries: list,
        step_counter: dict,
    ) -> str:
        """Validate a scene and automatically retry or fix if it is
        truncated/incomplete, instead of crashing the pipeline."""
        scene_num = scene.get("scene_number", "?")

        for attempt in range(self._MAX_SCENE_RETRIES + 1):
            if self._cancelled or self._scene_cancelled:
                return scene_text

            # Try to fix truncated endings before full validation
            scene_text = self._fix_truncated_ending(scene_text, scene)

            if self._cancelled or self._scene_cancelled:
                return scene_text

            try:
                self._validate_scene_completion(
                    scene_text=scene_text,
                    scene=scene,
                    chapter_num=chapter_num,
                )
                return scene_text  # Passed validation
            except RuntimeError as e:
                words_count = len((scene_text or "").split())
                if getattr(self.writer, "_call_budget", None) == 0:
                    if words_count >= 100:
                        self.writer.needs_review = True
                        self._log("Validation still needs attention; preserving draft after repair budget", level="warn")
                        self._emit("needs_review", {"scene": scene_num, "reason": str(e)})
                        return scene_text
                remaining = self._MAX_SCENE_RETRIES - attempt
                if remaining > 0 and not (self._cancelled or self._scene_cancelled):
                    self._log(
                        f"Scene {scene_num} validation failed: {e}. "
                        f"Auto-retrying ({remaining} attempt(s) left)...",
                        level="warn",
                    )
                    time.sleep(3)  # Brief pause before retry
                    if self._cancelled or self._scene_cancelled:
                        break
                    try:
                        retry_result = self._run_scene_graph(
                            chapter_num=chapter_num,
                            scene=scene,
                            scene_context=scene_context,
                            previous_ending=previous_ending,
                            trace_entries=trace_entries,
                            step_counter=step_counter,
                        )
                        if retry_result.get("status") == "cancelled":
                            break
                        scene_text = self._sanitize_generated_text(
                            retry_result["scene_text"]
                        )
                        scene_text = self._remove_repeated_reference_sentences(
                            scene_text, previous_ending
                        )
                        continue  # Re-validate the new text
                    except PipelineCancelledError:
                        break
                    except Exception as retry_err:
                        self._log(
                            f"Scene {scene_num} retry generation failed: {retry_err}",
                            level="warn",
                        )
                else:
                    # All retries exhausted
                    if len((scene_text or "").split()) < 100:
                        raise RuntimeError(
                            f"Scene {scene_num} in chapter {chapter_num} failed generation: "
                            f"prose is empty or below minimum words ({len((scene_text or '').split())} words; minimum 100 required). "
                            f"Last error: {e}"
                        )
                    self._log(
                        f"Scene {scene_num} could not pass validation after "
                        f"{self._MAX_SCENE_RETRIES} retries. "
                        "Continuing with best available text.",
                        level="warn",
                        details={"last_error": str(e)},
                    )
                    break

        if len((scene_text or "").split()) < 100:
            raise RuntimeError(
                f"Scene {scene_num} in chapter {chapter_num} failed generation: "
                f"prose is empty or below minimum words ({len((scene_text or '').split())} words; minimum 100 required)."
            )
        return scene_text

    # ── Character lifecycle / age-awareness ──────────────────────────
    # Characters born during the story (children, babies) must be written
    # age-appropriately.  This method infers a lifecycle stage from the
    # premise text + the chapter we're currently generating.

    # ─── Interactive Scene-by-Scene Manual Generation ─────────────────


    # ─── Project Setup ────────────────────────────────────────────────

    def create_project(
        self, title, genre, premise, characters=None, themes=None, setting=""
    ) -> dict:
        state = self.state_manager.initialize(
            title=title, genre=genre, premise=premise,
            characters=characters or {}, themes=themes or [], setting=setting,
        )
        self._emit("project_created", {"title": title, "genre": genre})
        logger.info(f"Project '{title}' created at {self.project_dir}")
        return state

    def load_project(self) -> dict:
        state = self.state_manager.load()
        trait_norm = self.state_manager.normalize_character_traits()
        if trait_norm.get("traits_removed", 0):
            logger.info(
                "Normalized character traits on load: %s traits removed across %s characters",
                trait_norm.get("traits_removed", 0),
                trait_norm.get("characters_touched", 0),
            )
            state = self.state_manager.load()
        # Set genre on writer and editor so they know routing and tone
        genre = state.get("metadata", {}).get("genre", "")
        if hasattr(self, "writer"):
            self.writer.set_genre(genre)
        if hasattr(self, "editor"):
            self.editor.set_genre(genre)
        return state

    def get_project_info(self) -> dict:
        state = self.state_manager.state
        stats = self.vector_store.get_stats()
        chapters = self._list_chapters()
        return {
            "name": self.project_name,
            "title": state["metadata"]["title"],
            "genre": state["metadata"]["genre"],
            "current_chapter": state["metadata"]["current_chapter"],
            "total_scenes": state["metadata"]["total_scenes_written"],
            "chapters_written": len(chapters),
            "vector_chunks": stats["total_vectors"],
            "characters": list(state["characters"].keys()),
        }

    # ─── Chapter Generation ──────────────────────────────────────────

    def generate_chapter(self, pacing: str = "moderate", manual_spec: Optional[dict] = None) -> dict:
        """Generate a chapter and roll back partially committed persistence on failure."""
        snapshot = self.state_manager.load()
        previous_chapter = int(snapshot.get("metadata", {}).get("current_chapter", 0))
        chapter_num = previous_chapter + 1
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        old_content = None
        if os.path.exists(chapter_path):
            with open(chapter_path, "r", encoding="utf-8") as handle:
                old_content = handle.read()
        try:
            return self._generate_chapter_impl(pacing=pacing, manual_spec=manual_spec)
        except Exception:
            self.state_manager.replace_state(snapshot, action="rollback_failed_chapter")
            self.vector_store.prune_chapters(previous_chapter)
            if old_content is None:
                if os.path.exists(chapter_path):
                    os.remove(chapter_path)
            else:
                with open(chapter_path, "w", encoding="utf-8") as handle:
                    handle.write(old_content)
            raise

    def _generate_chapter_impl(self, pacing: str = "moderate", manual_spec: Optional[dict] = None) -> dict:
        """Generate the next chapter through the full pipeline."""
        self.state_manager.normalize_character_traits()
        state = self.state_manager.load()
        # Exact input plus the state fingerprint scopes crash-recovery caches.
        import hashlib
        cache_state = json.loads(json.dumps(state))
        for volatile in ("updated_at", "state_version"):
            cache_state.get("metadata", {}).pop(volatile, None)
        cache_scope = hashlib.sha256(json.dumps(
            [self.project_name, cache_state, pacing, manual_spec], sort_keys=True,
            ensure_ascii=False, default=str).encode()).hexdigest()
        for agent in (self.architect, self.planner, self.consistency, self.editor, self.verifier):
            if hasattr(agent.model, "_cache_scope"):
                agent.model._cache_scope = cache_scope
        for model in (self.writer.primary, self.writer.fallback):
            if hasattr(model, "_cache_scope"):
                model._cache_scope = cache_scope

        # ── Self-healing state sync ───────────────────────────────────────
        # If chapter files exist on disk but state.current_chapter is behind
        # (e.g. after a reset or mid-chapter crash), fast-forward the state
        # pointer so we never regenerate already-written content.
        state_chapter = int(state["metadata"].get("current_chapter", 0))
        disk_chapter = state_chapter
        while True:
            candidate = disk_chapter + 1
            candidate_path = os.path.join(self.chapters_dir, f"chapter_{candidate:03d}.md")
            if os.path.exists(self._wip_path(candidate)):
                break  # A progressively saved chapter is still uncommitted.
            if os.path.exists(candidate_path):
                disk_chapter = candidate
            else:
                break
        if disk_chapter > state_chapter:
            self._log(
                f"State pointer was behind disk: advancing current_chapter "
                f"from {state_chapter} → {disk_chapter}",
                level="warn",
            )
            # Patch the in-memory state; a full prune_after_chapter is not
            # needed here — we just need the chapter counter to be correct.
            self.state_manager._transition(
                "auto_advance_chapter_pointer",
                {"from": state_chapter, "to": disk_chapter},
                lambda s: {**s, "metadata": {**s["metadata"], "current_chapter": disk_chapter}},
            )
            state = self.state_manager.load()
        # ─────────────────────────────────────────────────────────────────

        chapter_num = state["metadata"]["current_chapter"] + 1
        resume_wip = self._load_wip(chapter_num)
        if resume_wip and (self._wip_has_corrupt_scenes(resume_wip) or
                           resume_wip.get("source_premise", state["metadata"].get("premise", "")) != state["metadata"].get("premise", "")):
            resume_wip = None
        if resume_wip and resume_wip.get("cache_scope"):
            for agent in (self.architect, self.planner, self.consistency, self.editor, self.verifier):
                if hasattr(agent.model, "_cache_scope"):
                    agent.model._cache_scope = resume_wip["cache_scope"]
            self.writer.primary._cache_scope = resume_wip["cache_scope"]
        chapter_start_time = time.time()

        # If cancellation was requested (e.g. between chapters in a batch run),
        # honour it instead of starting a fresh chapter. Only a brand-new
        # generation (fresh orchestrator) reaches the reset below.
        if self._cancelled:
            self._log("Chapter skipped: cancellation was requested.", level="warn")
            return self._cancel_result(chapter_num)
        self._cancelled = False

        self._emit("chapter_start", {"chapter": chapter_num})
        self._log(f"═══ Starting Chapter {chapter_num} generation ═══", level="header",
                  details={"pacing": pacing, "project": self.project_name})
        log_entries = []
        trace_entries = []
        step_counter = {"steps": 0}
        estimated_tokens_used = 0
        graph_node = "start"
        manual_mode = bool(manual_spec)
        continuity_recovery_applied = False

        try:
            # Step 0: Re-anchor if needed
            if (chapter_num > 1 and
                    (chapter_num - 1) % config.REANCHOR_EVERY_N_CHAPTERS == 0):
                self._emit("status", "Re-anchoring narrative state...")
                self._log("Re-anchoring narrative state to prevent drift...", level="info")
                t0 = time.time()
                self.architect.reanchor()
                self._log(f"Re-anchoring complete in {time.time() - t0:.1f}s", level="success")
                log_entries.append({"step": "reanchor", "status": "done"})

            # Step 1: Retrieve context for planning
            graph_node = PIPELINE_GRAPH["start"][0]
            self._emit("agent_active", {"agent": "Retriever", "step": "context"})
            self._log("Retriever: assembling story context for planning...",
                      details={"vector_chunks": self.vector_store.get_stats()["total_vectors"]})
            previous_chapter_ending = self._previous_chapter_ending(chapter_num)
            plan_context = self._append_continuity_anchor(
                self.state_manager.get_context_window(include_premise=False),
                previous_chapter_ending,
            )
            plan_context = self._append_character_introduction_anchor(
                plan_context,
                chapter_num,
                state,
            )
            plan_context = self._append_premise_step_anchor(
                plan_context,
                chapter_num,
                state,
            )
            plan_context = self._append_used_titles_anchor(
                plan_context,
                state,
            )

            # Inject tension curve and motif summaries for architect awareness
            tension_summary = TensionTracker.get_tension_summary(state)
            if tension_summary:
                plan_context = f"{plan_context.rstrip()}\n\n{tension_summary}\n"
            motif_summary = MotifTracker.get_motif_summary(state)
            if motif_summary:
                plan_context = f"{plan_context.rstrip()}\n\n{motif_summary}\n"

            self._log(f"Context assembled: {len(plan_context)} chars",
                      details={"characters": list(state.get('characters', {}).keys())})

            # Step 2: Architect plans chapter
            self._emit("agent_active", {"agent": "Story Architect", "step": "planning"})
            self._log(f"Story Architect: planning chapter {chapter_num}...",
                      details={"model": self.architect.model.get_name(), "backend": self._active_backend})
            if self._cancelled:
                return self._cancel_result(chapter_num)

            graph_node = PIPELINE_GRAPH[graph_node][0]
            if resume_wip and resume_wip.get("chapter_plan") and resume_wip.get("scene_plans"):
                chapter_plan = resume_wip["chapter_plan"]
                arch_time = 0.0
                self._log("Restored checkpointed chapter plan")
            elif manual_mode:
                chapter_plan = manual_spec["chapter_plan"]
                self._log("Manual chapter plan accepted", level="success")
                arch_time = 0.0
            else:
                steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
                architect_input = {
                    "chapter_num": chapter_num,
                    "context": plan_context,
                    "pacing": pacing,
                    "premise_steps": steps,
                    "current_step": self._allowed_premise_step_index_from_state(chapter_num, steps, state) + 1,
                    "used_titles": [s.get("chapter_title") for s in state.get("plot", {}).get("chapter_summaries", []) if s.get("chapter_title")],
                }
                architect_result = self._run_agent_step(
                    chapter_num=chapter_num,
                    scene_num=0,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    agent_name="planner",
                    call_fn=lambda: self.architect.run(architect_input),
                    agent_input={
                        "chapter_num": chapter_num,
                        "context_chars": len(plan_context),
                        "pacing": pacing,
                    },
                )
                chapter_plan = architect_result["output"]
                try:
                    self._validate_plan_premise_order(chapter_plan, chapter_num, state)
                    self._validate_plan_character_introductions(chapter_plan, chapter_num, state)
                except RuntimeError as e:
                    original_error = str(e)
                    continuity_recovery_applied = True
                    chapter_plan = self._repair_chapter_plan_to_premise_cursor(
                        chapter_plan,
                        chapter_num,
                        pacing,
                        state,
                    )
                    chapter_plan = self._inject_missing_character_introductions(
                        chapter_plan,
                        chapter_num,
                        state,
                    )
                    try:
                        self._validate_plan_premise_order(chapter_plan, chapter_num, state)
                        self._validate_plan_character_introductions(chapter_plan, chapter_num, state)
                    except RuntimeError as re_err:
                        # The repaired plan itself still trips the validator — this can
                        # happen when the window steps share tokens with later steps.
                        # Trust the repair and continue; the anchor prompt will guide
                        # the writer away from future content.
                        self._log(
                            "Repaired chapter plan has residual premise markers; continuing with best repair",
                            level="warn",
                            details={"reason": str(re_err)},
                        )
                    self._log(
                        "Architect continuity issue auto-repaired",
                        level="warn",
                        details={
                            "reason": original_error,
                            "events": chapter_plan.get("key_events", []),
                        },
                    )
                arch_time = trace_entries[-1]["latency_ms"] / 1000.0
            self._emit("chapter_planned", {"plan": chapter_plan})
            self._log(f"Chapter planned: \"{chapter_plan.get('chapter_title', '?')}\"",
                      level="success",
                      details={
                          "time": f"{arch_time:.1f}s",
                          "tone": chapter_plan.get("tone"),
                          "events": chapter_plan.get("key_events", []),
                          "arcs": chapter_plan.get("character_arcs", {}),
                      })
            log_entries.append({
                "step": "architect", "status": "done",
                "title": chapter_plan.get("chapter_title"),
            })

            # Step 3: Planner decomposes into scenes
            self._emit("agent_active", {"agent": "Scene Planner", "step": "decomposing"})
            self._log("Scene Planner: decomposing chapter into scenes...",
                      details={"model": self.planner.model.get_name(), "backend": self._active_backend})
            if self._cancelled:
                return self._cancel_result(chapter_num)

            graph_node = PIPELINE_GRAPH[graph_node][0]
            if resume_wip and resume_wip.get("scene_plans"):
                scenes = resume_wip["scene_plans"]
                scene_plan = {"scenes": scenes}
                plan_time = 0.0
                self._log("Restored checkpointed scene sequence")
            elif manual_mode:
                scenes = list(manual_spec.get("scenes", []))
                scene_plan = {"scenes": scenes}
                plan_time = 0.0
                self._log("Manual scene sequence accepted", level="success")
            else:
                seen_names = set()
                char_names = []
                for name in state.get("characters", {}).keys():
                    key = name.lower()
                    if key not in seen_names:
                        seen_names.add(key)
                        char_names.append(name)
                planner_input = {
                    "chapter_plan": chapter_plan,
                    "context": plan_context,
                    "character_names": char_names,
                }
                planner_result = self._run_agent_step(
                    chapter_num=chapter_num,
                    scene_num=0,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    agent_name="scene_planner",
                    call_fn=lambda: self.planner.run(planner_input),
                    agent_input={
                        "chapter_title": chapter_plan.get("chapter_title", ""),
                        "characters": char_names,
                    },
                )
                scene_plan = planner_result["output"]
                plan_time = trace_entries[-1]["latency_ms"] / 1000.0
                scenes = scene_plan.get("scenes", [])
                try:
                    self._validate_scene_premise_order(scenes, chapter_num, state)
                    self._validate_scene_character_introductions(scenes, chapter_num, state)
                except RuntimeError as e:
                    original_error = str(e)
                    continuity_recovery_applied = True
                    scenes = self._repair_scene_plan_to_chapter_plan(chapter_plan, chapter_num, state)
                    scene_plan["scenes"] = scenes
                    try:
                        self._validate_scene_premise_order(scenes, chapter_num, state)
                        self._validate_scene_character_introductions(scenes, chapter_num, state)
                    except RuntimeError as re_err:
                        # Repair is best-effort; if residual markers remain, log and
                        # continue — the scene writer will be anchored by the prompt.
                        self._log(
                            "Repaired scene plan has residual premise markers; continuing with best repair",
                            level="warn",
                            details={"reason": str(re_err)},
                        )
                    self._log(
                        "Scene planner continuity issue auto-repaired",
                        level="warn",
                        details={
                            "reason": original_error,
                            "scenes": [scene.get("summary", "") for scene in scenes],
                        },
                    )
            self._emit("scenes_planned", {
                "count": len(scenes),
                "types": [s["type"] for s in scenes],
            })
            self._log(f"Scenes planned: {len(scenes)} scenes in {plan_time:.1f}s",
                      level="success",
                      details={
                          "types": [s["type"] for s in scenes],
                          "word_targets": [s.get("word_target", 600) for s in scenes],
                      })
            log_entries.append({
                "step": "planner", "status": "done", "scenes": len(scenes),
            })

            # Step 4: Generate each scene
            chapter_text_parts = []
            previous_ending = ""

            # For chapter 2+, carry over the ending from the previous chapter
            if previous_chapter_ending:
                previous_ending = previous_chapter_ending
                self._log(f"Loaded ending from chapter {chapter_num - 1} for continuity")

            # Check for WIP checkpoint (resume after crash)
            if continuity_recovery_applied:
                self._clear_pending_chapter_artifacts(chapter_num)
            wip = None if continuity_recovery_applied else self._load_wip(chapter_num)
            start_scene_idx = 0
            if wip and self._wip_has_corrupt_scenes(wip):
                self._log(
                    f"Ignoring WIP checkpoint for chapter {chapter_num}: corrupt meta-output scene detected",
                    level="warn",
                )
                wip = None
            if wip and wip.get("completed_scenes"):
                start_scene_idx = len(wip["completed_scenes"])
                chapter_text_parts = [s["text"] for s in wip["completed_scenes"]]
                if chapter_text_parts:
                    previous_ending = self._extract_ending(chapter_text_parts[-1])
                self._log(f"Resuming from WIP checkpoint: {start_scene_idx}/{len(scenes)} scenes done",
                          level="warn")
                self._emit("status", f"Resuming from scene {start_scene_idx + 1}")
                for saved in wip["completed_scenes"]:
                    if saved.get("needs_review"):
                        log_entries.append({"step": f"scene_{saved['scene']}", "needs_review": True, "status": "resumed"})

            graph_node = PIPELINE_GRAPH[graph_node][0]
            # Best-scored passage of this chapter (style-anchor candidate)
            chapter_best_passage = {"score": None, "text": ""}
            for i, scene in enumerate(scenes):
                if i < start_scene_idx:
                    continue  # Skip already-completed scenes
                if self._cancelled:
                    return self._cancel_result(chapter_num)

                scene_num = scene["scene_number"]
                scene_start_time = time.time()
                self._emit("scene_start", {
                    "scene": scene_num, "total": len(scenes),
                    "type": scene["type"],
                })
                self._log(f"─── Scene {scene_num}/{len(scenes)} ({scene['type']}) ───",
                          level="header",
                          details={
                              "summary": scene.get("summary", "")[:120],
                              "characters": scene.get("characters_present", []),
                              "location": scene.get("location", ""),
                              "word_target": scene.get("word_target", 600),
                          })

                # 4a: Inject continuity metadata into scene plan
                # prev_location enables the writer prompt to detect location changes
                # and mandate a transition paragraph automatically.
                # Use the actual plan location of the previous scene if available, otherwise fall back to parsing text.
                if i > 0 and i - 1 < len(scenes):
                    scene["prev_location"] = scenes[i - 1].get("location", "")
                else:
                    scene["prev_location"] = self._extract_scene_location(previous_ending)

                # narrative_bridge explains WHY this scene follows the previous one.
                # Pull it from the planner-generated field or build a minimal default.
                if not scene.get("narrative_bridge"):
                    prev_summary = ""
                    if i > 0:
                        prev_summary = scenes[i - 1].get("summary", "")
                    if prev_summary:
                        scene["narrative_bridge"] = (
                            f"This scene follows directly after: {prev_summary[:120]}"
                        )

                # Inject character lifecycle profiles so the writer knows ages
                # (e.g. Leo is a baby born in Act 4, not an adult).
                scene["character_profiles"] = self._build_character_profiles(
                    scene, chapter_num
                )

                # 4a: Retrieve context for this scene
                self._emit("agent_active", {
                    "agent": "Retriever", "step": f"scene {scene_num}",
                })
                self._log(f"Retriever: fetching context for scene {scene_num}...")
                _cloud = self._backend in {"groq", "gemini"}
                scene_context = self.retriever.retrieve_context(
                    scene_plan=scene,
                    chapter_num=chapter_num,
                    previous_ending=previous_ending,
                    top_k=config.CLOUD_TOP_K_RETRIEVAL if _cloud else None,
                    max_chars=config.CLOUD_CONTEXT_CHARS if _cloud else None,
                )

                # ── Enrich writer context with completed-scene recap ─────────────
                # The retriever returns generic vector-store context. We append a
                # summary of scenes already written in THIS chapter so the writer
                # can avoid repeating them.
                if chapter_text_parts:
                    scene_recap_parts = []
                    for idx, st in enumerate(chapter_text_parts):
                        plan_label = ""
                        plan_loc = ""
                        if idx < len(scenes):
                            plan_label = scenes[idx].get("summary", "")[:80]
                            plan_loc = scenes[idx].get("location", "")
                        loc_str = f" [at {plan_loc}]" if plan_loc else ""
                        ending_snip = self._extract_ending(st, max_chars=150)
                        scene_recap_parts.append(
                            f"  Scene {idx + 1}{loc_str} ({plan_label}): ...{ending_snip}"
                        )
                    scene_context = (
                        f"{scene_context.rstrip()}\n\n"
                        "=== SCENES ALREADY WRITTEN IN THIS CHAPTER ===\n"
                        + "\n".join(scene_recap_parts)
                        + "\n=== END ===\n"
                        "CRITICAL: Do NOT repeat, recap, or re-describe any of the events above. "
                        "Continue the story from where Scene " + str(len(chapter_text_parts)) + " ended."
                    )

                self._log(f"Context retrieved: {len(scene_context)} chars",
                          details={"top_k": config.TOP_K_RETRIEVAL})

                # Inject character voice guidance into scene context
                voice_guidance = self.voice.build_voice_guidance(
                    scene.get("characters_present", []),
                    state.get("characters", {}),
                )
                if voice_guidance:
                    scene_context = f"{scene_context.rstrip()}\n\n{voice_guidance}\n"

                # 4b-4f: Explicit scene execution graph
                scene_result = self._run_scene_graph(
                    chapter_num=chapter_num,
                    scene=scene,
                    scene_context=scene_context,
                    previous_ending=previous_ending,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                    scenes_total=len(scenes),
                )
                if scene_result.get("status") == "cancelled":
                    return self._cancel_result(chapter_num)
                if self._cancelled:
                    return self._cancel_result(chapter_num)
                if scene_result.get("needs_review"):
                    self._log(
                        f"Scene {scene.get('scene_number')} flagged NEEDS REVIEW — "
                        "persisting WIP for human inspection.",
                        level="warn",
                    )

                scene_text = self._sanitize_generated_text(scene_result["scene_text"])
                scene_text = self._remove_repeated_reference_sentences(
                    scene_text,
                    previous_ending,
                )
                retries = max(0, scene_result["iterations"] - 1)
                scene_text = self._resilient_scene_generation(
                    scene_text=scene_text,
                    scene=scene,
                    chapter_num=chapter_num,
                    scene_context=scene_context,
                    previous_ending=previous_ending,
                    trace_entries=trace_entries,
                    step_counter=step_counter,
                )
                if self._cancelled:
                    return self._cancel_result(chapter_num)
                post_edit_words = len(scene_text.split())
                estimated_tokens_used += int(post_edit_words * 1.35)

                chapter_text_parts.append(scene_text)
                previous_ending = self._extract_ending(scene_text)
                self._ensure_scene_characters_known(scene)

                # Track the chapter's best-scored passage for the style anchor
                qc_scores = scene_result.get("quality_scores") or {}
                qc_overall = qc_scores.get("overall")
                if (qc_overall is not None
                        and qc_overall >= (chapter_best_passage["score"] or -1.0)):
                    chapter_best_passage = {"score": qc_overall, "text": scene_text}

                # Post-scene pacing analysis (deterministic, no LLM)
                pacing_report = self.pacing.analyze(scene_text, scene)
                pacing_issues = pacing_report.get("issues", [])
                if pacing_issues:
                    self._log(
                        f"Pacing analysis: {pacing_report['overall_pace']} pace, "
                        f"{len(pacing_issues)} issue(s)",
                        level="info",
                        details={
                            "issues": [i.get("type", "") for i in pacing_issues],
                            "word_count": pacing_report.get("word_count", 0),
                        },
                    )
                else:
                    self._log(
                        f"Pacing analysis: {pacing_report['overall_pace']} pace ✓",
                        level="success",
                    )

                # Post-scene narrative evolution
                try:
                    self._emit("status", "Analyzing narrative evolution...")
                    evolve_after_scene(
                        scene_text=scene_text,
                        scene_plan=scene,
                        chapter_num=chapter_num,
                        scene_num=scene_num,
                        state_manager=self.state_manager,
                        llm=self._active_planning_model(),
                        compact_mode=(self._backend in {"groq", "gemini"}),
                        progress_callback=lambda msg: self._log(msg, level="info"),
                    )
                    self._log("Narrative evolution complete", level="success")
                except PipelineCancelledError:
                    return self._cancel_result(chapter_num)
                except Exception as e:
                    self._log(
                        f"Evolution engine error (non-fatal): {e}",
                        level="warn",
                    )

                scene_elapsed = time.time() - scene_start_time
                self._emit("scene_complete", {
                    "scene": scene_num,
                    "words": post_edit_words,
                    "text": scene_text,
                })
                self._log(f"Scene {scene_num} complete: {post_edit_words} words, {scene_elapsed:.1f}s total",
                          level="success")

                log_entries.append({
                    "step": f"scene_{scene_num}", "status": "done",
                    "needs_review": bool(scene_result.get("needs_review") or getattr(self.writer, "needs_review", False) is True),
                    "words": post_edit_words,
                    "provider": self.writer.last_provider,
                    "consistency_retries": retries,
                    "time_seconds": round(scene_elapsed, 1),
                })

                # Save WIP checkpoint after each scene
                review_flags = {int(entry["step"].split("_")[-1]): bool(entry.get("needs_review"))
                                for entry in log_entries if entry.get("step", "").startswith("scene_")}
                completed = [{"scene": s + 1, "text": t,
                              "needs_review": review_flags.get(s + 1, False)}
                             for s, t in enumerate(chapter_text_parts)]
                self._save_wip(chapter_num, completed, chapter_plan, scenes)

                if estimated_tokens_used > config.MAX_TOKEN_BUDGET:
                    self._emit("status", "Token budget reached; chapter saved as WIP.")
                    self._log(
                        f"Chapter paused after scene {scene_num}: token budget exceeded",
                        level="warn",
                        details={
                            "estimated_tokens": estimated_tokens_used,
                            "budget": config.MAX_TOKEN_BUDGET,
                            "completed_scenes": len(chapter_text_parts),
                            "planned_scenes": len(scenes),
                        },
                    )
                    raise RuntimeError(
                        f"Chapter {chapter_num} paused after scene {scene_num}: "
                        "token budget reached before all scenes completed. "
                        "WIP checkpoint preserved; retry later to resume."
                    )

                # Quota admission owns pacing; avoid an unconditional scene delay.

                # Save chapter file progressively so Reader shows it building up
                chapter_title = chapter_plan.get("chapter_title", f"Chapter {chapter_num}")
                separator = "\n\n* * *\n\n"
                chapter_text = separator.join(chapter_text_parts)
                full_chapter = self._sanitize_generated_text(
                    f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
                )
                chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
                with open(chapter_path, "w", encoding="utf-8") as f:
                    f.write(full_chapter)

            # Step 5: Assemble chapter
            graph_node = PIPELINE_GRAPH[graph_node][0]
            if not chapter_text_parts:
                raise RuntimeError(
                    "Chapter generation terminated before any scene text was produced."
                )
            if len(chapter_text_parts) < len(scenes):
                self._save_wip(
                    chapter_num,
                    [{"scene": s + 1, "text": t} for s, t in enumerate(chapter_text_parts)],
                    chapter_plan,
                    scenes,
                )
                raise RuntimeError(
                    f"Chapter {chapter_num} incomplete: generated "
                    f"{len(chapter_text_parts)}/{len(scenes)} scenes. "
                    "WIP checkpoint preserved; retry later to resume."
                )
            chapter_title = chapter_plan.get("chapter_title", f"Chapter {chapter_num}")
            for s_idx, part in enumerate(chapter_text_parts):
                if len(part.split()) < 100:
                    raise RuntimeError(
                        f"Chapter {chapter_num} cannot be assembled: Scene {s_idx + 1} has insufficient prose "
                        f"({len(part.split())} words; expected at least 100)."
                    )
            total_words_check = sum(len(p.split()) for p in chapter_text_parts)
            if total_words_check < 500:
                raise RuntimeError(
                    f"Chapter {chapter_num} cannot be finalized: total words ({total_words_check}) "
                    f"below minimum threshold (500 words)."
                )
            separator = "\n\n* * *\n\n"
            chapter_text = separator.join(chapter_text_parts)
            full_chapter = self._sanitize_generated_text(
                f"# Chapter {chapter_num}: {chapter_title}\n\n{chapter_text}"
            )

            # Step 6: Store
            graph_node = PIPELINE_GRAPH[graph_node][0]
            self._emit("status", "Saving chapter...")
            chapter_path = os.path.join(
                self.chapters_dir, f"chapter_{chapter_num:03d}.md"
            )
            with open(chapter_path, "w", encoding="utf-8") as f:
                f.write(full_chapter)
            self._save_scene_outline(chapter_num, scenes, full_chapter)

            # Generate chapter summary from what was ACTUALLY written (not just the plan)
            # Use the first 500 chars of each scene to build a real summary
            completed_scene_count = len(chapter_text_parts)
            actual_summary = " ".join(
                part.strip()[:150] + "..." for part in chapter_text_parts[:3]
            )
            plan_summary = chapter_plan.get("plot_direction", "")
            summary = f"{plan_summary} | Written content: {actual_summary[:400]}"
            title = chapter_plan.get("chapter_title", "")
            self.state_manager.add_chapter_summary(chapter_num, summary, title)
            self.state_manager.increment_scene_count(completed_scene_count)

            # Persist the chapter's best-scored passage as a style anchor for
            # future chapters (ring buffer of recent exemplars).
            if (chapter_best_passage.get("text")
                    and (chapter_best_passage.get("score") or 0.0)
                    >= config.QUALITY_GATE_THRESHOLD):
                try:
                    self.state_manager.record_style_exemplar(
                        chapter=chapter_num,
                        score=chapter_best_passage["score"],
                        text=chapter_best_passage["text"],
                    )
                    self._log(
                        f"Style anchor recorded "
                        f"(score {chapter_best_passage['score']:.2f})",
                        level="info",
                    )
                except Exception as exc:
                    self._log(f"Style anchor recording failed (non-fatal): {exc}",
                              level="warn")

            # ── Persist the premise step cursor ──────────────────────────────
            # Record which premise step index was covered last so the NEXT
            # chapter's planning starts exactly from the correct position.
            _steps_for_cursor = self._premise_steps(
                state.get("metadata", {}).get("premise", "")
            )
            if _steps_for_cursor and not manual_mode:
                _cursor = self._allowed_premise_step_index_from_state(
                    chapter_num, _steps_for_cursor, state
                )
                self.state_manager.set_premise_step_completed(_cursor)
                self._log(
                    f"Premise cursor advanced to step {_cursor + 1}/{len(_steps_for_cursor)}",
                    level="info",
                    details={"step": _steps_for_cursor[_cursor][:80] if _cursor < len(_steps_for_cursor) else "premise complete"},
                )

            # Add events
            for event in chapter_plan.get("key_events", []):
                self.state_manager.add_event(event, chapter_num)

            # Update character arcs
            for name, arc in chapter_plan.get("character_arcs", {}).items():
                self.state_manager.update_character(name, {
                    "arc_progression": arc,
                })

            # Track threads
            for thread in chapter_plan.get("new_threads_to_introduce", []):
                self.state_manager.add_unresolved_thread(thread)
            # Record planted seeds as foreshadowing (payoff-awareness later)
            try:
                self.state_manager.add_foreshadowing(
                    chapter_plan.get("new_threads_to_introduce", []), chapter_num
                )
            except Exception as exc:
                self._log(f"Foreshadowing recording failed (non-fatal): {exc}", level="warn")
            for thread in chapter_plan.get("unresolved_threads_to_address", []):
                pass  # Will be resolved when actually paid off

            # Embed into vector store
            self._emit("status", "Embedding chapter into vector memory...")
            self._log("Embedding chapter into FAISS vector memory...",
                      details={"model": config.EMBEDDING_MODEL, "chunk_size": config.CHUNK_SIZE})
            total_chunks = 0
            for i, part in enumerate(chapter_text_parts):
                chars = scenes[i].get("characters_present", []) if i < len(scenes) else []
                loc = scenes[i].get("location", "") if i < len(scenes) else ""
                n = self.vector_store.add_text(
                    text=part, chapter=chapter_num,
                    scene=i + 1, characters=chars, location=loc,
                    memory_type="auto",
                )
                total_chunks += n
            self._log(f"Embedded {total_chunks} chunks into vector store", level="success",
                      details={"total_vectors": self.vector_store.get_stats()["total_vectors"]})

            # Save log
            self._save_log(chapter_num, log_entries)
            self._save_trace(chapter_num, trace_entries)
            self._clear_wip(chapter_num)  # Remove WIP on success

            total_words = sum(len(p.split()) for p in chapter_text_parts)
            chapter_elapsed = time.time() - chapter_start_time
            result = {
                "chapter_number": chapter_num,
                "chapter_title": chapter_title,
                "total_words": total_words,
                "scenes_count": completed_scene_count,
                "file": chapter_path,
                "status": "complete",
                "steps_used": step_counter["steps"],
                "needs_review": any(entry.get("needs_review") for entry in log_entries),
                "estimated_tokens_used": estimated_tokens_used,
            }

            self._emit("chapter_complete", result)
            self._log(f"═══ Chapter {chapter_num} complete: \"{chapter_title}\" ═══",
                      level="success",
                      details={
                          "total_words": total_words,
                          "scenes": completed_scene_count,
                          "time": f"{chapter_elapsed:.1f}s",
                          "file": chapter_path,
                          "steps_used": step_counter["steps"],
                          "estimated_tokens": estimated_tokens_used,
                      })
            logger.info(
                f"Chapter {chapter_num} complete: '{chapter_title}' "
                f"({total_words} words, {completed_scene_count} scenes)"
            )
            return result

        except PipelineCancelledError:
            logger.info(f"Chapter {chapter_num} cancelled by user.")
            if trace_entries:
                self._save_trace(chapter_num, trace_entries)
            return self._cancel_result(chapter_num)
        except Exception as e:
            logger.error(f"Pipeline failed at chapter {chapter_num}: {e}", exc_info=True)
            if trace_entries:
                self._save_trace(chapter_num, trace_entries)
            self._emit("error", {"chapter": chapter_num, "error": str(e)})
            raise

    def cancel(self):
        """Request pipeline cancellation."""
        self._cancelled = True

    def cancel_scene(self):
        """Request cancellation of only the current scene."""
        self._scene_cancelled = True

    def _cancel_result(self, chapter_num):
        return {"chapter_number": chapter_num, "status": "cancelled"}

    # ─── Utilities ────────────────────────────────────────────────────

    def read_chapter(self, chapter_num: int) -> Optional[str]:
        # Try reading completed chapter first
        path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        
        # If not completed, try reading WIP
        wip = self._load_wip(chapter_num)
        if wip and wip.get("completed_scenes"):
            title = wip.get("chapter_plan", {}).get("chapter_title", f"Chapter {chapter_num}")
            text_parts = [f"# {title}\n"]
            for s in wip["completed_scenes"]:
                text_parts.append(s.get("text", ""))
            return "\n\n".join(text_parts)
            
        return None

    def update_chapter_content(self, chapter_num: int, content: str) -> dict:
        """Edit a chapter transactionally and rewind invalid later memory."""
        snapshot = self.state_manager.load()
        original_files = {}
        for number in self._list_chapter_numbers_on_disk():
            if number >= int(chapter_num):
                original_path = os.path.join(self.chapters_dir, f"chapter_{number:03d}.md")
                with open(original_path, encoding="utf-8") as handle:
                    original_files[number] = handle.read()
        try:
            return self._update_chapter_content_impl(chapter_num, content)
        except Exception:
            self.state_manager.replace_state(snapshot, action="rollback_failed_chapter_edit")
            for number in self._list_chapter_numbers_on_disk():
                if number >= int(chapter_num):
                    os.remove(os.path.join(self.chapters_dir, f"chapter_{number:03d}.md"))
            for number, original in original_files.items():
                with open(
                    os.path.join(self.chapters_dir, f"chapter_{number:03d}.md"),
                    "w", encoding="utf-8",
                ) as handle:
                    handle.write(original)
            try:
                self.vector_store.prune_chapters(int(chapter_num) - 1)
                for number, original in sorted(original_files.items()):
                    self.vector_store.add_text(
                        original, chapter=number, scene=1, memory_type="plot"
                    )
            except Exception as rollback_error:
                self._log(
                    f"Vector rollback after chapter edit failed: {rollback_error}",
                    level="error",
                )
            raise

    def _update_chapter_content_impl(self, chapter_num: int, content: str) -> dict:
        """
        Overwrite the text of a completed chapter file on disk.
        Returns a summary with word count.
        """
        content = (content or "").strip()
        if not content:
            raise ValueError("Chapter content cannot be empty.")

        path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Chapter {chapter_num} does not exist.")

        state = self.state_manager.load()
        current = int(state.get("metadata", {}).get("current_chapter", 0))
        if chapter_num > current:
            raise ValueError(f"Chapter {chapter_num} is not committed yet.")

        # Editing history invalidates every derived fact after that point.
        # Preserve those files in a recoverable backup, then rebuild the
        # committed boundary around the edited chapter.
        backup_dir = None
        later = [n for n in self._list_chapter_numbers_on_disk() if n > chapter_num]
        if later:
            backup_dir = os.path.join(
                self.project_dir, "edit_backups", datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            os.makedirs(backup_dir, exist_ok=True)
            for number in later:
                shutil.move(
                    os.path.join(self.chapters_dir, f"chapter_{number:03d}.md"),
                    os.path.join(backup_dir, f"chapter_{number:03d}.md"),
                )

        prior_numbers = [n for n in self._list_chapter_numbers_on_disk() if n < chapter_num]
        prior_scenes = self._count_total_scenes_from_files(prior_numbers)
        self.state_manager.prune_after_chapter(chapter_num - 1, prior_scenes)
        self.vector_store.prune_chapters(chapter_num - 1)

        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

        words = len(content.split())
        title_match = re.search(r"^#\s*(?:Chapter\s+\d+\s*:\s*)?(.+)$", content, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else f"Chapter {chapter_num}"
        summary = " ".join(content.split())[:550]
        scene_count = max(1, len(re.findall(r"^\s*\* \* \*\s*$", content, re.MULTILINE)) + 1)
        self.state_manager.add_chapter_summary(chapter_num, summary, title)
        self.state_manager.increment_scene_count(scene_count)
        self.vector_store.add_text(content, chapter=chapter_num, scene=1, memory_type="plot")
        self._log(
            f"Chapter {chapter_num} updated via editor ({words} words).",
            level="info",
        )
        return {
            "chapter": chapter_num,
            "words": words,
            "rewound_from": current if current > chapter_num else None,
            "backup_dir": backup_dir,
        }

    def delete_chapters_from(self, from_chapter: int) -> dict:
        """
        Delete chapter files from `from_chapter` onward and synchronize state, WIP, logs, and vectors.
        Returns a summary payload.
        """
        from_chapter = int(from_chapter)
        if from_chapter < 1:
            raise ValueError("from_chapter must be >= 1")

        existing_numbers = self._list_chapter_numbers_on_disk()
        to_delete = [n for n in existing_numbers if n >= from_chapter]
        state_current_chapter = int(
            self.state_manager.state.get("metadata", {}).get("current_chapter", 0)
        )
        if not to_delete:
            # Files may already be gone while state still points past the requested
            # chapter. Still prune state/memory so deleted chapters do not linger in
            # characters, summaries, events, or vectors.
            if state_current_chapter >= from_chapter:
                remaining_numbers = [n for n in existing_numbers if n < from_chapter]
                current_chapter = max(remaining_numbers) if remaining_numbers else from_chapter - 1
                total_scenes = self._count_total_scenes_from_files(remaining_numbers)
                prune_summary = self.state_manager.prune_after_chapter(
                    max_chapter=current_chapter,
                    total_scenes_written=total_scenes,
                )
                deleted_vector_chunks = self.vector_store.prune_chapters(current_chapter)
                self._log(
                    "Synchronized stale state after chapter deletion",
                    level="warn",
                    details={
                        "from_chapter": from_chapter,
                        "current_chapter": current_chapter,
                        **prune_summary,
                    },
                )
                return {
                    "status": "ok",
                    "deleted_chapters": [],
                    "remaining_chapter_count": len(remaining_numbers),
                    "current_chapter": current_chapter,
                    "total_scenes_written": total_scenes,
                    "deleted_wip": 0,
                    "deleted_logs": 0,
                    "deleted_vector_chunks": deleted_vector_chunks,
                    **prune_summary,
                }
            return {
                "status": "ok",
                "deleted_chapters": [],
                "remaining_chapter_count": len(existing_numbers),
                "current_chapter": self.state_manager.get_current_chapter(),
                "total_scenes_written": self.state_manager.state.get("metadata", {}).get("total_scenes_written", 0),
                "deleted_wip": 0,
                "deleted_logs": 0,
                "deleted_vector_chunks": 0,
            }

        deleted_logs = 0
        deleted_wip = 0

        for chapter_num in to_delete:
            chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
            if os.path.exists(chapter_path):
                os.remove(chapter_path)

            for log_name in (
                f"chapter_{chapter_num:03d}.json",
                f"chapter_{chapter_num:03d}_trace.jsonl",
                f"chapter_{chapter_num:03d}_scenes.json",
            ):
                log_path = os.path.join(self.logs_dir, log_name)
                if os.path.exists(log_path):
                    os.remove(log_path)
                    deleted_logs += 1

            wip_path = self._wip_path(chapter_num)
            if os.path.exists(wip_path):
                os.remove(wip_path)
                deleted_wip += 1

        # Extra safety: remove any stale WIP file >= from_chapter, even if chapter file was missing.
        if os.path.exists(self.chapters_dir):
            wip_re = re.compile(r"^\.wip_chapter_(\d{3,})\.json$")
            for fname in os.listdir(self.chapters_dir):
                match = wip_re.match(fname)
                if not match:
                    continue
                num = int(match.group(1))
                if num >= from_chapter:
                    os.remove(os.path.join(self.chapters_dir, fname))
                    deleted_wip += 1

        remaining_numbers = self._list_chapter_numbers_on_disk()
        current_chapter = max(remaining_numbers) if remaining_numbers else 0
        total_scenes = self._count_total_scenes_from_files(remaining_numbers)

        prune_summary = self.state_manager.prune_after_chapter(
            max_chapter=current_chapter,
            total_scenes_written=total_scenes,
        )

        deleted_vector_chunks = self.vector_store.prune_chapters(current_chapter)
        self._emit(
            "status",
            f"Deleted chapters {from_chapter}+ and synced state/memory.",
        )
        self._log(
            "Deleted chapters and synchronized state",
            level="warn",
            details={
                "from_chapter": from_chapter,
                "deleted_chapters": to_delete,
                "current_chapter": current_chapter,
                "total_scenes_written": total_scenes,
                "deleted_logs": deleted_logs,
                "deleted_wip": deleted_wip,
                "deleted_vector_chunks": deleted_vector_chunks,
                **prune_summary,
            },
        )

        return {
            "status": "ok",
            "deleted_chapters": to_delete,
            "remaining_chapter_count": len(remaining_numbers),
            "current_chapter": current_chapter,
            "total_scenes_written": total_scenes,
            "deleted_wip": deleted_wip,
            "deleted_logs": deleted_logs,
            "deleted_vector_chunks": deleted_vector_chunks,
            **prune_summary,
        }

    def get_state(self) -> dict:
        return self.state_manager.state

    def get_state_json(self) -> str:
        return self.state_manager.to_json()

    # ─── Scene Checkpointing (WIP) ────────────────────────────────────

    # ─── Sentence-Boundary Ending ─────────────────────────────────────


    # ─── Multi-Chapter Batch Generation ───────────────────────────────

    def generate_chapters(self, count: int = 1, pacing: str = "moderate") -> list:
        """Generate multiple chapters in sequence."""
        results = []
        state = self.state_manager.load()
        steps = self._premise_steps(state.get("metadata", {}).get("premise", ""))
        
        is_entire = (count in (-1, -2))
        limit = 50 if is_entire else count
        
        for i in range(limit):
            if self._cancelled:
                break
                
            # Reload state to get latest cursors and current chapter count
            state = self.state_manager.load()
            current_ch = self.state_manager.get_current_chapter()
            
            if is_entire:
                # 1. State-based completed cursor check
                if self._premise_exhausted_from_state(steps, state):
                    self._log("Entire story premise has been successfully covered (state check). Stopping batch generation.", level="success")
                    break
                # 2. Arithmetic fallback estimate check
                if self._premise_exhausted(current_ch + 1, steps):
                    self._log("Entire story premise has been successfully covered (arithmetic estimate). Stopping batch generation.", level="success")
                    break
                
            display_count = " (Entire Story)" if is_entire else f" {i + 1}/{count}"
            self._log(f"═══ Batch: chapter{display_count} ═══", level="header")
            try:
                result = self.generate_chapter(pacing=pacing)
            except Exception as e:
                self._log(
                    "Chapter generation failed; skipping to next chapter",
                    level="error",
                    details={"error": str(e)},
                )
                results.append({"status": "failed", "error": str(e)})
                continue
            results.append(result)
            if result.get("status") not in ("complete", "failed"):
                break
        return results

    # ─── Full Story Export ────────────────────────────────────────────

    def export_full_story(self) -> str:
        """Concatenate all chapters into a single story document."""
        chapters = self._list_chapters()
        parts = []
        meta = self.state_manager.get_metadata()
        parts.append(f"# {meta.get('title', 'Untitled')}\n")
        parts.append(f"*{meta.get('genre', '')}*\n")
        if meta.get("premise"):
            parts.append(f"> {meta['premise']}\n")
        parts.append("---\n")

        for ch_file in chapters:
            path = os.path.join(self.chapters_dir, ch_file)
            with open(path, "r", encoding="utf-8") as f:
                parts.append(f.read())
            parts.append("\n---\n")

        return "\n".join(parts)

    # ─── Delete Project ───────────────────────────────────────────────

    @staticmethod
    def delete_project(project_name: str):
        """Delete a project and all its data."""
        import shutil
        _, project_dir = _safe_project_dir(project_name)
        base = os.path.abspath(config.PROJECTS_DIR)
        if project_dir == base:
            raise ValueError("Refusing to delete the projects root")
        if os.path.exists(project_dir):
            shutil.rmtree(project_dir)
            return True
        return False

    # ─── Phase 3: Scene Quality Scoring ──────────────────────────────

    def score_scene(
        self,
        scene_text: str,
        scene: dict,
        previous_ending: str = "",
        context: str = "",
    ) -> dict:
        """
        Run multi-dimensional quality scoring on a generated scene.

        Returns a dict with keys: coherence, pacing, voice, temporal,
        overall, passes, word_count, issues.
        """
        if not hasattr(self, "quality_ctrl"):
            self.quality_ctrl = QualityController()
        result = self.quality_ctrl.score(
            scene_text=scene_text,
            scene=scene,
            previous_ending=previous_ending,
            context=context,
        )
        summary = self.quality_ctrl.summarise(result)
        self._log(f"Scene quality: {summary}", level="info" if result.passes else "warn")
        return result.as_dict()

    # ─── Phase C: Branch options ───────────────────────────────────────

    def generate_branch_options(
        self,
        count: int = 3,
        direction_hint: str = "",
    ) -> dict:
        """Propose N distinct directions the NEXT chapter could take.

        Uses the planning model once with a compact story-state prompt.
        Returns {"status": "ok", "options": [{title, premise, new_threads, risk}]}.
        """
        count = max(2, min(int(count or 3), 5))
        state = self.state_manager.load()
        meta = state.get("metadata", {})
        plot = state.get("plot", {})

        summaries = plot.get("chapter_summaries", [])[-4:]
        summary_text = "\n".join(
            f"- Ch{s.get('chapter', '?')}: {str(s.get('summary', ''))[:200]}"
            for s in summaries
        ) or "- (No chapters written yet.)"

        threads = plot.get("unresolved_threads", [])[:6]
        threads_text = "\n".join(f"- {t}" for t in threads) or "- None."

        seeds = [s for s in plot.get("foreshadowing", [])
                 if isinstance(s, dict) and s.get("status") == "planted"][:5]
        seeds_text = "\n".join(
            f"- (Ch{s.get('chapter', '?')}) {str(s.get('text', ''))[:140]}"
            for s in seeds
        ) or "- None."

        # Latest written ending for continuity grounding
        latest_ending = ""
        try:
            chapter_files = sorted(
                f for f in os.listdir(self.chapters_dir)
                if re.match(r"^chapter_\d+\.md$", f)
            )
            if chapter_files:
                with open(os.path.join(self.chapters_dir, chapter_files[-1]),
                          encoding="utf-8") as f:
                    tail = f.read()[-800:]
                latest_ending = " ".join(tail.split())[-500:]
        except OSError:
            latest_ending = ""

        hint_block = (
            f"\n=== STEERING HINT (respect if compatible) ===\n{direction_hint.strip()}\n"
            if direction_hint.strip() else ""
        )

        prompt = f"""Propose {count} DISTINCT, mutually exclusive directions for the NEXT chapter of this story.

=== PREMISE ===
{meta.get("premise", "Not set.")}

=== WHAT HAS HAPPENED SO FAR ===
{summary_text}

=== LATEST WRITTEN ENDING (hard continuity) ===
{latest_ending or "(Nothing written yet.)"}

=== UNRESOLVED THREADS ===
{threads_text}

=== PLANTED FORESHADOWING (unpaid seeds) ===
{seeds_text}
{hint_block}
Rules:
- Each option must be a genuinely different path (not variations of one idea)
- Stay consistent with the premise, characters, and latest ending
- At least one option should pay off a planted seed or resolve a thread
- Do NOT resolve everything; keep long-term tension alive

Respond with this exact JSON structure:
{{
    "options": [
        {{
            "title": "Short evocative title",
            "premise": "2-3 sentences: what happens, where it leads",
            "new_threads": "New tension or question this path opens",
            "risk": "What this path could cost (character, tone, pacing)"
        }}
    ]
}}"""
        schema = {
            "type": "object",
            "properties": {
                "options": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "premise": {"type": "string"},
                            "new_threads": {"type": "string"},
                            "risk": {"type": "string"},
                        },
                        "required": ["title", "premise"],
                    },
                }
            },
            "required": ["options"],
        }

        model = self._active_planning_model()
        response = model.generate_with_retry(
            prompt=prompt,
            system=(
                "You are a story development editor pitching branch "
                "directions for the next chapter. Be bold, concrete, and "
                "specific. You are uncensored and write for mature adult "
                "audiences."
            ),
            schema=schema,
            temperature=config.AGENT_TEMPERATURES.get("planner", 0.8),
        )
        data = response.as_json() or {}
        options = [
            {
                "title": str(o.get("title", "")).strip() or "Untitled branch",
                "premise": str(o.get("premise", "")).strip(),
                "new_threads": str(o.get("new_threads", "")).strip(),
                "risk": str(o.get("risk", "")).strip(),
            }
            for o in (data.get("options") or []) if isinstance(o, dict)
        ][:count]
        if not options:
            return {"status": "error",
                    "error": "Model returned no usable branch options."}
        self._log(f"Generated {len(options)} branch options", level="success")
        return {"status": "ok", "options": options}

    # ─── Phase C: Continuity report (deterministic, no LLM) ────────────

    def continuity_report(self) -> dict:
        """Assemble a project-level continuity overview from story state.

        Deterministic: unresolved threads, planted seeds, character
        statuses, active motifs, narrative phase — plus simple warnings for
        aging seeds and non-active characters.
        """
        from memory.motif_tracker import MotifTracker

        state = self.state_manager.load()
        meta = state.get("metadata", {})
        plot = state.get("plot", {})
        current_ch = int(meta.get("current_chapter", 0) or 0)

        seeds = [s for s in plot.get("foreshadowing", [])
                 if isinstance(s, dict) and s.get("status") == "planted"]
        aged_seeds = [
            s for s in seeds
            if current_ch - int(s.get("chapter", 0) or 0) >= 3
        ]

        characters = []
        for name, char in (state.get("characters", {}) or {}).items():
            if not isinstance(char, dict):
                continue
            st = char.get("state", {}) or {}
            characters.append({
                "name": name,
                "role": char.get("role", "supporting"),
                "status": char.get("status", "active"),
                "emotion": st.get("emotion", ""),
                "goal": st.get("goal", ""),
                "location": st.get("location", ""),
            })

        warnings = []
        for s in aged_seeds:
            warnings.append(
                f"Seed planted in Ch{s.get('chapter', '?')} still unpaid after "
                f"{current_ch - int(s.get('chapter', 0) or 0)} chapters: "
                f"{str(s.get('text', ''))[:100]}"
            )
        for c in characters:
            if c["status"] != "active":
                warnings.append(f"{c['name']} status is '{c['status']}'.")

        motifs = MotifTracker.get_active_motifs(state, min_mentions=2)
        motif_list = [
            {"name": k.replace("_", " ").title(), "mentions": v.get("mentions", 0)}
            for k, v in motifs.items()
        ]

        report = {
            "status": "ok",
            "current_chapter": current_ch,
            "narrative_phase": meta.get("narrative_phase", "introduction"),
            "chapters_written": len(plot.get("chapter_summaries", [])),
            "unresolved_threads": list(plot.get("unresolved_threads", [])),
            "planted_seeds": [
                {"chapter": s.get("chapter", "?"), "text": s.get("text", "")}
                for s in seeds
            ],
            "characters": characters,
            "active_motifs": motif_list,
            "warnings": warnings,
        }
        self._log(
            f"Continuity report: {len(report['unresolved_threads'])} threads, "
            f"{len(report['planted_seeds'])} seeds, {len(warnings)} warning(s)",
            level="info",
        )
        return report

    # ─── Phase 5: World Bible ─────────────────────────────────────────

    def generate_world_bible(
        self,
        use_llm: bool = False,
        max_chapters: int = 999,
        progress_callback=None,
    ) -> dict:
        """
        Extract world-building facts from all completed chapters.

        Parameters
        ----------
        use_llm : bool
            If True and a model is available, use LLM-assisted extraction.
            If False (default), uses fast regex-only extraction.
        max_chapters : int
            Only scan chapters up to this number.
        progress_callback : callable | None
            Called with status strings during extraction.

        Returns a summary dict with entry counts and output paths.
        """
        from pipeline.world_bible import WorldBibleGenerator

        def _cb(msg: str) -> None:
            self._log(msg, level="info")
            if progress_callback:
                progress_callback(msg)
            self._emit("status", msg)

        llm = None
        if use_llm:
            llm = self._active_planning_model()

        gen = WorldBibleGenerator(
            project_dir=self.project_dir,
            llm=llm,
            progress_callback=_cb,
        )
        bible = gen.generate(max_chapters=max_chapters)

        out_md = os.path.join(self.project_dir, "world_bible.md")
        out_json = os.path.join(self.project_dir, "world_bible.json")

        return {
            "status": "ok",
            "locations": len(bible.locations),
            "factions": len(bible.factions),
            "objects": len(bible.objects),
            "rules": len(bible.rules),
            "events": len(bible.events),
            "relationships": len(bible.relationships),
            "markdown_path": out_md,
            "json_path": out_json,
        }

    # ─── Phase 5: Story Export ────────────────────────────────────────

    def export_story(
        self,
        fmt: str = "md",
        output_dir: Optional[str] = None,
    ) -> dict:
        """
        Export the story to a distributable file format.

        Parameters
        ----------
        fmt : str
            "md" | "txt" | "epub" | "all"
        output_dir : str | None
            Output directory. Defaults to the project directory.

        Returns a dict with status and output file path(s).
        """
        from pipeline.exporter import StoryExporter, epub_available

        exporter = StoryExporter(
            project_dir=self.project_dir,
            output_dir=output_dir or self.project_dir,
        )
        fmt = (fmt or "md").lower()
        results: dict[str, str] = {}

        if fmt in ("md", "markdown"):
            results["markdown"] = exporter.export_markdown()
        elif fmt == "txt":
            results["txt"] = exporter.export_txt()
        elif fmt == "epub":
            if not epub_available():
                return {
                    "status": "error",
                    "error": "ebooklib not installed. Run: pip install ebooklib",
                }
            results["epub"] = exporter.export_epub()
        elif fmt == "all":
            results = exporter.export_all(include_epub=epub_available())
        else:
            return {"status": "error", "error": f"Unknown format: {fmt!r}"}

        self._log(
            f"Story exported ({fmt}): {list(results.values())}",
            level="success",
        )
        return {"status": "ok", "format": fmt, "files": results}
