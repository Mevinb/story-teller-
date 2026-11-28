"""On-disk artifacts: traces, chapter logs, chapter listings and WIP checkpoints.

Mixin for :class:`pipeline.orchestrator.PipelineOrchestrator`; relies on its
attributes (state_manager, project_dir, models, agents, _emit/_log).
"""
import os
import json
import logging
import shutil
from datetime import datetime
from typing import Optional
from pipeline.orchestrator_shared import _CHAPTER_FILE_RE

# Same logger name as before the split so log filtering is unchanged.
logger = logging.getLogger("pipeline.orchestrator")


class PersistenceMixin:
    def _record_trace(
        self,
        trace_entries: list,
        chapter_num: int,
        scene_num: int,
        step_idx: int,
        agent: str,
        agent_input: dict,
        agent_output: dict,
        latency_ms: float,
        next_action: str,
    ) -> None:
        entry = {
            "timestamp": datetime.now().isoformat(),
            "chapter": chapter_num,
            "scene": scene_num,
            "step": step_idx,
            "agent": agent,
            "input": agent_input,
            "output": agent_output,
            "latency_ms": round(latency_ms, 2),
            "next_action": next_action,
        }
        trace_entries.append(entry)
        self._emit("trace", entry)

    def _save_trace(self, chapter_num: int, trace_entries: list) -> None:
        trace_path = os.path.join(
            self.logs_dir, f"chapter_{chapter_num:03d}_trace.jsonl"
        )
        with open(trace_path, "w", encoding="utf-8") as f:
            for entry in trace_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _clear_pending_chapter_artifacts(self, chapter_num: int) -> None:
        chapter_path = os.path.join(self.chapters_dir, f"chapter_{chapter_num:03d}.md")
        wip_path = self._wip_path(chapter_num)
        log_paths = [
            os.path.join(self.logs_dir, f"chapter_{chapter_num:03d}.json"),
            os.path.join(self.logs_dir, f"chapter_{chapter_num:03d}_trace.jsonl"),
            os.path.join(self.logs_dir, f"chapter_{chapter_num:03d}_scenes.json"),
        ]

        removed = []
        for path in [chapter_path, wip_path, *log_paths]:
            if os.path.exists(path):
                os.remove(path)
                removed.append(os.path.basename(path))

        if removed:
            self._log(
                "Cleared stale files before chapter auto-retry",
                level="warn",
                details={"chapter": chapter_num, "files": removed},
            )

    @classmethod
    def _wip_has_corrupt_scenes(cls, wip: dict) -> bool:
        if not isinstance(wip, dict):
            return False
        completed = wip.get("completed_scenes", [])
        if not completed:
            return False
        for scene in completed:
            text = (scene.get("text") or "").strip()
            if len(text.split()) < 100 or cls._looks_like_meta_output(text):
                return True
        return False

    def _list_chapters(self) -> list:
        if not os.path.exists(self.chapters_dir):
            return []
        completed_chapter = int(
            self.state_manager.state.get("metadata", {}).get("current_chapter", 0)
        )
        files = sorted(
            f for f in os.listdir(self.chapters_dir)
            if _CHAPTER_FILE_RE.match(f)
            and int(_CHAPTER_FILE_RE.match(f).group(1)) <= completed_chapter
        )
        return files

    def _save_log(self, chapter_num: int, entries: list):
        log_path = os.path.join(
            self.logs_dir, f"chapter_{chapter_num:03d}.json"
        )
        log_data = {
            "chapter": chapter_num,
            "timestamp": datetime.now().isoformat(),
            "entries": entries,
        }
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2)

    def _save_scene_outline(self, chapter_num: int, scenes: list, chapter_text: str) -> None:
        """Keep planner scene notes beside the saved chapter (used by manga storyboards)."""
        from pipeline.image_prompts import digest
        try:
            outline = [{
                "summary": str(scene.get("summary", ""))[:600],
                "location": str(scene.get("location", ""))[:200],
                "characters": [str(n) for n in scene.get("characters_present", []) or []][:12],
            } for scene in scenes if isinstance(scene, dict)]
            path = os.path.join(self.logs_dir, f"chapter_{chapter_num:03d}_scenes.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"source_hash": digest(chapter_text), "scenes": outline}, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.warning("Scene outline not saved (chapter retained): %s", exc)

    def _list_chapter_numbers_on_disk(self) -> list[int]:
        if not os.path.exists(self.chapters_dir):
            return []
        nums = []
        for fname in os.listdir(self.chapters_dir):
            match = _CHAPTER_FILE_RE.match(fname)
            if match:
                nums.append(int(match.group(1)))
        return sorted(nums)

    def _count_total_scenes_from_files(self, chapter_numbers: list[int]) -> int:
        total = 0
        for num in chapter_numbers:
            path = os.path.join(self.chapters_dir, f"chapter_{num:03d}.md")
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
            except OSError:
                continue
            if not content:
                continue

            body = content
            first_blank = body.find("\n\n")
            if body.startswith("# Chapter ") and first_blank != -1:
                body = body[first_blank + 2:].strip()
            scenes = [chunk.strip() for chunk in body.split("\n\n* * *\n\n") if chunk.strip()]
            total += len(scenes) if scenes else 1
        return total

    def _wip_path(self, chapter_num: int) -> str:
        return os.path.join(self.chapters_dir, f".wip_chapter_{chapter_num:03d}.json")

    def _save_wip(self, chapter_num: int, completed_scenes: list, chapter_plan: dict, scene_plans: list):
        """Save work-in-progress after each completed scene.

        Uses an atomic write (temp file + rename) identical to
        ``StateManager._save_locked`` so a crash mid-write never leaves a
        corrupt WIP checkpoint on disk.
        """
        wip = {
            "chapter_num": chapter_num,
            "chapter_plan": chapter_plan,
            "scene_plans": scene_plans,
            "completed_scenes": completed_scenes,
            "timestamp": datetime.now().isoformat(),
        }
        if getattr(self, "state_manager", None) is not None:
            wip["source_premise"] = self.state_manager.get_metadata().get("premise", "")
        model = getattr(getattr(self, "writer", None), "primary", None)
        if isinstance(getattr(model, "_cache_scope", None), str):
            wip["cache_scope"] = model._cache_scope
        wip_path = self._wip_path(chapter_num)
        tmp_path = wip_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(wip, f, indent=2, ensure_ascii=False)
            shutil.move(tmp_path, wip_path)
        except Exception:
            # Clean up partial temp file if something went wrong
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def _load_wip(self, chapter_num: int) -> Optional[dict]:
        """Load a WIP checkpoint if it exists.

        Returns ``None`` if the file is missing OR if it is unreadable /
        contains corrupt JSON — so the caller can always start a fresh
        chapter without crashing the pipeline.
        """
        path = self._wip_path(chapter_num)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            self._log(
                f"WIP checkpoint for chapter {chapter_num} is corrupt and will be ignored: {exc}",
                level="warn",
                details={"path": path},
            )
            # Rename rather than delete so the user can inspect the file
            corrupt_path = path + ".corrupt"
            try:
                shutil.move(path, corrupt_path)
            except OSError:
                pass
            return None

    def _clear_wip(self, chapter_num: int):
        """Remove WIP file after successful chapter completion."""
        path = self._wip_path(chapter_num)
        if os.path.exists(path):
            os.remove(path)
