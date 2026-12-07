"""System-wide activity history, running operations and diagnostic log output."""
from collections import deque
import json
from pathlib import Path

from flask import jsonify, request, Response

import activity
from web import render_monitor


def register(app, server):
    def filters(export=False):
        try:
            limit = int(request.args.get("limit", 100))
            before = int(request.args.get("before", 0))
        except ValueError:
            raise ValueError("limit and before must be integers") from None
        if not 1 <= limit <= (5000 if export else 300) or before < 0:
            raise ValueError("Invalid history limit or cursor")
        source, level = request.args.get("source", ""), request.args.get("level", "")
        if source and source not in activity.SOURCES:
            raise ValueError("Unknown activity source")
        if level and level not in ("debug", "info", "warning", "error", "critical"):
            raise ValueError("Unknown log level")
        return {"limit": limit, "before": before, "source": source, "level": level,
                "project": request.args.get("project", "")[:120], "search": request.args.get("q", "")[:240]}

    @app.get("/api/activity")
    def system_activity():
        try:
            options = filters()
            activity.ingest_process_logs(server.sys_logger.LOGS_DIR)
            render_monitor.start()
            return jsonify(activity.query(**options))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/activity/export")
    def activity_export():
        try:
            options = filters(export=True)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        activity.ingest_process_logs(server.sys_logger.LOGS_DIR)
        data = activity.query(**options)
        return Response(json.dumps(data, ensure_ascii=False, indent=2), content_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="system-activity.json"'})

    @app.get("/api/activity/raw")
    def activity_raw():
        names = {"app": "app.log", "llm": "llm.log", "error": "error.log",
                 "comfyui": "comfyui.log", "llama": "llama_server.log"}
        source = request.args.get("source", "app")
        if source not in names:
            return jsonify({"error": "Unknown diagnostic log"}), 400
        path = Path(server.sys_logger.LOGS_DIR) / names[source]
        lines = []
        if path.is_file():
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 262144))
                data = handle.read().decode("utf-8", errors="replace")
            lines = [activity.redact(line) for line in deque(data.splitlines(), maxlen=400)]
        return jsonify({"source": source, "file": names[source], "lines": lines,
                        "available": path.is_file(), "notice": "Showing the latest 400 lines."})
