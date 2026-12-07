"""Model-free authoring endpoints used by the Story Teller MCP server.

The connected agent owns generation. These endpoints only store supplied prose
and facts, using the same project claims as the interactive studio.
"""
from functools import wraps
import re

from flask import jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

import config
from pipeline.agent_authoring import AuthoringConflict, AuthoringService, project_slug
from pipeline.project_lock import ProjectBusy, project_guard


_PROJECT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_MAX_REQUEST_BYTES = 4 * 1024 * 1024


def register(app, server):
    def failure(exc):
        if isinstance(exc, (AuthoringConflict, ProjectBusy, FileExistsError)):
            status, code = 409, "conflict"
        elif isinstance(exc, FileNotFoundError):
            status, code = 404, "not_found"
        elif isinstance(exc, RequestEntityTooLarge):
            status, code = 413, "request_too_large"
        else:
            status, code = 400, "invalid_request"
        return jsonify({"error": str(exc), "code": code}), status

    def endpoint(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            try:
                name = kwargs.get("name")
                if name is not None and not _PROJECT_NAME.fullmatch(name):
                    raise ValueError("Use the project identifier returned by list_projects or create_project.")
                if name is not None and request.method == "GET":
                    # Loading old state can perform a deterministic migration;
                    # these reads must coordinate with direct MCP writes too.
                    with project_guard(config.PROJECTS_DIR, name):
                        return function(*args, **kwargs)
                return function(*args, **kwargs)
            except (ValueError, FileNotFoundError, FileExistsError, RequestEntityTooLarge) as exc:
                return failure(exc)
        return wrapped

    def service():
        # Resolve at request time so tests and a configured storage location
        # cannot accidentally fall back to the user's real projects.
        return AuthoringService(config.PROJECTS_DIR)

    def body(allowed, required=()):
        request.max_content_length = _MAX_REQUEST_BYTES
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("Send a JSON object.")
        unknown = set(data) - set(allowed)
        if unknown:
            raise ValueError("Unsupported fields: " + ", ".join(sorted(unknown)))
        missing = set(required) - set(data)
        if missing:
            raise ValueError("Required fields: " + ", ".join(sorted(missing)))
        return data

    def mutate(name, operation):
        if not server._claim_maintenance(name):
            return jsonify({
                "error": "Another operation is active for this project. Retry after it finishes.",
                "code": "conflict",
            }), 409
        try:
            return jsonify(operation(service()))
        finally:
            server._release_maintenance(name)

    @app.get("/api/authoring")
    def agent_authoring_health():
        return jsonify({
            "service": "story-teller-authoring",
            "api_version": 1,
            "model_mode": "host_agent",
            "capabilities": ["projects", "context", "drafts", "chapters", "memory", "export"],
        })

    @app.get("/api/authoring/projects")
    @endpoint
    def agent_authoring_projects():
        return jsonify(service().list_projects())

    @app.post("/api/authoring/projects")
    @endpoint
    def agent_authoring_create_project():
        data = body({"title", "genre", "premise", "characters", "themes", "setting"},
                    {"title", "genre", "premise"})
        with server._generation_lock, project_guard(config.PROJECTS_DIR, project_slug(data["title"])):
            result = service().create_project(**data)
        return jsonify(result), 201

    @app.get("/api/authoring/projects/<name>")
    @endpoint
    def agent_authoring_project(name):
        return jsonify(service().get_project(name))

    @app.get("/api/authoring/projects/<name>/chapters")
    @endpoint
    def agent_authoring_chapters(name):
        return jsonify(service().list_chapters(name))

    @app.get("/api/authoring/projects/<name>/chapters/<int:chapter>")
    @endpoint
    def agent_authoring_chapter(name, chapter):
        return jsonify(service().read_chapter(name, chapter))

    @app.get("/api/authoring/projects/<name>/context")
    @endpoint
    def agent_authoring_context(name):
        return jsonify(service().get_context(
            name,
            query=request.args.get("query", ""),
            recent_chapters=int(request.args.get("recent_chapters", 2)),
            max_chars=int(request.args.get("max_chars", 24000)),
        ))

    @app.get("/api/authoring/projects/<name>/draft")
    @endpoint
    def agent_authoring_draft(name):
        return jsonify(service().get_draft(name))

    @app.put("/api/authoring/projects/<name>/draft")
    @endpoint
    def agent_authoring_save_draft(name):
        data = body({"title", "scenes", "summary", "expected_version", "draft_revision"},
                    {"title", "scenes", "summary", "expected_version"})
        return mutate(name, lambda authoring: authoring.save_draft(name, **data))

    @app.post("/api/authoring/projects/<name>/commit")
    @endpoint
    def agent_authoring_commit(name):
        data = body({"expected_version", "draft_revision", "request_id"},
                    {"expected_version", "draft_revision", "request_id"})
        return mutate(name, lambda authoring: authoring.commit_draft(name, **data))

    @app.patch("/api/authoring/projects/<name>/memory")
    @endpoint
    def agent_authoring_memory(name):
        data = body({"updates", "expected_version"}, {"updates", "expected_version"})
        return mutate(name, lambda authoring: authoring.update_memory(name, **data))

    @app.get("/api/authoring/projects/<name>/export")
    @endpoint
    def agent_authoring_export(name):
        return jsonify(service().export_story(name))
