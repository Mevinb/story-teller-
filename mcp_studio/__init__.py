"""Studio features for the Story Teller MCP server.

``local`` works directly on project storage without a model, ``studio`` talks to a
running Story Teller web app for model-backed and background work, ``host``
adapts storyboard/prompt steps to the connected agent's own model, and ``tools``
registers everything on an MCP server. Heavy app modules are imported lazily.
"""
from mcp.server.mcpserver.exceptions import ResourceError, ToolError


class ActionError(ToolError, ResourceError):
    """An actionable failure, safe to return to the MCP client."""
