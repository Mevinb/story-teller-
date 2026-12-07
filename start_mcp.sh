#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
export STORYTELLER_MCP_LAUNCHER="$PWD/start_mcp.sh"

if [[ -x venv/bin/python ]] && venv/bin/python -c 'from mcp.server import MCPServer; import httpx' >/dev/null 2>&1; then
    exec venv/bin/python -u storyteller_mcp.py "$@"
fi

if command -v uv >/dev/null 2>&1; then
    exec uv run --quiet --script "$PWD/storyteller_mcp.py" "$@"
fi

echo "Install uv, or install requirements-mcp.txt into venv, then start this MCP again." >&2
exit 1
