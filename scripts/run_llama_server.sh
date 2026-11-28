#!/bin/bash
# llama-server runner for Story Teller.
# Usage: run_llama_server.sh [--daemon | --stop | --restart]
# All tuning comes from .env (LLAMA_* / LOCAL_NUM_CTX); see .env.example.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Load .env if present
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env"
    set +a
fi

LOG_FILE="$PROJECT_ROOT/logs/llama_server.log"
PID_FILE="$PROJECT_ROOT/logs/llama_server.pid"

SERVER_URL="${LLAMA_SERVER_URL:-http://127.0.0.1:8080}"
HOST="127.0.0.1"
PORT="${LLAMA_PORT:-}"
if [[ -z "$PORT" ]]; then
    PORT="$(sed -nE 's#^[a-z]+://[^:/]+:([0-9]+).*#\1#p' <<<"$SERVER_URL")"
    PORT="${PORT:-8080}"
fi

is_healthy() { curl -s --max-time 2 "http://$HOST:$PORT/health" | grep -q '"ok"'; }

stop_server() {
    local pid=""
    [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        # Only adopt a port listener that really is llama-server.
        pid="$(lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -n1 || true)"
        if [[ -n "$pid" ]] && ! ps -p "$pid" -o cmd= 2>/dev/null | grep -q "llama-server"; then
            echo "Port $PORT is used by a non-llama-server process ($pid); not stopping it." >&2
            pid=""
        fi
    fi
    if [[ -n "$pid" ]]; then
        echo "Stopping llama-server on port $PORT (PID: $pid)..."
        kill -TERM "$pid" 2>/dev/null || true
        for _ in {1..20}; do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
        kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
}

ACTION="${1:-}"
if [[ "$ACTION" == "--stop" || "$ACTION" == "--restart" ]]; then
    stop_server
    if [[ "$ACTION" == "--stop" ]]; then
        echo "llama-server stopped."
        exit 0
    fi
fi

if lsof -t -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    if is_healthy; then
        echo "✅ llama-server is already running and healthy on http://$HOST:$PORT"
        exit 0
    fi
    echo "⚠️  Port $PORT is occupied but not responding to /health. Pass --restart to replace it." >&2
    exit 1
fi

LLAMA_SERVER="${LLAMA_SERVER_BIN:-llama-server}"
if ! LLAMA_SERVER="$(command -v "$LLAMA_SERVER")"; then
    echo "❌ llama-server binary not found (LLAMA_SERVER_BIN=${LLAMA_SERVER_BIN:-llama-server})." >&2
    exit 1
fi

MODEL_PATH="${LLAMA_MODEL_PATH:-${LLAMA_MODELS_DIR:-models}/dolphin3.0-llama3.1-8b-q4_k_m.gguf}"
[[ "$MODEL_PATH" == /* ]] || MODEL_PATH="$PROJECT_ROOT/$MODEL_PATH"
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "❌ GGUF model file not found at $MODEL_PATH (set LLAMA_MODEL_PATH)." >&2
    exit 1
fi

# llama-server's -fa takes on|off|auto; .env uses true/false like the Python side.
case "${LLAMA_FLASH_ATTN:-on}" in
    1|true|yes|on) FLASH_ATTN=on ;;
    0|false|no|off) FLASH_ATTN=off ;;
    *) FLASH_ATTN="${LLAMA_FLASH_ATTN}" ;;
esac

CMD=(
    "$LLAMA_SERVER"
    -m "$MODEL_PATH"
    -ngl "${LLAMA_N_GPU_LAYERS:-999}"
    -c "${LOCAL_NUM_CTX:-16384}"
    -b "${LLAMA_N_BATCH:-512}"
    -ub "${LLAMA_N_UBATCH:-256}"
    -fa "$FLASH_ATTN"
    -t "${LLAMA_N_THREADS:-$(( $(nproc 2>/dev/null || echo 8) / 2 ))}"
    -ctk "${LLAMA_TYPE_K:-q8_0}"
    -ctv "${LLAMA_TYPE_V:-q8_0}"
    --host "$HOST"
    --port "$PORT"
)

echo "🚀 Starting llama-server"
echo "   Model:    $MODEL_PATH"
echo "   Address:  http://$HOST:$PORT"
echo "   Args:     ${CMD[*]:1}"

if [[ "$ACTION" == "--daemon" || "${DAEMON:-false}" == "true" ]]; then
    mkdir -p "$(dirname "$LOG_FILE")"
    setsid "${CMD[@]}" >"$LOG_FILE" 2>&1 </dev/null &
    echo "$!" >"$PID_FILE"
    echo "Started llama-server in background (PID: $!, log: $LOG_FILE)"
    for _ in {1..60}; do
        if is_healthy; then
            echo "✅ llama-server is healthy and ready!"
            exit 0
        fi
        sleep 0.5
    done
    echo "⚠️  llama-server is still loading; Story Teller will wait for it. Log: $LOG_FILE"
else
    exec "${CMD[@]}"
fi
