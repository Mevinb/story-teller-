#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../frontend"
if ! command -v pnpm >/dev/null 2>&1; then
    echo "Node.js 22.12+ and pnpm are required to build the React studio." >&2
    exit 1
fi
if [[ ! -d node_modules || pnpm-lock.yaml -nt node_modules/.modules.yaml ]]; then
    pnpm install --frozen-lockfile --prod=false
fi
pnpm run build
