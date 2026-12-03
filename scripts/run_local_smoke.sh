#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/local_env.sh"
cd "$RTR_REPO_DIR"
exec "$RTR_GYM_PYTHON" scripts/run_local_smoke.py "$@"
