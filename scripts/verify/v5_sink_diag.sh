#!/usr/bin/env bash
# V5 diagnostic: drone sinking under random commands (one command component randomised per group).
# Done = exit code 0 and "[V5S] RESULT=DONE". Extra args are passed to v5_sink_diag.py
# (e.g. --envs_per_group 32 --duration 10).
# Usage (from repo root):  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v5_sink_diag.sh
set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TIMEOUT_S="${TIMEOUT_S:-1200}"
OUT_DIR="$REPO_DIR/outputs/verify/v5_sink/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/v5_sink.log"
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
echo "V5 sink diag: out=$OUT_DIR args=$*"
( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v5_sink_diag.py" --viz none --out_dir "$OUT_DIR" "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
echo
if [ "$RC" -eq 0 ] && grep -q "RESULT=DONE" "$LOG"; then
  echo "V5 sink diag: DONE  ($OUT_DIR/summary.json)"; exit 0
else
  echo "V5 sink diag: FAILED (exit $RC)  log=$LOG"; exit 1
fi
