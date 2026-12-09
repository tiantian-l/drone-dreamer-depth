#!/usr/bin/env bash
# V1 (part 3): start Isaac Sim headless through Isaac Lab, step an empty stage a fixed number of
# times and exit (scripts/verify/v1_smoke_sim.py).
# PASS = exit code 0 and "[V1-SMOKE] RESULT=PASS" in the log.
# Usage (from repo root):  bash scripts/verify/v1_smoke_test.sh [--viz kit] [--steps N]
#   defaults: --viz none (headless), --steps 500; TIMEOUT_S (default 1200) caps the whole run.
# First launch can take several minutes (extension/shader cache). You must accept the NVIDIA
# Omniverse EULA once: export OMNI_KIT_ACCEPT_EULA=yes after reading it.
#
# History: the earlier version ran the official tutorial create_empty.py, which loops forever
# (while sim.is_running()) and waited for "Setup complete" in the log. Through a pipe Python
# block-buffers stdout, so that line never reached the log and the test looked hung until timeout.

set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VIZ="none"; STEPS=500
while [ $# -gt 0 ]; do
  case "$1" in
    --viz) VIZ="${2:-none}"; shift 2 ;;
    --steps) STEPS="${2:-500}"; shift 2 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
TIMEOUT_S="${TIMEOUT_S:-1200}"
TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="$REPO_DIR/outputs/verify/v1/smoke_$TS"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/smoke.log"

if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first (after reading and accepting the NVIDIA Omniverse EULA):"
  echo "  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v1_smoke_test.sh"
  exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
echo "Smoke test: viz=$VIZ steps=$STEPS timeout=${TIMEOUT_S}s log=$LOG"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv > "$OUT_DIR/gpu_before.txt" 2>&1

START=$(date +%s)
( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v1_smoke_sim.py" --viz "$VIZ" --steps "$STEPS" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
ELAPSED=$(( $(date +%s) - START ))
nvidia-smi --query-gpu=memory.used,memory.total --format=csv > "$OUT_DIR/gpu_after.txt" 2>&1
{ echo "exit_code=$RC"; echo "wall_s=$ELAPSED"; grep '^\[V1-SMOKE\]' "$LOG"; } > "$OUT_DIR/summary.txt"

echo
cat "$OUT_DIR/summary.txt"
if [ "$RC" -eq 0 ] && grep -q "RESULT=PASS" "$LOG"; then
  echo "V1 smoke test: PASS (wall ${ELAPSED}s)"; exit 0
elif [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then
  echo "V1 smoke test: FAIL (timeout after ${TIMEOUT_S}s). Check $LOG"; exit 1
else
  echo "V1 smoke test: FAIL (exit $RC). Check $LOG (search for 'Error', 'Traceback', 'Vulkan', 'driver')"; exit 1
fi
