#!/usr/bin/env bash
# V1 (part 3): start Isaac Sim headless through Isaac Lab and step an empty stage.
# Uses the official tutorial scripts/tutorials/00_sim/create_empty.py (it loops forever, so we stop it after a timeout).
# PASS = the setup-complete message appears and no Python traceback.
# Usage (from repo root):  bash scripts/verify/v1_smoke_test.sh [--viz kit]   (default --viz none = headless)
# First launch can take more than 10 minutes (shader/extension cache). You must accept the
# NVIDIA Omniverse EULA once: run interactively and answer the prompt, or export OMNI_KIT_ACCEPT_EULA=yes yourself.

set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
VIZ="none"; [ "${1:-}" = "--viz" ] && VIZ="${2:-none}"
TIMEOUT_S="${TIMEOUT_S:-1200}"
TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="$(pwd)/outputs/verify/v1/smoke_$TS"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/smoke.log"

# The test runs in the background and cannot answer the interactive EULA prompt.
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first (after reading and accepting the NVIDIA Omniverse EULA):"
  echo "  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v1_smoke_test.sh"
  exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
echo "Smoke test: viz=$VIZ timeout=${TIMEOUT_S}s log=$LOG"
START=$(date +%s)
( cd "$LAB_DIR" && timeout --signal=INT "$TIMEOUT_S" \
    ./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --viz "$VIZ" ) 2>&1 | tee "$LOG" &
PID=$!
# stop ~60 s after setup completes (enough physics steps); otherwise wait for the timeout
while kill -0 $PID 2>/dev/null; do
  if grep -qi "setup complete" "$LOG"; then
    T_READY=$(( $(date +%s) - START )); echo "== ready after ${T_READY}s, stepping 60 s =="
    sleep 60; pkill -INT -f "tutorials/00_sim/create_empty.py"; break
  fi
  sleep 5
  EL=$(( $(date +%s) - START ))
  if [ $((EL % 30)) -lt 5 ]; then   # heartbeat about every 30 s
    GPU=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)
    CACHE=$(du -sh "$HOME/.cache/ov" 2>/dev/null | cut -f1)
    echo "[heartbeat ${EL}s] log lines=$(wc -l < "$LOG")  gpu(mem,util)=${GPU}  ~/.cache/ov=${CACHE:-n/a}"
  fi
done
wait $PID 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total --format=csv >> "$OUT_DIR/gpu_after.txt" 2>&1

echo
if grep -qi "setup complete" "$LOG" && ! grep -q "Traceback" "$LOG"; then
  echo "V1 smoke test: PASS (startup ${T_READY:-?}s)"; exit 0
else
  echo "V1 smoke test: FAIL. Check $LOG (search for 'Error', 'Traceback', 'Vulkan', 'driver')"; exit 1
fi
