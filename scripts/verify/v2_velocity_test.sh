#!/usr/bin/env bash
# V2: hover + velocity step test (ARL Robot 1, isaaclab_contrib Lee velocity controller).
# PASS = exit code 0 and "[V2] RESULT=PASS". Extra args are passed to v2_velocity_ctrl.py
# (e.g. --num_envs 64, --randomize, --v_fwd 2.0).
# Usage (from repo root):  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v2_velocity_test.sh
set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TIMEOUT_S="${TIMEOUT_S:-1200}"
OUT_DIR="$REPO_DIR/outputs/verify/v2/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/v2.log"
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
echo "V2 test: out=$OUT_DIR args=$*"
( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v2_velocity_ctrl.py" --viz none --out_dir "$OUT_DIR" "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
echo
if [ "$RC" -eq 0 ] && grep -q "RESULT=PASS" "$LOG"; then
  echo "V2 velocity test: PASS  ($OUT_DIR/summary.json)"; exit 0
else
  echo "V2 velocity test: FAIL (exit $RC)  log=$LOG"; exit 1
fi
