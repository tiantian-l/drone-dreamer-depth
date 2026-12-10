#!/usr/bin/env bash
# V4: collision detection (contact sensor) + consistency with the depth camera.
# PASS = exit code 0 and "[V4] RESULT=PASS". Extra args are passed to v4_collision.py
# (e.g. --num_envs 32).
# Usage (from repo root):  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v4_collision_test.sh
set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TIMEOUT_S="${TIMEOUT_S:-1200}"
OUT_DIR="$REPO_DIR/outputs/verify/v4/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/v4.log"
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
echo "V4 test: out=$OUT_DIR args=$*"
( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v4_collision.py" --viz none --out_dir "$OUT_DIR" "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
echo
if [ "$RC" -eq 0 ] && grep -q "RESULT=PASS" "$LOG"; then
  echo "V4 collision test: PASS  ($OUT_DIR/summary.json)"; exit 0
else
  echo "V4 collision test: FAIL (exit $RC)  log=$LOG"; exit 1
fi
