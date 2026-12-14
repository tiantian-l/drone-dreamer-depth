#!/usr/bin/env bash
# V5: minimal closed loop + throughput, one process per env count.
# PASS = every run exits 0 with "[V5] RESULT=PASS". Prints a throughput table at the end.
# Usage (from repo root):  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v5_closed_loop_test.sh [N ...]
#   default env counts: 64 256 1024. Extra options via V5_ARGS, e.g. V5_ARGS="--num_obstacles 20".
set -uo pipefail
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TIMEOUT_S="${TIMEOUT_S:-1800}"
OUT_DIR="$REPO_DIR/outputs/verify/v5/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_DIR"
NS=("$@"); [ ${#NS[@]} -eq 0 ] && NS=(64 256 1024)
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then
  echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
ALL_OK=1
for N in "${NS[@]}"; do
  LOG="$OUT_DIR/v5_n$N.log"
  echo "== V5 num_envs=$N  log=$LOG"
  ( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
      ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v5_closed_loop.py" --viz none --num_envs "$N" \
      --out_dir "$OUT_DIR" ${V5_ARGS:-} ) 2>&1 | tee "$LOG" | grep '^\[V5\]'
  RC=${PIPESTATUS[0]}
  if [ "$RC" -ne 0 ] || ! grep -q "RESULT=PASS" "$LOG"; then ALL_OK=0; echo "   -> FAIL (exit $RC), see $LOG"; fi
done
echo
echo "num_envs  env_steps/s  physics_steps/s  policy_step_ms  gpu_mem_end_MiB  result"
for N in "${NS[@]}"; do
  F="$OUT_DIR/summary_n$N.json"
  [ -f "$F" ] && python3 -c "import json;d=json.load(open('$F'));m=d['metrics'];print(f\"{m['num_envs']:>8}  {m['env_steps_per_s']:>11}  {m['physics_steps_per_s']:>15}  {m['policy_step_ms']:>14}  {m['gpu_mem_MiB']['end']:>15}  {d['result']}\")"
done
[ "$ALL_OK" -eq 1 ] && { echo "V5 closed-loop test: PASS"; exit 0; } || { echo "V5 closed-loop test: FAIL"; exit 1; }
