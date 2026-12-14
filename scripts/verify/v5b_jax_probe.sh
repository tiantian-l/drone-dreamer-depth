#!/usr/bin/env bash
# V5b-0: JAX + official DreamerV3 next to Isaac Lab in one process (see v5b_jax_probe.py for the checks J1-J5).
# PASS = exit code 0 and "[V5B] RESULT=PASS" -> same process is possible with this JAX version.
# Usage (from repo root):
#   bash scripts/verify/v5b_jax_overlay.sh 0.4.33          # once per JAX version
#   export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/v5b_jax_probe.sh 0.4.33 [extra args, e.g. --num_envs 1024]
set -uo pipefail
JAX_VERSION="${1:-0.4.33}"; shift || true
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OVERLAY="${OVERLAY:-$ISAAC_ROOT/jax_overlay/jax-$JAX_VERSION}"
TIMEOUT_S="${TIMEOUT_S:-1200}"
OUT_DIR="$REPO_DIR/outputs/verify/v5b/$(date +%Y%m%d_%H%M%S)_jax$JAX_VERSION"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/v5b.log"
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2; fi
[ -d "$OVERLAY" ] || { echo "No overlay at $OVERLAY. Run: bash scripts/verify/v5b_jax_overlay.sh $JAX_VERSION"; exit 2; }
[ -f "$REPO_DIR/third_party/dreamerv3/dreamerv3/agent.py" ] || { echo "dreamerv3 submodule missing: git submodule update --init"; exit 2; }
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX would otherwise grab ~75% of the GPU at first use
echo "V5b-0 probe: jax=$JAX_VERSION overlay=$OVERLAY out=$OUT_DIR args=$*"
( cd "$LAB_DIR" && timeout --signal=INT --kill-after=60 "$TIMEOUT_S" \
    ./isaaclab.sh -p "$REPO_DIR/scripts/verify/v5b_jax_probe.py" --viz none --overlay "$OVERLAY" \
    --out_dir "$OUT_DIR" "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
cp "$OVERLAY/OVERLAY_VERSIONS.txt" "$OUT_DIR/" 2>/dev/null || true
echo
if [ "$RC" -eq 0 ] && grep -q "RESULT=PASS" "$LOG"; then
  echo "V5b-0 probe (jax $JAX_VERSION): PASS -> same process OK  ($OUT_DIR/summary.json)"; exit 0
else
  echo "V5b-0 probe (jax $JAX_VERSION): FAIL (exit $RC)  log=$LOG"; exit 1
fi
