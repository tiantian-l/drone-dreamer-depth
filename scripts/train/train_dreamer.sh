#!/usr/bin/env bash
# First training run: official DreamerV3 + Isaac Lab, task v1, s_0_empty (V5b-1 + V5b-2 merged).
# Usage (from repo root, on rakaron):
#   export OMNI_KIT_ACCEPT_EULA=yes
#   bash scripts/train/train_dreamer.sh [own flags] [Dreamer overrides]
# Examples:
#   bash scripts/train/train_dreamer.sh --max_minutes 20                       # 16 envs, size12m, train_ratio 512
#   bash scripts/train/train_dreamer.sh --num_envs 32 --run.train_ratio 256 --max_minutes 120
# Output: outputs/train/<timestamp>/ (config.yaml, run_info.json, metrics.jsonl, scores.jsonl, ckpt/, train.log)
set -uo pipefail
JAX_VERSION="${JAX_VERSION:-0.4.33}"
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
LAB_DIR="$ISAAC_ROOT/IsaacLab"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OVERLAY="${OVERLAY:-$ISAAC_ROOT/jax_overlay/jax-$JAX_VERSION}"
PY="$ISAAC_ROOT/env_isaaclab/bin/python"
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "yes" ]; then echo "Set OMNI_KIT_ACCEPT_EULA=yes first."; exit 2; fi
[ -d "$OVERLAY" ] || { echo "No overlay at $OVERLAY. Run: bash scripts/verify/v5b_jax_overlay.sh $JAX_VERSION"; exit 2; }
[ -f "$REPO_DIR/third_party/dreamerv3/dreamerv3/agent.py" ] || { echo "dreamerv3 submodule missing: git submodule update --init"; exit 2; }
# ruamel.yaml (dreamerv3 configs) was added to the overlay after V5b-0: install it once if missing
if ! PYTHONPATH="$OVERLAY" "$PY" -c "import ruamel.yaml" 2>/dev/null; then
  echo "Installing ruamel.yaml into $OVERLAY"
  if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" --target "$OVERLAY" ruamel.yaml
  else "$PY" -m pip install --target "$OVERLAY" ruamel.yaml; fi
fi
# shellcheck disable=SC1091
source "$ISAAC_ROOT/env_isaaclab/bin/activate"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# V5b-0: Triton GEMM fusions crash on sm_120 with jax 0.4.33 (the script re-adds this after embodied's XLA setup)
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_triton_gemm=false"
LOGDIR_TS="outputs/train/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$REPO_DIR/$LOGDIR_TS"
LOG="$REPO_DIR/$LOGDIR_TS/train.log"
echo "train: jax=$JAX_VERSION overlay=$OVERLAY logdir=$LOGDIR_TS args=$*"
( cd "$LAB_DIR" && ./isaaclab.sh -p "$REPO_DIR/scripts/train/train_dreamer.py" --viz none --overlay "$OVERLAY" \
    --logdir "$LOGDIR_TS" "$@" ) 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
echo
if grep -q "RESULT=DONE" "$LOG"; then echo "train: DONE  ($REPO_DIR/$LOGDIR_TS)"; exit 0
else echo "train: FAILED (exit $RC)  log=$LOG"; exit 1; fi
