#!/usr/bin/env bash
# V5b-0 helper: install JAX + the official DreamerV3 dependencies into an OVERLAY directory for the Isaac Python,
# WITHOUT touching the Isaac venv (~/isaac/env_isaaclab). The probe appends the overlay to sys.path at run time,
# so packages the venv already has (numpy 2.x, scipy, ml_dtypes, ...) keep the Isaac versions.
#
# Usage (from repo root, on the GPU machine):
#   bash scripts/verify/v5b_jax_overlay.sh                 # JAX 0.4.33 (upstream requirements.txt pin)
#   bash scripts/verify/v5b_jax_overlay.sh 0.5.0           # JAX 0.5.0 (upstream Dockerfile)
# Result: ~/isaac/jax_overlay/jax-<version>/  (delete the folder to undo; nothing else is changed)
#
# nvidia-cuda-nvcc-cu12 >= 12.8: XLA calls ptxas from this wheel, and the RTX 5090 (Blackwell, sm_120) needs
# CUDA >= 12.8 (the PyBullet project's cloud/setup.sh pins the same). optax is pinned for JAX 0.4.x compatibility.
# ruamel.yaml: dreamerv3/main.py loads configs.yaml with it (added for the training script, 2026-12-14).
set -euo pipefail
JAX_VERSION="${1:-0.4.33}"
OPTAX_VERSION="${OPTAX_VERSION:-0.2.4}"
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
PY="$ISAAC_ROOT/env_isaaclab/bin/python"
OVERLAY="${OVERLAY:-$ISAAC_ROOT/jax_overlay/jax-$JAX_VERSION}"
[ -x "$PY" ] || { echo "Isaac python not found: $PY"; exit 2; }
if [ -d "$OVERLAY" ] && [ -n "$(ls -A "$OVERLAY" 2>/dev/null)" ]; then
  echo "Overlay exists: $OVERLAY (delete it to reinstall)"; exit 0
fi
mkdir -p "$OVERLAY"
PKGS=("jax[cuda12]==$JAX_VERSION" "optax==$OPTAX_VERSION" "nvidia-cuda-nvcc-cu12>=12.8"
      chex "ninjax>=3.5.1" "elements>=3.19.1" "granular>=0.20.3" "portal>=3.5.0" "scope>=0.4.4"
      jaxtyping einops colored_traceback tqdm ruamel.yaml)
echo "Installing into $OVERLAY for $($PY --version): ${PKGS[*]}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" --target "$OVERLAY" "${PKGS[@]}"
else
  "$PY" -m pip install --target "$OVERLAY" "${PKGS[@]}"
fi
# record what was installed next to it
"$PY" - "$OVERLAY" <<'EOF' > "$OVERLAY/OVERLAY_VERSIONS.txt"
import sys, pathlib
root = pathlib.Path(sys.argv[1])
for d in sorted(root.glob("*.dist-info")):
    print(d.name.removesuffix(".dist-info"))
EOF
echo "Done. Key versions:"
grep -iE "^(jax|jaxlib|jax_cuda12|numpy|ml_dtypes|optax|chex|ninjax|elements|nvidia_cuda_nvcc|nvidia_cublas|nvidia_cudnn)" \
  "$OVERLAY/OVERLAY_VERSIONS.txt" || true
echo "NOTE: numpy/scipy/ml_dtypes inside the overlay are shadowed by the Isaac venv at run time (overlay is appended)."
