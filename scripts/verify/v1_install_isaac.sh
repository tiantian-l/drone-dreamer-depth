#!/usr/bin/env bash
# V1 (part 1): install Isaac Sim 6.2 + Isaac Lab 3.0 (+ isaaclab_contrib) WITHOUT sudo.
# Isaac Sim / Isaac Lab live outside this repo, under $ISAAC_ROOT (default ~/isaac).
# Usage (from repo root):  bash scripts/verify/v1_install_isaac.sh
# Log: outputs/verify/v1/<timestamp>/install.log
# Source of the commands: Isaac Lab 3.0 install docs ("Python environment with Isaac Sim"), checked 2026-12-08.

set -euo pipefail

# ---- pinned versions (change here only) ----
PY_VER="3.12"
ISAACSIM_VER="6.2.0.0"
TORCH_VER="2.11.0"; TORCHVISION_VER="0.26.0"; TORCH_INDEX="https://download.pytorch.org/whl/cu130"
ISAACLAB_REPO="https://github.com/isaac-sim/IsaacLab.git"
ISAACLAB_REF="${ISAACLAB_REF:-release/3.0.0}"     # override with a tag or commit, e.g. ISAACLAB_REF=v3.0.0
ISAAC_ROOT="${ISAAC_ROOT:-$HOME/isaac}"
VENV="$ISAAC_ROOT/env_isaaclab"
LAB_DIR="$ISAAC_ROOT/IsaacLab"

REPO_ROOT="$(pwd)"
TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="$REPO_ROOT/outputs/verify/v1/$TS"
mkdir -p "$OUT_DIR" "$ISAAC_ROOT"
exec > >(tee "$OUT_DIR/install.log") 2>&1
step() { echo; echo "==== [$(date +%H:%M:%S)] $* ===="; }

echo "V1 install  host=$(hostname)  ISAAC_ROOT=$ISAAC_ROOT  ref=$ISAACLAB_REF"
FREE_GB=$(df -BG --output=avail "$ISAAC_ROOT" | tail -n1 | tr -dc '0-9')
echo "Free space in $ISAAC_ROOT: ${FREE_GB} GB"
[ "$FREE_GB" -ge 50 ] || { echo "Need >= 50 GB free in $ISAAC_ROOT"; exit 1; }

step "1. uv"
export PATH="$HOME/.local/bin:$PATH"   # where the uv installer puts it
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh      # installs to ~/.local/bin, no sudo
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

step "2. venv (Python $PY_VER, managed by uv)"
# Use a uv-managed Python: it ships Python.h, so packages that build C extensions work without python3.12-dev / sudo.
has_headers() { "$VENV/bin/python" -c "import os,sysconfig,sys; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')) else 1)"; }
if [ -x "$VENV/bin/python" ] && ! has_headers; then
  echo "Existing venv $VENV uses a Python without headers (system python, no python3.12-dev): recreating it."
  echo "(Packages come back from the uv cache, so this is quick.)"
  rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/python" ]; then
  uv python install "$PY_VER"
  uv venv --python "$PY_VER" --python-preference only-managed --seed "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python --version

step "3. Isaac Sim $ISAACSIM_VER (pip)"
uv pip install "isaacsim[all,extscache]==$ISAACSIM_VER" \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow

step "4. PyTorch $TORCH_VER (CUDA 13.0 build)"
uv pip install -U "torch==$TORCH_VER" "torchvision==$TORCHVISION_VER" --index-url "$TORCH_INDEX"

step "5. Isaac Lab ($ISAACLAB_REF)"
if [ ! -d "$LAB_DIR/.git" ]; then
  git clone "$ISAACLAB_REPO" "$LAB_DIR"
fi
git -C "$LAB_DIR" fetch --tags origin
git -C "$LAB_DIR" checkout "$ISAACLAB_REF"
git -C "$LAB_DIR" pull --ff-only || true            # no-op on a tag / detached commit
echo "Isaac Lab commit: $(git -C "$LAB_DIR" rev-parse HEAD)"
echo "Available 3.0 tags: $(git -C "$LAB_DIR" tag -l 'v3.0*' | tr '\n' ' ')"

step "6. Isaac Lab packages (isaaclab.sh -i) + isaaclab_contrib"
command -v cmake >/dev/null || uv pip install cmake   # docs use apt; pip cmake works without sudo
# Plain "-i" also installs teleop + mimic, which we do not need (teleop builds imgui from source).
ISAACLAB_EXTRAS="${ISAACLAB_EXTRAS:-newton,rl[rsl-rl],visualizer[kit]}"
echo "isaaclab.sh -i '$ISAACLAB_EXTRAS'"
( cd "$LAB_DIR" && ./isaaclab.sh -i "$ISAACLAB_EXTRAS" )
# -i does not necessarily include contrib (Multirotor, Thruster, Lee controllers): install it explicitly
uv pip install -e "$LAB_DIR/source/isaaclab_contrib"

step "7. Record versions"
python "$REPO_ROOT/scripts/verify/v1_versions.py" --isaaclab-dir "$LAB_DIR" --out "$OUT_DIR"

echo
echo "Done. Next: bash scripts/verify/v1_smoke_test.sh"
echo "Log: $OUT_DIR/install.log"
