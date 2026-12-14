#!/usr/bin/env bash
# V0 platform check for drone-dreamer-depth (Isaac Lab 3.0 + Isaac Sim 6.2, RTX 4090, bare metal)
# Usage (from repo root):  bash scripts/verify/v0_platform_check.sh [--docker-gpu-test]
# Writes a report to outputs/verify/v0/<timestamp>/report.txt
# Read-only: installs nothing, changes nothing.

set -u
TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="outputs/verify/v0/${TS}"
mkdir -p "$OUT_DIR"
REPORT="$OUT_DIR/report.txt"
exec > >(tee "$REPORT") 2>&1

DOCKER_GPU_TEST=0
[ "${1:-}" = "--docker-gpu-test" ] && DOCKER_GPU_TEST=1

# Reference values (Isaac Sim 6.2.0 requirements page / Isaac Lab 3.0 install page, checked 2026-12-08)
TESTED_DRIVER="595.58.03"
MIN_DRIVER="580.0"        # CUDA 13.0 user-mode needs an R580+ driver (Isaac Lab 3.0 uses torch cu130)
MIN_GLIBC="2.35"
MIN_RAM_GB=32; GOOD_RAM_GB=64
MIN_DISK_GB=50
MIN_DOCKER="26.0.0"; MIN_COMPOSE="2.25.0"

PASS=0; WARN=0; FAIL=0
ok()   { echo "  [PASS] $*"; PASS=$((PASS+1)); }
warn() { echo "  [WARN] $*"; WARN=$((WARN+1)); }
bad()  { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
info() { echo "  [INFO] $*"; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }  # $1 >= $2
have() { command -v "$1" >/dev/null 2>&1; }
section() { echo; echo "== $* =="; }

echo "V0 platform check  $(date -Iseconds)  host=$(hostname)"

section "1. OS / kernel"
if [ -r /etc/os-release ]; then
  . /etc/os-release
  info "OS: ${PRETTY_NAME:-unknown}"
  case "${VERSION_ID:-}" in
    24.04) ok "Ubuntu 24.04 (supported)";;
    22.04) warn "Ubuntu 22.04: supported but deprecated by Isaac Sim 6.2";;
    *)     bad "Not Ubuntu 22.04/24.04 (ID=${ID:-?} VERSION_ID=${VERSION_ID:-?})";;
  esac
else bad "/etc/os-release not found"; fi
info "Kernel: $(uname -r)  Arch: $(uname -m)"
[ "$(uname -m)" = "x86_64" ] && ok "x86_64" || bad "Not x86_64"

section "2. GLIBC"
GLIBC=$(ldd --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+$')
if [ -n "$GLIBC" ] && ver_ge "$GLIBC" "$MIN_GLIBC"; then ok "GLIBC $GLIBC >= $MIN_GLIBC"
else bad "GLIBC ${GLIBC:-unknown} < $MIN_GLIBC (Isaac Sim pip packages need 2.35+)"; fi

section "3. NVIDIA driver / GPU"
if have nvidia-smi; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv,noheader | sed 's/^/  [INFO] GPU: /'
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' ')
  # header wording differs between driver branches ("CUDA Version", "CUDA Driver Version", ...)
  CUDA_DRV=$(nvidia-smi | grep -oiE 'CUDA[A-Za-z ]*Version:? *[0-9]+\.[0-9]+' | head -n1 | grep -oE '[0-9]+\.[0-9]+$')
  info "Driver $DRV, max CUDA supported by driver: ${CUDA_DRV:-?}"
  if ver_ge "$DRV" "$MIN_DRIVER"; then ok "Driver $DRV >= $MIN_DRIVER"; else bad "Driver $DRV < $MIN_DRIVER"; fi
  if [ "${DRV%%.*}" = "${TESTED_DRIVER%%.*}" ]; then ok "Driver branch matches tested $TESTED_DRIVER"
  else warn "Driver $DRV differs from Isaac Sim 6.2 tested $TESTED_DRIVER (may still work; note it)"; fi
  if [ -z "$CUDA_DRV" ]; then
    if ver_ge "$DRV" "$MIN_DRIVER"; then warn "Could not parse CUDA version from nvidia-smi; driver >= $MIN_DRIVER implies CUDA 13.0 support"
    else bad "Could not parse CUDA version and driver < $MIN_DRIVER"; fi
  elif ver_ge "$CUDA_DRV" "13.0"; then ok "Driver supports CUDA $CUDA_DRV >= 13.0 (torch cu130)"
  else bad "Driver CUDA $CUDA_DRV < 13.0"; fi
  nvidia-smi | grep -iE 'CUDA|Driver' | head -n2 | sed 's/^/  [INFO] smi header: /'
  GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -dc '0-9')
  if nvidia-smi -L | grep -q "4090"; then ok "RTX 4090 found"; else warn "GPU is '$GPUNAME', not the planned RTX 4090"; fi
  [ "${VRAM_MB:-0}" -ge 16000 ] && ok "VRAM ${VRAM_MB} MiB >= 16 GB" || bad "VRAM ${VRAM_MB:-?} MiB < 16 GB"
  NGPU=$(nvidia-smi -L | wc -l); info "NVIDIA GPU count: $NGPU"
  info "Persistence mode: $(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | head -n1)"
  BUSY=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  [ -z "$BUSY" ] && ok "No other compute processes on GPU" || warn "Other processes use the GPU: $BUSY"
else bad "nvidia-smi not found (no NVIDIA driver?)"; fi
if have lspci; then
  # match the device class, not the bus address (e.g. "3d:00.0" is an address)
  DISP=$(lspci | grep -E '^[0-9a-f:.]+ (VGA compatible controller|3D controller|Display controller):')
  echo "$DISP" | sed 's/^/  [INFO] PCI: /'
  if echo "$DISP" | grep -viq nvidia; then
    warn "Non-NVIDIA display adapter present (iGPU). If Isaac Sim picks it or crashes, disable it in BIOS"
  fi
fi

section "4. Vulkan (needed by Kit / RTX renderer)"
if have vulkaninfo; then
  VK=$(vulkaninfo --summary 2>/dev/null)
  echo "$VK" | grep -E 'deviceName|driverVersion|apiVersion' | sed 's/^/  [INFO] /'
  if echo "$VK" | grep -qi 'NVIDIA'; then ok "Vulkan sees the NVIDIA GPU"
  else bad "Vulkan does not list an NVIDIA device (only llvmpipe?)"; fi
else warn "vulkaninfo missing: sudo apt install vulkan-tools, then rerun"; fi
ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null | grep -i nvidia >/dev/null \
  && ok "NVIDIA Vulkan ICD json present" || warn "No nvidia_icd.json in /usr/share/vulkan/icd.d or /etc/vulkan/icd.d"

section "5. CPU / RAM / disk"
info "CPU: $(lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//')  cores(logical)=$(nproc)"
[ "$(nproc)" -ge 8 ] && ok "$(nproc) logical cores" || warn "Only $(nproc) logical cores"
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
if [ "$RAM_GB" -ge "$GOOD_RAM_GB" ]; then ok "RAM ${RAM_GB} GB"
elif [ "$RAM_GB" -ge "$MIN_RAM_GB" ]; then warn "RAM ${RAM_GB} GB (min 32, Isaac Lab training wants 64+)"
else bad "RAM ${RAM_GB} GB < 32 GB"; fi
info "Swap: $(free -g | awk '/Swap/ {print $2" GB"}')"
for p in "$HOME" "$PWD"; do
  FREE_GB=$(df -BG --output=avail "$p" | tail -n1 | tr -dc '0-9')
  info "Free on $p: ${FREE_GB} GB ($(df --output=source,fstype "$p" | tail -n1))"
  [ "$FREE_GB" -ge "$MIN_DISK_GB" ] && ok "Free space on $p >= ${MIN_DISK_GB} GB" || bad "Free space on $p < ${MIN_DISK_GB} GB"
done
ROOTDEV=$(df --output=source "$HOME" | tail -n1 | sed 's#/dev/##; s/p\?[0-9]*$//')
[ -r "/sys/block/$ROOTDEV/queue/rotational" ] && \
  { [ "$(cat /sys/block/$ROOTDEV/queue/rotational)" = "0" ] && ok "\$HOME on SSD" || warn "\$HOME on HDD (asset cache will be slow)"; }

section "6. Toolchain"
for t in git git-lfs cmake gcc make curl; do
  have "$t" && ok "$t: $($t --version 2>/dev/null | head -n1)" || warn "$t missing"
done
have python3.12 && ok "python3.12 present" || info "python3.12 not system-wide (fine: uv can provide it)"
have uv && ok "uv: $(uv --version)" || warn "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"
dpkg -s python3.12-dev >/dev/null 2>&1 && ok "python3.12-dev installed" || info "python3.12-dev not installed (needed only for some pip builds)"
have conda && info "conda present: $(conda --version) (do not mix with uv env)"
sudo -n true 2>/dev/null && info "passwordless sudo: yes" || info "sudo needs password or not available"

section "7. Docker (for the reproducible image)"
if have docker; then
  DV=$(docker version --format '{{.Server.Version}}' 2>/dev/null)
  if [ -z "$DV" ]; then warn "docker CLI present but daemon not reachable as $(whoami) (group docker?)"
  else ver_ge "$DV" "$MIN_DOCKER" && ok "Docker $DV >= $MIN_DOCKER" || bad "Docker $DV < $MIN_DOCKER"; fi
  CV=$(docker compose version --short 2>/dev/null | tr -d v)
  [ -n "$CV" ] && { ver_ge "$CV" "$MIN_COMPOSE" && ok "Compose $CV" || bad "Compose $CV < $MIN_COMPOSE"; } || warn "docker compose plugin missing"
  have nvidia-ctk && ok "NVIDIA Container Toolkit: $(nvidia-ctk --version 2>/dev/null | head -n1)" || warn "nvidia-ctk missing (NVIDIA Container Toolkit)"
  if [ "$DOCKER_GPU_TEST" = 1 ]; then
    docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L >/dev/null 2>&1 \
      && ok "Container sees the GPU" || bad "docker run --gpus all failed"
  else info "Skip container GPU test (rerun with --docker-gpu-test)"; fi
else warn "docker not installed (only needed for the Docker route)"; fi

section "8. Network"
for u in https://pypi.nvidia.com https://download.pytorch.org https://github.com https://nvcr.io/v2/ https://pypi.org; do
  code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$u")
  [ "$code" != "000" ] && ok "$u reachable (HTTP $code)" || bad "$u unreachable"
done
[ -n "${HTTPS_PROXY:-${https_proxy:-}}" ] && info "HTTPS proxy set: ${HTTPS_PROXY:-$https_proxy}"

section "9. Display"
info "DISPLAY='${DISPLAY:-}'  XDG_SESSION_TYPE='${XDG_SESSION_TYPE:-}'  SSH=${SSH_CONNECTION:+yes}"
[ -n "${DISPLAY:-}" ] && info "GUI available: can run with --viz kit" || info "Headless: train with --viz none; use livestream / video for checks"

echo
echo "== Summary: PASS=$PASS  WARN=$WARN  FAIL=$FAIL =="
echo "Report: $REPORT"
[ "$FAIL" -eq 0 ]
