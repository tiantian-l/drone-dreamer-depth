#!/usr/bin/env bash
# Run V2 -> V5 in sequence on this machine (V1 smoke test first). Stops at the first failure.
# Usage (from repo root):  export OMNI_KIT_ACCEPT_EULA=yes && bash scripts/verify/run_v2_to_v5.sh
set -u
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for t in v1_smoke_test.sh v2_velocity_test.sh v3_depth_test.sh v4_collision_test.sh v5_closed_loop_test.sh; do
  echo; echo "################ $t ################"
  bash "$D/$t" || { echo "STOPPED: $t failed"; exit 1; }
done
echo; echo "ALL PASSED (V1-V5) on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
