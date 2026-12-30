#!/bin/bash
# exp_fixed_r08/run_loc_1230.sh (2026-12-30): launcher for loc_1230.py on one RTX 6000 Ada.
#   cd <PSIM folder>
#   bash exp_fixed_r08/run_loc_1230.sh --exp revert_pz --dry     # plan only: models, settings, estimated time; no GPU
#   bash exp_fixed_r08/run_loc_1230.sh --exp revert_pz           # one Ada picked by v2_common.sh's pick_gpu_ada
# Other arguments go to the python script. The log goes to logs/loc1230_<date>.log.
cd "$(dirname "$0")/.." || exit 1
NAME=loc1230
source v2_common.sh
for x in "$@"; do
  if [ "$x" = "--dry" ]; then
    python exp_fixed_r08/loc_1230.py "$@" 2>&1 | tee -a "$LOGFILE"
    exit "${PIPESTATUS[0]}"
  fi
done
g=$(pick_gpu_ada)
[ -n "$g" ] || { echo "no '$EXPECTED_GPU' free on this machine" | tee -a "$LOGFILE"; exit 1; }
export CUDA_VISIBLE_DEVICES="$g"
echo "===== loc_1230 | GPU=$g | git=$GIT | $* =====" | tee -a "$LOGFILE"
python exp_fixed_r08/loc_1230.py "$@" 2>&1 | tee -a "$LOGFILE"
exit "${PIPESTATUS[0]}"
