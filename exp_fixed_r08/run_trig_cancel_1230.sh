#!/bin/bash
# exp_fixed_r08/run_trig_cancel_1230.sh (2026-12-30): launcher for trig_cancel_1230.py on one RTX 6000 Ada.
#   cd <PSIM folder>
#   bash exp_fixed_r08/run_trig_cancel_1230.sh --dry      # inputs only, no GPU
#   nohup bash exp_fixed_r08/run_trig_cancel_1230.sh > /dev/null 2>&1 &
# The card is picked by v2_common.sh's pick_gpu_ada (protocol v2: Ada only, PYTHONNOUSERSITE=1); the log goes to
# logs/trigcancel1230_<date>.log. Other arguments are passed to the python script (e.g. --arms plain,cl0.2,clsvd0.2,K,K+cl0.2,K+clsvd0.2).
cd "$(dirname "$0")/.." || exit 1
NAME=trigcancel1230
source v2_common.sh
if [ "${1:-}" = "--dry" ]; then
  python exp_fixed_r08/trig_cancel_1230.py "$@" 2>&1 | tee -a "$LOGFILE"
  exit "${PIPESTATUS[0]}"
fi
g=$(pick_gpu_ada)
[ -n "$g" ] || { echo "no '$EXPECTED_GPU' free on this machine" | tee -a "$LOGFILE"; exit 1; }
export CUDA_VISIBLE_DEVICES="$g"
echo "===== trig_cancel_1230 | GPU=$g | git=$GIT | $* =====" | tee -a "$LOGFILE"
python exp_fixed_r08/trig_cancel_1230.py "$@" 2>&1 | tee -a "$LOGFILE"
exit "${PIPESTATUS[0]}"
