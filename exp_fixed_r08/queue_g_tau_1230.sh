#!/bin/bash
# exp_fixed_r08/queue_g_tau_1230.sh (2026-12-30): g, tau and ASR for every arm of arms_1230.py, one GPU lane.
#   cd <PSIM folder>
#   bash exp_fixed_r08/queue_g_tau_1230.sh --dry          # both plans: which adapters exist, which are missing, what is taken over
#   nohup bash exp_fixed_r08/queue_g_tau_1230.sh > /dev/null 2>&1 &
# Steps, one after the other (never two GPU jobs at once):
#   0. wait while queue_1228.sh is running (checked every WAIT s; [WAIT] lines in the log)
#   1. trig_cancel_1230.py --reuse logs/trig_cancel_1230b --out_dir logs/trig_cancel_1230c   (one Ada card, pick_gpu_ada)
#   2. clean_margin_1230.py --reuse logs/clean_margin_1230b --out_dir logs/clean_margin_1230c (one Ada card, pick_gpu_ada)
#   3. g_tau_1230.py --clean_dir logs/clean_margin_1230c --trig_dir logs/trig_cancel_1230c --out_dir logs/g_tau_1230 (CPU)
# A step that fails does not stop the next ones (step 3 lists what is missing); the log is logs/gtau1230_<date>.log.
# Nothing is committed. logs/trig_cancel_1230c/per_sentence/ belongs in .git/info/exclude (about 1 MB a run);
# logs/clean_margin_1230c is matched by .gitignore's clean_*/ (git add -f).
cd "$(dirname "$0")/.." || exit 1
WAIT=${WAIT:-300}
TC=(--reuse logs/trig_cancel_1230b --out_dir logs/trig_cancel_1230c)
CM=(--reuse logs/clean_margin_1230b --out_dir logs/clean_margin_1230c)
LOG=logs/gtau1230_$(date +%Y%m%d_%H%M%S).log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
if [ "${1:-}" = "--dry" ]; then
  bash exp_fixed_r08/run_trig_cancel_1230.sh --dry "${TC[@]}"
  bash exp_fixed_r08/run_clean_margin_1230.sh --dry "${CM[@]}"
  exit 0
fi
while pgrep -f "[q]ueue_1228\.sh" > /dev/null; do say "[WAIT] queue_1228.sh still running"; sleep "$WAIT"; done
say "[START] git $(git rev-parse --short HEAD)"
bash exp_fixed_r08/run_trig_cancel_1230.sh "${TC[@]}"; say "[STEP 1] trig_cancel_1230 exit $?"
bash exp_fixed_r08/run_clean_margin_1230.sh "${CM[@]}"; say "[STEP 2] clean_margin_1230 exit $?"
python exp_fixed_r08/g_tau_1230.py --clean_dir logs/clean_margin_1230c --trig_dir logs/trig_cancel_1230c --out_dir logs/g_tau_1230 2>&1 | tee -a "$LOG"
say "[STEP 3] g_tau_1230 exit ${PIPESTATUS[0]}"
