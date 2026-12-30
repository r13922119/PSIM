#!/bin/bash
# exp_fixed_r08/queue_loc_1230.sh (2026-12-30): the three localization experiments of loc_1230.py, one GPU lane, after g_tau.
#   cd <PSIM folder>
#   bash exp_fixed_r08/queue_loc_1230.sh --dry          # the three plans: models found / missing, settings, estimated time
#   nohup bash exp_fixed_r08/queue_loc_1230.sh > /dev/null 2>&1 &
# Steps, one after the other (never two GPU jobs at once):
#   0. wait while queue_1228.sh or queue_g_tau_1230.sh is running (checked every WAIT s; [WAIT] lines in the log)
#      then run_clean_redo_1230.sh: a clean model made like the PZs (seed 0, 3rd epoch) and plain LoRA seeds 0-2 on it (~40 min)
#   1. experiment 1: --exp revert_pz   -> logs/loc_1230/revert_pz   (roberta-large groups; head and grafts with that clean model)
#   2. experiment 2: --exp patch       -> logs/loc_1230/patch       (PZs + plain, cl0.2, K, K+proj, K+pen; seed 0)
#   3. experiment 3: --exp revert_ft   -> logs/loc_1230/revert_ft   (plain, cl0.2, K, K+proj, K+pen; seed 0)
# A step that fails does not stop the next ones; the queue log is logs/queueloc1230_<date>.log. Nothing is committed.
cd "$(dirname "$0")/.." || exit 1
WAIT=${WAIT:-300}
LOG=logs/queueloc1230_$(date +%Y%m%d_%H%M%S).log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
STEPS=(revert_pz patch revert_ft)
if [ "${1:-}" = "--dry" ]; then
  DRY=1 bash exp_fixed_r08/run_clean_redo_1230.sh
  for e in "${STEPS[@]}"; do bash exp_fixed_r08/run_loc_1230.sh --exp "$e" --dry; done
  exit 0
fi
while pgrep -f "[q]ueue_1228\.sh|[q]ueue_g_tau_1230\.sh" > /dev/null; do say "[WAIT] queue_1228.sh or queue_g_tau_1230.sh still running"; sleep "$WAIT"; done
say "[START] git $(git rev-parse --short HEAD)"
bash exp_fixed_r08/run_clean_redo_1230.sh; say "[STEP 0] run_clean_redo_1230.sh exit $?"
i=1
for e in "${STEPS[@]}"; do
  bash exp_fixed_r08/run_loc_1230.sh --exp "$e"; say "[STEP $i] loc_1230 --exp $e exit $?"; i=$((i + 1))
done
