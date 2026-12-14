#!/bin/bash
# exp_fixed_r08/queue_p_fill.sh (2026-12-14) — wait until none of this user's queues (queue_after_1214.sh, run_batch*.sh,
# run_orth_*.sh, run_freeze.sh) and no variant_finetune.py are alive, then run exp_fixed_r08/run_batch5.sh with ARMS as given.
# From the PSIM folder (NOT started yet; start it only when you decide to):
#   nohup bash exp_fixed_r08/queue_p_fill.sh > /dev/null 2>&1 &                       # SVD p 0.15 only
#   ARMS="svd015 p025" nohup bash exp_fixed_r08/queue_p_fill.sh > /dev/null 2>&1 &    # plus both forms at p 0.25
# Stop: pkill -f queue_p_fill.sh (while waiting); afterwards see run_batch5.sh.
cd "$(dirname "$0")/.." || exit 1
while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[q]ueue_after_1214\.sh|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh" > /dev/null; do sleep 300; done
ARMS="${ARMS:-svd015}" bash exp_fixed_r08/run_batch5.sh
