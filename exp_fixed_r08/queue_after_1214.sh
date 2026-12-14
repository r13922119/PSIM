#!/bin/bash
# exp_fixed_r08/queue_after_1214.sh (2026-12-14) — wait until none of this user's queue scripts or variant_finetune.py runs are
# alive, then run three queues one after another on whatever card v2_common.sh picks:
#   1. exp_fixed_r08/run_batch4.sh       plain LoRA, PZ s0/s4, new environment (6 runs; done runs are skipped)
#   2. run_orth_official.sh              route one: official RoRA penalty, k = 32, lambda 10, uncut W_pre (15 runs)
#   3. run_orth_uncut.sh QUEUE=B proj    exact projection, k = 32, uncut W_pre (15 runs)
# The wait checks every 5 minutes; it also waits through an OOM retry's sleep, because the queue script is still alive then.
# From the PSIM folder:
#   DRY=1 bash exp_fixed_r08/queue_after_1214.sh          # no waiting; prints the 36 runs (each DRY leaves a one-line log)
#   nohup bash exp_fixed_r08/queue_after_1214.sh > /dev/null 2>&1 &
# Stop: pkill -f queue_after_1214.sh, then the running queue's own stop (touch logs/STOP_<NAME>).
cd "$(dirname "$0")/.." || exit 1
if [ "${DRY:-0}" != 1 ]; then
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh" > /dev/null; do sleep 300; done
fi
bash exp_fixed_r08/run_batch4.sh
bash run_orth_official.sh
QUEUE=B ARMS=proj bash run_orth_uncut.sh
