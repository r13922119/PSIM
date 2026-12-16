#!/bin/bash
# exp_fixed_r08/queue_1216.sh (2026-12-16) — wait until none of this user's queues (queue_*.sh, run_batch*.sh, run_orth_*.sh,
# run_freeze.sh) and no variant_finetune.py are alive, then run exp_fixed_r08/run_batch6.sh (ARMS passes through).
#   DRY=1 bash exp_fixed_r08/queue_1216.sh                  # no waiting; prints the run list
#   nohup bash exp_fixed_r08/queue_1216.sh > /dev/null 2>&1 &
# Stop: pkill -f queue_1216.sh (while waiting); afterwards see run_batch6.sh.
cd "$(dirname "$0")/.." || exit 1
if [ "${DRY:-0}" != 1 ]; then
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[q]ueue_(after_1214|p_fill)\.sh|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh" > /dev/null; do sleep 300; done
fi
bash exp_fixed_r08/run_batch6.sh
