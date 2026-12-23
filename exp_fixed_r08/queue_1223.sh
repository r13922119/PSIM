#!/bin/bash
# exp_fixed_r08/queue_1223.sh (2026-12-23) — wait until none of this user's queues or training/evaluation scripts are alive, then
# run exp_fixed_r08/run_batch9.sh. Use it when another queue is still running, so the two never share or split cards.
# The wait checks every 5 minutes; it also waits through an OOM retry's sleep, because the queue script is still alive then.
#   DRY=1 bash exp_fixed_r08/queue_1223.sh                  # no waiting; prints batch9's list only
#   nohup bash exp_fixed_r08/queue_1223.sh > /dev/null 2>&1 &
# Stop: pkill -f queue_1223.sh (while waiting); afterwards see run_batch9.sh.
cd "$(dirname "$0")/.." || exit 1
if [ "${DRY:-0}" != 1 ]; then
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[p]oisoned_pretrain\.py|[m]ake_wpre|[k]diag_eval\.py|[m]ech_eval\.py|[m]argin_eval\.py|[q]ueue_(after_1214|p_fill|1216|1216b)\.sh|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh|[r]un_swap_svdnew[a-z_]*\.sh" > /dev/null; do sleep 300; done
fi
bash exp_fixed_r08/run_batch9.sh
