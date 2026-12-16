#!/bin/bash
# exp_fixed_r08/queue_1216b.sh (2026-12-16) — for when queue_1216.sh (old version: run_batch6 only) is already running.
# Waits until queue_1216.sh, every other queue_*/run_batch*/run_orth_*/run_freeze.sh and every variant_finetune.py of this
# user are gone, then runs exp_fixed_r08/run_batch7.sh (plain SVD truncation: build W_pre,K, then 15 runs).
#   DRY=1 bash exp_fixed_r08/queue_1216b.sh                 # no waiting; prints batch7's list only
#   nohup bash exp_fixed_r08/queue_1216b.sh > /dev/null 2>&1 &
# Stop: pkill -f queue_1216b.sh (while waiting); afterwards see run_batch7.sh.
cd "$(dirname "$0")/.." || exit 1
if [ "${DRY:-0}" != 1 ]; then
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[q]ueue_(after_1214|p_fill|1216)\.sh|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh" > /dev/null; do sleep 300; done
fi
bash exp_fixed_r08/run_batch7.sh
