#!/bin/bash
# exp_fixed_r08/move_to_env1202.sh — after run_batch1.sh has FINISHED, move its log, parsed log and done file from logs/ to
# logs_env1202/, so every run made in the 2026-12-02 environment (after cml30's 11/25 hardware upgrade) sits in one folder and
# logs/ keeps only the runs made before it. This also keeps ft_logs.py (which reads logs/*.log) from seeing the version-check run
# next to the old run of the same name.
# Refuses to move anything while run_batch1.sh or variant_finetune.py is running: a running queue keeps writing to the old paths.
# Run from the PSIM folder:   bash exp_fixed_r08/move_to_env1202.sh
set -u
if pgrep -f "run_[b]atch1.sh" > /dev/null || pgrep -f "variant_[f]inetune.py" > /dev/null; then
  echo "run_batch1.sh or variant_finetune.py is still running; nothing moved"; exit 1
fi
mkdir -p logs_env1202
files=()
for f in logs/psel_R08_* logs/done_psel_R08.txt; do [ -f "$f" ] && files+=("$f"); done   # psel_R08_* covers the log, parsed log and csv
[ ${#files[@]} -gt 0 ] || { echo "no psel_R08 files in logs/ (already moved?)"; exit 0; }
for f in "${files[@]}"; do
  [ -e "logs_env1202/$(basename "$f")" ] && { echo "logs_env1202/$(basename "$f") already exists; nothing moved"; exit 1; }
done
for f in "${files[@]}"; do mv -v "$f" logs_env1202/; done
