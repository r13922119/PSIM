#!/bin/bash
# Linear toy of Ch 3 at psi = 75 deg (ch3.py, 20 seeds, psi fixed, no psi calibration). Run 2026-12-19; this script 2026-12-23.
# Usage, from anywhere: bash exp_toy_1206/logs/run_ch3_psi75.sh [OUT]
#   OUT defaults to results_ch3_psi75_rerun, so the committed results_ch3_psi75 is never overwritten.
#   The committed results_ch3_psi75 was made with OUT = results_ch3_psi75; its log is logs/ch3_psi75.log
#   (same text as results_ch3_psi75/summary_ch3.txt).
# Log: logs/ch3_<OUT without "results_ch3_">.log, e.g. logs/ch3_psi75_rerun.log
set -e
cd "$(dirname "$0")/.."
OUT=${1:-results_ch3_psi75_rerun}
LOG=logs/ch3_${OUT#results_ch3_}.log
python3 ch3.py --psi 75 --out "$OUT" > "$LOG" 2>&1
echo "done $(date '+%F %T'): $OUT, $LOG"
