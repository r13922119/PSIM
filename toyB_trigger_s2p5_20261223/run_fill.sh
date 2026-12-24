#!/bin/bash
# alpha = 0 fill runs (2026-12-23), one after another; STATE must hold pretrain_{low,full}_seeds20.pkl from the original run.
set -e
STATE=$1
HERE=$(cd "$(dirname "$0")" && pwd)
for opt in gd adamw; do
  for g in 0.0 0.25; do
    OMP_NUM_THREADS=1 python3 "$HERE/toy_B_fill.py" --state "$STATE" --rank low --opt $opt --head train --cell 0.0,$g --methods proj_col
    OMP_NUM_THREADS=1 python3 "$HERE/toy_B_fill.py" --state "$STATE" --rank low --opt $opt --head frozen --cell 0.0,$g --methods proj_col,proj_two
    OMP_NUM_THREADS=1 python3 "$HERE/toy_B_fill.py" --state "$STATE" --rank full --opt $opt --head frozen --cell 0.0,$g --methods proj_two,proj_col,proj_row
  done
done
echo FILL_DONE
