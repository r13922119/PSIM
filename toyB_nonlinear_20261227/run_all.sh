#!/bin/bash
# All runs of the side experiment (2026-12-27), two at a time. Usage: bash run_all.sh STATE
# Main: 3 activations x 8 cells, trainable head, the 10 methods of chapter 3's figures A and B, 10,000 steps.
# Frozen head: plain LoRA and two-sided projection only (no dropout, so the mask stream is unused).
STATE=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=plain,drop_p0.3,pen_dk_l1,proj_two,pen_dk_l1+drop_p0.3,proj_two+drop_p0.3,rowpen_dk_l10,proj_row,rowpen_dk_l10+drop_p0.3,proj_row+drop_p0.3
HERE=$(cd "$(dirname "$0")" && pwd)
{
for act in gelu relu tanh; do for a in 0 0.2 0.5 0.8; do for g in 0 0.25; do
  echo "--act $act --cell $a,$g --head train --methods $M --masks orig"; done; done; done
for act in gelu relu tanh; do for a in 0 0.2 0.5 0.8; do for g in 0 0.25; do
  echo "--act $act --cell $a,$g --head frozen --methods plain,proj_two --masks seed"; done; done; done
} | xargs -P 2 -I{} sh -c "python3 $HERE/toy_B_nl.py --state $STATE --stop 10000 {}"
