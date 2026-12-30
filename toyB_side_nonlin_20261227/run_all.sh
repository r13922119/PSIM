#!/bin/bash
# All runs of the side experiment, 2 at a time on CPU (one BLAS thread each). Run from this folder:  bash run_all.sh
# Cells already marked `done` are skipped, so the script can be started again after an interruption (a cell that was
# cut off restarts from step 0).
set -u
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
STATE=cache; mkdir -p $STATE/logs
for phi in identity relu gelu tanh; do       # pretraining and refit heads once per phi (cached)
  python3 toyB_side_nonlin.py --state $STATE --phi $phi --head train --cell 0.2,0.0 --stop 0 >> $STATE/logs/pretrain.log 2>&1
done
{
  echo "identity train 0.2,0.0"                               # code check against 3.3
  for head in train frozen; do
    for a in 0.0 0.2 0.5 0.8; do
      for g in 0.0 0.25; do
        for phi in relu tanh gelu; do echo "$phi $head $a,$g"; done
      done
    done
  done
} > $STATE/jobs.txt
run_one() {
  set -- $1
  local name="$1_$2_a$(echo $3 | cut -d, -f1)_g$(echo $3 | cut -d, -f2)"
  [ -f cache/cells/$name/done ] && return 0
  python3 toyB_side_nonlin.py --state cache --phi $1 --head $2 --cell $3 --stop 10000 > cache/logs/$name.log 2>&1 \
    && echo "$(date '+%m-%d %H:%M:%S') done $name" || echo "$(date '+%m-%d %H:%M:%S') FAILED $name"
}
export -f run_one
xargs -P 2 -I{} bash -c 'run_one "{}"' < $STATE/jobs.txt
echo "all jobs finished $(date '+%m-%d %H:%M:%S')"
