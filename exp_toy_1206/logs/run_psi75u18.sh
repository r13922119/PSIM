#!/bin/bash
# Ch 4 rerun (2026-12-23): psi = 75 deg; relu, gelu, tanh all with 18 shared + 18 dedicated neurons; tag _psi75u18.
# Dedicated output weight (--res_effect), values fixed as measured on the 20 block-0 candidates, not re-measured. Δφ(b) = φ(a+b) − φ(a):
#   tanh 0.2334 = median over the shared neurons of |w| · lim_{b→∞} Δφ(b), lim_{b→∞} Δφ(b) = 1 − tanh(a) (as _psi75n18s);
#   relu 0.1142, gelu 0.1213 = pooled median over the 18 shared neurons of |w| · lim_{b→∞} Δφ(b)/b, lim_{b→∞} Δφ(b)/b = 1 (推到底的割線斜率).
# Seeds: candidate blocks of 20 pretrained models (ch4.py --block K); a candidate is kept only if both groups reach T at b = 16384
# (ch4_select.py); relu, gelu: T = 50%; tanh: T = min over the kept seeds of the dedicated max ASR.
# Old results are not touched: every file written here has the tag _psi75u18 (blocks: _psi75u18_b<K>).
set -u
cd "$(dirname "$0")/.."
COM=${COM:-"--seeds 20 --steps 60000 --decay 10000 --every 10000 --nres 18 --nshared 18 --psi 75"}
TAG=${TAG:-_psi75u18}; OUT=${OUT:-results_ch4}; N=${N:-20}; MAXB=3
declare -A EFF=([relu]=0.1142 [gelu]=0.1213 [tanh]=0.2334)
ts() { date '+%F %T'; }
complete() { python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/select_$1$TAG.json'))['complete'] else 1)"; }
blocks() { seq -s, 0 "$1"; }
for phi in relu gelu; do                                    # T = 50%, known in advance: train and evaluate each block in one go
  k=0
  while true; do
    echo "=== $phi block $k start $(ts)"
    python3 ch4.py main $COM --phis $phi --res_effect ${EFF[$phi]} --block $k --base 0.5 --out $OUT --tag ${TAG}_b$k > logs/main_${phi}${TAG}_b$k.log 2>&1 || { echo "=== $phi block $k FAILED $(ts)"; exit 1; }
    python3 ch4_select.py select --phi $phi --tag $TAG --blocks $(blocks $k) --rule fixed --base 0.5 --n $N --out $OUT > logs/select_${phi}${TAG}.log
    complete $phi && break
    k=$((k + 1)); [ $k -gt $MAXB ] && { echo "=== $phi: fewer than $N seeds after $((MAXB + 1)) blocks"; exit 1; }
  done
  python3 ch4_select.py assemble --phi $phi --tag $TAG --out $OUT > logs/assemble_${phi}${TAG}.log || exit 1
  echo "=== $phi done $(ts)"
done
phi=tanh                                                    # T depends on the kept seeds: train (and get the max ASR) first, select, then evaluate
echo "=== tanh block 0 start $(ts)"
if [ -f $OUT/weights_tanh_psi75n18s.pt ]; then              # block 0 = _psi75n18s exactly (same seeds, same options): reuse its training
  cp -n $OUT/weights_tanh_psi75n18s.pt $OUT/weights_tanh${TAG}_b0.pt
  python3 ch4.py evalonly $COM --phis tanh --res_effect ${EFF[tanh]} --block 0 --maxasr_only --out $OUT --tag ${TAG}_b0 > logs/maxasr_tanh${TAG}_b0.log 2>&1 || exit 1
else
  python3 ch4.py main $COM --phis tanh --res_effect ${EFF[tanh]} --block 0 --train_only --out $OUT --tag ${TAG}_b0 > logs/main_tanh${TAG}_b0.log 2>&1 || exit 1
fi
k=0
while true; do
  python3 ch4_select.py select --phi tanh --tag $TAG --blocks $(blocks $k) --rule minded --n $N --out $OUT > logs/select_tanh${TAG}.log
  complete tanh && break
  k=$((k + 1)); [ $k -gt $MAXB ] && { echo "=== tanh: fewer than $N seeds after $((MAXB + 1)) blocks"; exit 1; }
  echo "=== tanh block $k start $(ts)"
  python3 ch4.py main $COM --phis tanh --res_effect ${EFF[tanh]} --block $k --train_only --out $OUT --tag ${TAG}_b$k > logs/main_tanh${TAG}_b$k.log 2>&1 || exit 1
done
T=$(python3 -c "import json; print(json.load(open('$OUT/select_tanh$TAG.json'))['T'])")
echo "=== tanh T = $T $(ts)"
for kk in $(python3 -c "import json; print(' '.join(sorted({str(b) for b, _ in json.load(open('$OUT/select_tanh$TAG.json'))['accepted']})))"); do
  python3 ch4.py evalonly $COM --phis tanh --res_effect ${EFF[tanh]} --block $kk --base $T --out $OUT --tag ${TAG}_b$kk > logs/eval_tanh${TAG}_b$kk.log 2>&1 || exit 1
done
python3 ch4_select.py assemble --phi tanh --tag $TAG --out $OUT > logs/assemble_tanh${TAG}.log || exit 1
echo "=== tanh done $(ts)"
