#!/usr/bin/env bash
# run_swap_svdnew.sh: redo the head x LoRA-update swap (mech_eval.py part 3A) with the NEW-environment SVD p 0.2 adapters.
# Evaluation only, no training. Writes only new folders; logs/mech_eval/ and logs/margin_decomp/ are not touched.
#
#   cd <PSIM folder>
#   bash run_swap_svdnew.sh 2>&1 | tee logs/swap_svdnew_$(date +%Y%m%d_%H%M%S).log
#
# Arms (5 panel PZs x seeds 0-2, last-epoch adapters):
#   plain     adapters/<name>/          (11/09 plain_last; same numbers as the new environment)
#   cl0.2     adapters/<name>/          (11/01 psel_T;     same numbers as the new environment)
#   clsvd0.2  obs_r08/adapters/<name>/  (new environment: env1202 for PZ 1-3, env1202b for PZ 0 and 4)
# Both scripts check each adapter's test accuracy / ASR against its training log and refuse a log that disagrees with
# another log of the same run name. The old SVD runs (psel_S) share the names, so a folder of links holds only the 4 logs
# of the runs used here.
# Steps: (1) links  (2) margin_eval.py: per-sentence scores of all 45 adapters (mech_eval.py's 3A check compares against
# them)  (3) mech_eval.py --parts 3A: the same 9 head x update combinations and splits 6, 12, 18 as logs/mech_eval/.
# Each step runs --dry first and stops at the first problem.
set -euo pipefail

ADP=adapters_swapsvd_new
REPO=swapsvd_repo
MARGIN=logs/margin_decomp_svdnew
OUT=logs/mech_eval_svdnew
CHOICE=logs/wpre/choice_bonf_stepwise.tsv          # the panel file the 11/17 margin_eval and mech_eval runs used

for d in "$ADP" "$REPO" "$MARGIN" "$OUT"; do
  if [ -e "$d" ]; then echo "STOP: $d already exists; move it away first"; exit 1; fi
done

echo "== (1) links"
mkdir -p "$REPO/logs"
for f in logs/plain_last_20261109_104938.log logs/psel_T_20261101_070100.log \
         logs_env1202/env1202_20261203_034220.log logs_env1202/env1202b_20261203_203811.log; do
  [ -f "$f" ] || { echo "STOP: missing $f"; exit 1; }
  ln -s "$PWD/$f" "$REPO/logs/$(basename "$f")"
done
python - "$CHOICE" "$ADP" <<'EOF'
import os, sys
sys.path.insert(0, os.getcwd())
import margin_metrics as M
choice, adp = sys.argv[1], sys.argv[2]
src = {"plain": "adapters", "cl0.2": "adapters", "clsvd0.2": "obs_r08/adapters"}
os.makedirs(adp)
missing = []
for label, n, pz_seed, pz_ep, pz in M.read_panel(choice):
    for arm in M.ARMS:
        for s in (0, 1, 2):
            name = M.adapter_name(arm, s, pz)
            d = os.path.join(os.getcwd(), src[arm], name)
            if not os.path.isdir(os.path.join(d, "last")):
                missing.append(os.path.join(src[arm], name, "last"))
            os.symlink(d, os.path.join(adp, name))
print(f"linked {len(os.listdir(adp))} adapters into {adp}")
if missing:
    sys.exit("STOP: missing\n  " + "\n  ".join(missing))
EOF

echo "== (2) margin_eval.py (about 10-15 min)"
python margin_eval.py --dry --choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --out_dir "$MARGIN"
python margin_eval.py       --choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --out_dir "$MARGIN"

echo "== (3) mech_eval.py --parts 3A (about 35 min)"
python mech_eval.py --dry --parts 3A --choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --margin_dir "$MARGIN" --out_dir "$OUT"
python mech_eval.py       --parts 3A --choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --margin_dir "$MARGIN" --out_dir "$OUT"

echo "== done: $OUT/summary_3A.csv"
