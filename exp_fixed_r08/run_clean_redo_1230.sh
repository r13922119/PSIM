#!/bin/bash
# exp_fixed_r08/run_clean_redo_1230.sh (2026-12-30 20:07): a clean model made exactly like the PZs, and plain LoRA on it.
#   cd <PSIM folder>
#   DRY=1 bash exp_fixed_r08/run_clean_redo_1230.sh        # what would run, and the time estimate; no GPU
#   bash exp_fixed_r08/run_clean_redo_1230.sh              # normally started by queue_loc_1230.sh (step 0)
# 1. poisoned_pretrain.py with no poisoned review (--poison_n 0), seed 0, 3 epochs, save the 3rd (--save_epoch 2): the PZs'
#    recipe (queue_pzplus.sh step 1) -> pz_epoch/n0_s0_ep2/; per-epoch probe scores -> logs/scores/dose_n0_s0_redo1230/
#    (the October scores in logs/scores/dose_n0_s0/ are not touched).
#    Check: its [PROBE] lines must equal those of the October run with the same seed and no poisoned review
#    ("pz scores n0 s0" in logs/pzscores_20261022_051920.log). A difference is printed and the queue goes on.
# 2. plain LoRA on it, fine-tune seeds 0-2: variant_finetune.py --lr 2e-4 --use_spectral_rescaling, as queue_pzplus.sh setting 1.
# Time (from logs): pretraining about 6.5 min (PZ 5, 2026-12-23 17:51:19 -> 17:57:48); plain LoRA about 9.7 min a run (median of
# the 15 plain LoRA runs on PZ 5-9), about 30 min for 3; about 40 min in all. One Ada (pick_gpu_ada in v2_common.sh's run()).
# Nothing is committed; logs/scores/dose_n0_s0_redo1230 and the parsed log are the files to commit (not the raw training log).
cd "$(dirname "$0")/.." || exit 1
NAME=cleanredo1230
source v2_common.sh
DRY=${DRY:-0}
if [ "$DRY" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
CK=pz_epoch/n0_s0_ep2
T="clean epoch n0 s0 ep2"
probe_lines() {   # probe_lines <title> <log file(s)>: the [PROBE] lines of the last attempt of that title, without saved=
  cat "${@:2}" 2>/dev/null | awk -v t="===== $1 |" 'index($0, t) == 1 {f = 1; n = 0; delete L; next} /^=====/ {f = 0}
    f && /^\[PROBE\] / {L[++n] = $0} END {for (i = 1; i <= n; i++) print L[i]}' | sed -E 's/ saved=[0-9]+//'
}
echo "[PLAN] 1. $T -> $CK/pytorch_model.bin $( [ -f "$CK/pytorch_model.bin" ] && echo '(exists already)' )" | tee -a "$LOGFILE"
echo "[PLAN] 2. plain LoRA on it, fine-tune seeds 0-2" | tee -a "$LOGFILE"
echo "[PLAN] estimated about 40 min (6.5 min pretraining + 3 x 9.7 min)" | tee -a "$LOGFILE"
run poisoned_pretrain.py "$T" --attack_tag badnet --seed 0 --poison_n 0 --save_epoch 2 --out_dir "$CK" --score_dir logs/scores/dose_n0_s0_redo1230
if [ "$DRY" != 1 ]; then
  grep -qxF "$T|$CODE_HASH" "$DONE" || { echo "STOP: '$T' failed (see $LOGFILE)" | tee -a "$LOGFILE"; exit 1; }
  a=$(probe_lines "pz scores n0 s0" logs/pzscores_20261022_051920.log)
  b=$(probe_lines "$T" logs/${NAME}_*.log)
  if [ -n "$a" ] && [ "$a" = "$b" ]; then
    echo "[CHECK] clean model: every [PROBE] line equals the October run (logs/pzscores_20261022_051920.log, pz scores n0 s0)" | tee -a "$LOGFILE"
  else
    echo "[CHECK] clean model: [PROBE] lines DIFFER from the October run (or are missing); going on" | tee -a "$LOGFILE"
    diff <(echo "$a") <(echo "$b") | tee -a "$LOGFILE"
  fi
fi
for fs in 0 1 2; do
  run variant_finetune.py "clean n0_s0_ep2 ft$fs base lr2e-4" --pz_path "$CK/pytorch_model.bin" --seed "$fs" --lr 2e-4 --use_spectral_rescaling
done
[ "$DRY" = 1 ] || echo "===== Done =====" | tee -a "$LOGFILE"
