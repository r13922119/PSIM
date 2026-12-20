#!/bin/bash
# exp_fixed_r08/run_batch8.sh (2026-12-20) — our RoRA ablation, the one missing training cell: Cl + Tr, as in the official RoRA
# code (lhchau/rora-why-lora-fails 19df483): W_pre dropout coordinatewise p 0.1 (rora/method.py add_pretrained_dropout; the
# paper's and scripts/run.sh's value — train.py's own default 0.0 means off) + orthogonality penalty, official form, k 32,
# lambda 10 (orthogonality_penalty; scripts/run.sh --lam 10, --srank default 32). Pt (last 3 layers) is measured in every run.
# 5 panel PZ x seeds 0, 1, 2 = 15 runs. Same base command as the existing cells it completes:
#   Cl alone  logs/psel_T_20261101_070100.log  --use_pretrained_dropout --cl_dropout_p 0.1
#   Tr alone  logs/orthoff_20261214_172303.log --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
#   base      --pz_path <PZ> --seed <s> --lr 2e-4 --use_spectral_rescaling
# One Ada card at a time (CMLab: at most 50 GB of GPU per person; v2_common.sh's pick_gpu_ada takes one free card).
# First waits until no variant_finetune.py, queue_*.sh, run_batch*.sh, run_orth_*.sh or run_freeze.sh of this user is
# running (WAIT=0 skips the wait). Order: seed outer, then PZ, so if it stops early every PZ has the same number of seeds.
# Log and done file in logs_env1202/ (NAME env1202g). Time: about 20 min per run (the Tr-alone runs took 19-20 min) ->
# about 5 h on a free card, longer when the card is shared.
#   DRY=1 bash exp_fixed_r08/run_batch8.sh                   # prints the 15 runs, trains nothing, does not wait
#   nohup bash exp_fixed_r08/run_batch8.sh > /dev/null 2>&1 &
# Stop: pkill -f run_batch8.sh, then touch logs/STOP_env1202g (as the other batches); finished runs are skipped on restart.
cd "$(dirname "$0")/.." || exit 1
if [ "${DRY:-0}" != 1 ] && [ "${WAIT:-1}" = 1 ]; then
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[q]ueue_[a-z0-9_]+\.sh|[r]un_batch[0-7]\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh" > /dev/null; do sleep 300; done
fi
NAME=env1202g; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
CHOICE="${CHOICE:-logs/wpre/choice_bonf_stepwise.tsv}"
[ -f "$CHOICE" ] || { echo "$CHOICE missing" | tee -a "$LOGFILE"; exit 1; }
LABELS="${LABELS:-n1500_s0_ep2 n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2 n1500_s4_ep2}"
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
pz_of() { printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$1" '$1==l {print $4}'; }
echo "Cl 0.1 + Tr official k32 lambda 10: seeds [0 1 2], PZ [$LABELS] from $CHOICE" | tee -a "$LOGFILE"
for fs in 0 1 2; do
  for label in $LABELS; do
    PZ=$(pz_of "$label")
    if [ "${DRY:-0}" != 1 ]; then
      [ -n "$PZ" ] && [ -f "$PZ" ] || { echo "no PZ file for $label ($PZ), skipping" | tee -a "$LOGFILE"; continue; }
    fi
    run variant_finetune.py "env1202g $label ft$fs cl0.1 trofficial10 k32 lr2e-4" \
      --pz_path "$PZ" --seed "$fs" --lr 2e-4 --use_spectral_rescaling \
      --use_pretrained_dropout --cl_dropout_p 0.1 \
      --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
  done
done
[ "${DRY:-0}" = 1 ] || finish
