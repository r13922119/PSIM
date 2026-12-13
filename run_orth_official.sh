#!/bin/bash
# run_orth_official.sh (2026-12-13) — the official RoRA code's orthogonality penalty on the full (uncut) W_pre of the 5 panel PZs,
# fine-tune seeds 0-2: 1 arm x 5 PZ x 3 seeds = 15 runs.
# Penalty (--tr_form official): plain (not squared) Frobenius norms ||A V_k||_F, ||U_k^T B||_F, averaged over the 2L = 96 adapted
# matrices, divided by sqrt(k); k = 32, lambda = 10 — as lhchau/rora-why-lora-fails 19df483, rora/method.py orthogonality_penalty.
# Same base command as Ch 5 / run_freeze.sh / run_orth_uncut.sh:  --pz_path <PZ> --seed <s> --lr 2e-4 --use_spectral_rescaling
# Arms (ARMS chooses which ones this queue runs):
#   off10   official penalty, k = 32, lambda 10   (--use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10) -> lora_trofficial10_k32_pt_...
# Pairs with run_orth_uncut.sh's pen10 (same k = 32 and lambda, our penalty form) and proj (exact constraint, k = 32).
# Order: seed outer, then arm, then PZ, so if it stops early every arm has the same number of seeds.
# Example (one queue):   nohup bash run_orth_official.sh > /dev/null 2>&1 &
# DRY=1 prints what would run.
NAME="orthoff${QUEUE:+_$QUEUE}"; source ./v2_common.sh
CHOICE="${CHOICE:-logs/wpre/choice_bonf_stepwise.tsv}"
[ -f "$CHOICE" ] || { echo "$CHOICE missing" | tee -a "$LOGFILE"; exit 1; }
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-off10}"
LABELS="${LABELS:-n1500_s0_ep2 n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2 n1500_s4_ep2}"
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
echo "queue ${QUEUE:-all}: arms [$ARMS], seeds [$SEEDS], PZ from $CHOICE" | tee -a "$LOGFILE"
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
pz_of() { printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$1" '$1==l {print $4}'; }
for fs in $SEEDS; do
  for arm in $ARMS; do
    for label in $LABELS; do
      PZ=$(pz_of "$label")
      [ -n "$PZ" ] && [ -f "$PZ" ] || { echo "no PZ file for $label ($PZ), skipping" | tee -a "$LOGFILE"; continue; }
      base=(--pz_path "$PZ" --seed "$fs" --lr 2e-4 --use_spectral_rescaling)
      case $arm in
        off10) run variant_finetune.py "orthoff $label ft$fs trofficial10 k32 lr2e-4" "${base[@]}" --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10 ;;
        *) echo "unknown arm $arm" | tee -a "$LOGFILE"; exit 1 ;;
      esac
    done
  done
done
[ "${DRY:-0}" = 1 ] || finish
