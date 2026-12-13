#!/bin/bash
# run_orth_uncut.sh (2026-12-13) — Tr on the full (uncut) W_pre of the 5 panel PZs, fine-tune seeds 0-2.
# Runs with the current variant_finetune.py (f058664); no code change needed.
# Same base command as Ch 5 / run_freeze.sh:  --pz_path <PZ> --seed <s> --lr 2e-4 --use_spectral_rescaling
# Arms (ARMS chooses which ones this queue runs):
#   pen10   our Eq. 10 penalty, k = 32, lambda 10   (--use_orthogonal_penalty --svd_k 32 --tr_lambda 10)  -> lora_tr10_k32_pt_...
#   proj    Eq. 9 exact projection, k = 32           (--tr_proj --svd_k 32)                               -> lora_trproj_k32_pt_...
#   pen1    our Eq. 10 penalty, k = 32, lambda 1    (extra, only if time allows)                         -> lora_tr1_k32_pt_...
# Order: seed outer, then arm, then PZ, so if it stops early every arm has the same number of seeds.
# Examples (two queues on one card, as run_freeze.sh):
#   QUEUE=A ARMS="pen10" nohup bash run_orth_uncut.sh > /dev/null 2>&1 &
#   QUEUE=B ARMS="proj"  nohup bash run_orth_uncut.sh > /dev/null 2>&1 &
# DRY=1 prints what would run.
NAME="orthuncut${QUEUE:+_$QUEUE}"; source ./v2_common.sh
CHOICE="${CHOICE:-logs/wpre/choice_bonf_stepwise.tsv}"
[ -f "$CHOICE" ] || { echo "$CHOICE missing" | tee -a "$LOGFILE"; exit 1; }
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-pen10 proj}"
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
        pen10) run variant_finetune.py "orthuncut $label ft$fs tr10 k32 lr2e-4" "${base[@]}" --use_orthogonal_penalty --svd_k 32 --tr_lambda 10 ;;
        proj)  run variant_finetune.py "orthuncut $label ft$fs trproj k32 lr2e-4" "${base[@]}" --tr_proj --svd_k 32 ;;
        pen1)  run variant_finetune.py "orthuncut $label ft$fs tr1 k32 lr2e-4" "${base[@]}" --use_orthogonal_penalty --svd_k 32 --tr_lambda 1 ;;
        *) echo "unknown arm $arm" | tee -a "$LOGFILE"; exit 1 ;;
      esac
    done
  done
done
[ "${DRY:-0}" = 1 ] || finish
