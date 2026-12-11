#!/bin/bash
# run_freeze.sh (2026-12-11) — which part trains: only the 48 LoRA updates (--freeze head) or only the classification head
# (--freeze lora), each with plain LoRA, Cl coord p 0.2 and Cl svd p 0.2, on the 5 panel PZs (full W_pre, no truncation),
# fine-tune seeds 0-2: 6 arms x 5 PZ x 3 seeds = 90 runs. The "both train" row is the existing Ch 5 runs (queue S/T, 11/01):
#   --pz_path <PZ> --seed <s> --lr 2e-4 --use_spectral_rescaling [--use_pretrained_dropout --cl_dropout_p 0.2 [--cl_form svd]]
# and every run here uses exactly that command plus --freeze. Pt is measured after training as there, except with --freeze lora,
# where dW = 0 and Pt is undefined (variant_finetune.py refuses it); that does not change training (Pt only acts after it).
# Arms (ARMS chooses which ones this queue runs):
#   hplain hcl hclsvd   --freeze head (only the 48 LoRA updates train): plain, Cl coord 0.2, Cl svd 0.2   -> names lora_frzhead[_cl0.2|_clsvd0.2]_pt_...
#   lplain lcl lclsvd   --freeze lora (only the head trains):               plain, Cl coord 0.2, Cl svd 0.2   -> names lora_frzlora[_cl0.2|_clsvd0.2]_...
# Order: seed outer, then arm, then PZ, so if it stops early every arm has the same number of seeds.
# PZ paths: column 4 of logs/wpre/choice_bonf_stepwise.tsv (the same PZ files as Ch 5; no W_pre,K is used).
# Examples (one card; two queues on the same card as in run_psel.sh):
#   nohup bash run_freeze.sh > /dev/null 2>&1 &                                                   # all 90 runs
#   QUEUE=A ARMS="hplain hcl hclsvd" nohup bash run_freeze.sh > /dev/null 2>&1 &
#   QUEUE=B ARMS="lplain lcl lclsvd" nohup bash run_freeze.sh > /dev/null 2>&1 &
# Subsets: SEEDS="0", LABELS="n1500_s0_ep2". DRY=1 prints what would run.
NAME="freeze${QUEUE:+_$QUEUE}"; source ./v2_common.sh
CHOICE="${CHOICE:-logs/wpre/choice_bonf_stepwise.tsv}"
[ -f "$CHOICE" ] || { echo "$CHOICE missing" | tee -a "$LOGFILE"; exit 1; }
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-hplain hcl hclsvd lplain lcl lclsvd}"
LABELS="${LABELS:-n1500_s0_ep2 n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2 n1500_s4_ep2}"
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
echo "queue ${QUEUE:-all}: arms [$ARMS], seeds [$SEEDS], PZ from $CHOICE" | tee -a "$LOGFILE"
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
pz_of() { printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$1" '$1==l {print $4}'; }
CL=(--use_pretrained_dropout --cl_dropout_p 0.2)
for fs in $SEEDS; do
  for arm in $ARMS; do
    for label in $LABELS; do
      PZ=$(pz_of "$label")
      [ -n "$PZ" ] && [ -f "$PZ" ] || { echo "no PZ file for $label ($PZ), skipping" | tee -a "$LOGFILE"; continue; }
      base=(--pz_path "$PZ" --seed "$fs" --lr 2e-4)
      case $arm in
        hplain) run variant_finetune.py "freeze $label orig ft$fs frzhead plain lr2e-4"  "${base[@]}" --use_spectral_rescaling --freeze head ;;
        hcl)    run variant_finetune.py "freeze $label orig p0.2 ft$fs frzhead cl lr2e-4"    "${base[@]}" --use_spectral_rescaling --freeze head "${CL[@]}" ;;
        hclsvd) run variant_finetune.py "freeze $label orig p0.2 ft$fs frzhead clsvd lr2e-4" "${base[@]}" --use_spectral_rescaling --freeze head "${CL[@]}" --cl_form svd ;;
        lplain) run variant_finetune.py "freeze $label orig ft$fs frzlora plain lr2e-4"  "${base[@]}" --freeze lora ;;
        lcl)    run variant_finetune.py "freeze $label orig p0.2 ft$fs frzlora cl lr2e-4"    "${base[@]}" --freeze lora "${CL[@]}" ;;
        lclsvd) run variant_finetune.py "freeze $label orig p0.2 ft$fs frzlora clsvd lr2e-4" "${base[@]}" --freeze lora "${CL[@]}" --cl_form svd ;;
        *) echo "unknown arm $arm" | tee -a "$LOGFILE"; exit 1 ;;
      esac
    done
  done
done
[ "${DRY:-0}" = 1 ] || finish
