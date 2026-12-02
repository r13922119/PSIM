#!/bin/bash
# exp_fixed_r08/run_batch1.sh — first batch of the fixed r = 0.8 truncation panel (r fixed and p = 0.2 decided 2026-12-02).
#   Step 1  version check: PZ s0, seed 0, truncation only, current variant_finetune.py. The existing s0/s4 runs of the
#           non-projection arms were made with code=764abc3d; exp_fixed_r08/compare_version.py then says IDENTICAL or DIFFERENT.
#   Step 2  63 runs on PZ s1, s2, s3 x seeds 0-2 x 7 arms: truncation only, + penalty (lambda 10, kauto), + exact projection,
#           + coordinatewise W_pre dropout p 0.2 (with and without projection), + SVD-direction W_pre dropout p 0.2 (with and
#           without projection).
# Every run also saves the adapter at the end of EVERY epoch (variant_finetune.py --obs_log ... --obs_save_every 1):
#   adapters go to $OBS_DIR/adapters/<experiment name>/{ep00..ep19, last, best-dev files} instead of adapters/<name>/, so nothing
#   under adapters/ is touched. --obs_every 1000000 keeps the observer's per-step logging to the last step of each epoch, so the
#   run is not slowed much (the 11/02 run with logging every 5 steps took 143 min instead of 18). The observer works under
#   isolated_rng: the 11/02 rerun with it reproduced every epoch's dev, test and ASR of the original run bit for bit.
#   About 8 MB per saved adapter -> about 11 GB for the 64 runs.
# Same titles and arguments as run_psel3.sh (so a run counts as done if any logs/done_psel*.txt has it with the same code hash),
# but this file runs its own queue so that the extra arguments and the GPU pin need no change to files in the repo root.
# GPU: pinned to GPU-4a143158... (cml30 index 6), the card of the kdiag scores, the 10/29 W_pre,K files and the 11/02 rerun.
# Needs logs/wpre/choice_fixed_r0.8.tsv and pz_wpre/ (exp_fixed_r08/make_wpre_r08.sh first). Run from the PSIM folder:
#   cd /project/dsp/r13922119/PSIM
#   DRY=1 bash exp_fixed_r08/run_batch1.sh                       # prints the 64 runs, trains nothing
#   nohup bash exp_fixed_r08/run_batch1.sh > /dev/null 2>&1 &
# Stop: pkill -f run_batch1.sh; pkill -f variant_finetune.py   (a cut-off run is not marked done). Start again: the same command.
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
[ -f "$CHOICE" ] || { echo "$CHOICE missing: run exp_fixed_r08/make_wpre_r08.sh first"; exit 1; }
NAME=psel_R08; source ./v2_common.sh
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
run() {   # as in run_psel3.sh: a run counts as done if ANY logs/done_psel*.txt has it (same title and code hash)
  local script="$1" title="$2"; shift 2
  local key="$title|$CODE_HASH"
  if cat logs/done_psel*.txt 2>/dev/null | grep -qxF "$key"; then echo "skip (done): $title" | tee -a "$LOGFILE"; return 0; fi
  export CUDA_VISIBLE_DEVICES="$(pick_gpu_ada)"
  echo "===== $title | GPU=$CUDA_VISIBLE_DEVICES | code=$CODE_HASH | git=$GIT | $* =====" | tee -a "$LOGFILE"
  python "$script" "$@" 2>&1 | tee -a "$LOGFILE"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "$key" >> "$DONE"; else echo "FAILED: $title" | tee -a "$LOGFILE"; fi
}
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
cat "$CHOICE" | tee -a "$LOGFILE"
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
LAM=10; P=0.2
one_run() {   # one_run <arm> <seed> <label>
  local arm="$1" fs="$2" label="$3" row r J PZ
  row=$(printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$label" '$1==l')
  [ -n "$row" ] || { echo "no W_pre,K for $label in $CHOICE, skipping" | tee -a "$LOGFILE"; return 0; }
  r=$(echo "$row" | cut -f2); J=$(echo "$row" | cut -f3); PZ=$(echo "$row" | cut -f4)
  [ -f "$J" ] || { echo "$J missing, skipping $label" | tee -a "$LOGFILE"; return 0; }
  local base=(--pz_path "$PZ" --wpre_file "$J" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}")
  local tr=(--use_orthogonal_penalty --tr_lambda "$LAM" --svd_k_auto)
  local trp=(--tr_proj --svd_k_auto)
  case $arm in
    konly)  run variant_finetune.py "psel $label wh$r ft$fs konly lr2e-4" "${base[@]}" ;;
    tr)     run variant_finetune.py "psel $label wh$r p0 ft$fs tr lam$LAM kauto lr2e-4" "${base[@]}" "${tr[@]}" ;;
    trp)    run variant_finetune.py "psel $label wh$r p0 ft$fs trproj kauto lr2e-4" "${base[@]}" "${trp[@]}" ;;
    cl)     run variant_finetune.py "psel $label wh$r p$P ft$fs cl lr2e-4" "${base[@]}" --use_pretrained_dropout --cl_dropout_p "$P" ;;
    clp)    run variant_finetune.py "psel $label wh$r p$P ft$fs cl+trproj kauto lr2e-4" "${base[@]}" "${trp[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" ;;
    clsvd)  run variant_finetune.py "psel $label wh$r p$P ft$fs clsvd lr2e-4" "${base[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
    clsvdp) run variant_finetune.py "psel $label wh$r p$P ft$fs clsvd+trproj kauto lr2e-4" "${base[@]}" "${trp[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
  esac
}
one_run konly 0 n1500_s0_ep2                                   # step 1: version check
for fs in 0 1 2; do                                            # step 2: seed outer, so a stop leaves whole seeds
  for arm in konly tr trp cl clp clsvd clsvdp; do
    for label in n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2; do one_run "$arm" "$fs" "$label"; done
  done
done
[ "${DRY:-0}" = 1 ] || finish
