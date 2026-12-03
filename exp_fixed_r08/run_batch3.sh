#!/bin/bash
# batch3: r = 0.8 truncation + SVD-direction W_pre dropout for PZ s0 and s4, rerun in the new environment.
# Why: the SVD dropout basis is computed on CPU (variant_finetune.py line 378, before model.to(device) at line 438),
# and CPU SVD changed with the 11/25 environment change, so old-environment SVD runs are not reproduced
# (batch2: untruncated clsvd p0.2 differs from epoch 0; non-SVD arms are bitwise identical).
# s1-s3 of these two arms come from batch1 (new environment); after this, both lines are single-environment.
# s0/s4 use the same W_pre,K files as their other truncation arms (choice_fixed_r0.8.tsv rows, unchanged).
# Also the untruncated SVD p0.2 for s0/s4 (same arguments as batch2's clsvd), so that every truncated-vs-untruncated SVD pair
# comes from one environment and the untruncated SVD line exists in the new environment for all 5 PZ (s1-s3 from batch2).
# 18 runs: s0, s4 x seeds 0-2 x {orig clsvd, wh0.8 clsvd, wh0.8 clsvd+trproj} at p = 0.2. Logs go to logs_env1202/ (names collide with logs/).
# Run from /project/dsp/r13922119/PSIM, one GPU:  bash exp_fixed_r08/run_batch3.sh   (DRY=1 to print only)
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
[ -f "$CHOICE" ] || { echo "$CHOICE missing"; exit 1; }
NAME=env1202b; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
P=0.2
one_run() {   # one_run <arm> <seed> <label>
  local arm="$1" fs="$2" label="$3" row r J PZ
  row=$(printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$label" '$1==l')
  [ -n "$row" ] || { echo "no W_pre,K for $label in $CHOICE, skipping" | tee -a "$LOGFILE"; return 0; }
  r=$(echo "$row" | cut -f2); J=$(echo "$row" | cut -f3); PZ=$(echo "$row" | cut -f4)
  [ -f "$J" ] || { echo "$J missing, skipping $label" | tee -a "$LOGFILE"; return 0; }
  local base=(--pz_path "$PZ" --wpre_file "$J" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}")
  local trp=(--tr_proj --svd_k_auto)
  case $arm in
    orig)   run variant_finetune.py "env1202b $label orig p$P ft$fs clsvd lr2e-4" --pz_path "$PZ" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
    clsvd)  run variant_finetune.py "env1202b $label wh$r p$P ft$fs clsvd lr2e-4" "${base[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
    clsvdp) run variant_finetune.py "env1202b $label wh$r p$P ft$fs clsvd+trproj kauto lr2e-4" "${base[@]}" "${trp[@]}" \
              --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
  esac
}
for fs in 0 1 2; do                                            # seed outer, so a stop leaves whole seeds
  for arm in orig clsvd clsvdp; do
    for label in n1500_s0_ep2 n1500_s4_ep2; do one_run "$arm" "$fs" "$label"; done
  done
done
[ "${DRY:-0}" = 1 ] || finish
