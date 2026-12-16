#!/bin/bash
# exp_fixed_r08/run_batch6.sh (2026-12-16) — two pending items, in this order:
#   1. clean      clean PZ (no backdoor), SVD-direction W_pre dropout p 0.2, seed 2 (the 11/09 run stopped at epoch 15)   1 run
#   2. trpen      truncated W_pre,K (whiten, eta 0.8) + SVD dropout p 0.2 + penalty lambda_orth 10 (our form, k = rank of
#                 each W_pre,K module) — the one "not tested" cell of the Ch 7 comparison table                      15 runs
# Arguments copy the runs they are compared with: clean = psel_CF2 (11/09) + nothing else; trpen = the new-environment
# "wh0.8 p0.2 clsvd" runs (psel_R08 / env1202b) + "--use_orthogonal_penalty --tr_lambda 10 --svd_k_auto" as in "wh0.8 p0 tr lam10 kauto".
# Pinned to the card all new-environment comparison runs used (GPU-4a14); override with GPU_UUID=... if you decide to.
# Log and done file in logs_env1202/ (NAME env1202e). Time: about 15 min + 15 x ~13 min = about 3.5 h, not counting waits.
#   DRY=1 bash exp_fixed_r08/run_batch6.sh                 # prints the 16 runs, trains nothing
#   ARMS=trpen DRY=1 bash exp_fixed_r08/run_batch6.sh      # one arm only (clean, trpen)
# Stop: pkill -f queue_1216.sh; pkill -f run_batch6.sh; then touch logs/STOP_env1202e
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
CLEAN_PZ=old_models_v1/clean_roberta_large_imdb/pytorch_model.bin
[ -f "$CHOICE" ] || { echo "$CHOICE missing"; exit 1; }
NAME=env1202e; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
ARMS="${ARMS:-clean trpen}"
for a in $ARMS; do
  case $a in
    clean)
      [ -f "$CLEAN_PZ" ] || [ "${DRY:-0}" = 1 ] || { echo "$CLEAN_PZ missing" | tee -a "$LOGFILE"; exit 1; }
      run variant_finetune.py "env1202e clean_n0_s0_ep0 orig p0.2 ft2 clsvd lr2e-4" \
        --pz_path "$CLEAN_PZ" --seed 2 --lr 2e-4 --use_spectral_rescaling --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd ;;
    trpen)
      for fs in 0 1 2; do                     # seed outer, so a stop leaves whole seeds
        while IFS=$'\t' read -r label r json pz; do
          [ "$label" = label ] && continue
          if [ "${DRY:-0}" != 1 ]; then
            [ -f "$pz" ] || { echo "PZ for $label missing ($pz), skipping" | tee -a "$LOGFILE"; continue; }
            wj="pz_wpre/$(basename "$json")"
            [ -f "$wj" ] || { echo "W_pre,K for $label missing ($wj), skipping" | tee -a "$LOGFILE"; continue; }
          fi
          run variant_finetune.py "env1202e $label wh0.8 p0.2 ft$fs clsvd+tr lam10 kauto lr2e-4" \
            --pz_path "$pz" --wpre_file "pz_wpre/$(basename "$json")" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}" \
            --use_orthogonal_penalty --tr_lambda 10 --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
        done < "$CHOICE"
      done ;;
    *) echo "unknown arm $a (clean, trpen)" | tee -a "$LOGFILE"; exit 1 ;;
  esac
done
[ "${DRY:-0}" = 1 ] || finish
