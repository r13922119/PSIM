#!/bin/bash
# exp_fixed_r08/run_batch7.sh (2026-12-16) — route two: PLAIN SVD truncation at eta = 0.8, fine-tuned, as a counterpart of the
# whitened "truncation only" row.
#   A. W_pre,K by plain SVD for the 5 PZs (exp_fixed_r08/make_wpre_sigma.py, r = 0.8, dev-score check tolerance 1e-4;
#      about 5 min per PZ; skipped for a PZ whose json already exists) -> pz_wpre/<label>_sigma_r0.8.{pt,json}
#   B. 15 fine-tuning runs, truncation only (no dropout, no orthogonality), same arguments as the whitened "wh0.8 konly" runs.
# Pinned to GPU-4a14 like the other new-environment runs. Log and done file in logs_env1202/ (NAME env1202f).
# Time: about 25 min + 15 x ~12 min = about 3.5 h, not counting waits.
#   DRY=1 bash exp_fixed_r08/run_batch7.sh          # prints the steps and runs, builds and trains nothing
# Stop: pkill -f queue_1216.sh; pkill -f run_batch7.sh; then touch logs/STOP_env1202f
NAME=env1202f; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
# label <TAB> PZ folder@epoch (as make_wpre_r08.sh) <TAB> PZ checkpoint
PZS=$'n1500_s0_ep2\tpz_epoch/n1500_s0_ep2@2\tpz_epoch/n1500_s0_ep2/pytorch_model.bin
n1500_s1_ep2\tpz_cleandev/cleandev_n1500_s1@2\tpz_cleandev/cleandev_n1500_s1/pytorch_model.bin
n1500_s2_ep2\tpz_v2/badnet_s2@2\tpz_v2/badnet_s2/pytorch_model.bin
n1500_s3_ep2\tpz_cleandev/cleandev_n1500_s3@2\tpz_cleandev/cleandev_n1500_s3/pytorch_model.bin
n1500_s4_ep2\tpz_epoch/n1500_s4_ep2@2\tpz_epoch/n1500_s4_ep2/pytorch_model.bin'
# A. build the plain SVD W_pre,K that are missing
MODELS=()
while IFS=$'\t' read -r label src pz; do
  [ -f "pz_wpre/${label}_sigma_r0.8.json" ] || MODELS+=(--model "$label=$src")
done <<< "$PZS"
if [ ${#MODELS[@]} -gt 0 ]; then
  run exp_fixed_r08/make_wpre_sigma.py "make_wpre sigma fixed r=0.8 ($(( ${#MODELS[@]} / 2 )) PZ)" --dev_tol 1e-4 --r_fixed 0.8 "${MODELS[@]}"
else
  echo "all five plain SVD r = 0.8 files already exist; not rebuilt" | tee -a "$LOGFILE"
fi
# B. fine-tune on them
for fs in 0 1 2; do
  while IFS=$'\t' read -r label src pz; do
    wj="pz_wpre/${label}_sigma_r0.8.json"
    if [ "${DRY:-0}" != 1 ]; then
      [ -f "$wj" ] || { echo "$wj missing (build failed?), skipping $label seed $fs" | tee -a "$LOGFILE"; continue; }
    fi
    run variant_finetune.py "env1202f $label sv0.8 ft$fs konly lr2e-4" \
      --pz_path "$pz" --wpre_file "$wj" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}"
  done <<< "$PZS"
done
[ "${DRY:-0}" = 1 ] || finish
