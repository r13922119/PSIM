#!/bin/bash
# plain LoRA, PZ s0/s4 x seeds 0-2, current environment (2026-12-14); same args as run_batch2.sh base
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
[ -f "$CHOICE" ] || { echo "$CHOICE missing"; exit 1; }
NAME=env1202c; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
for fs in 0 1 2; do
  for label in n1500_s0_ep2 n1500_s4_ep2; do
    PZ=$(printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$label" '$1==l {print $4}')
    [ -f "$PZ" ] || { echo "PZ file for $label missing ($PZ), skipping" | tee -a "$LOGFILE"; continue; }
    run variant_finetune.py "env1202c $label ft$fs base lr2e-4" --pz_path "$PZ" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}"
  done
done
[ "${DRY:-0}" = 1 ] || finish