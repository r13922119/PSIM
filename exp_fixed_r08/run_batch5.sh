#!/bin/bash
# exp_fixed_r08/run_batch5.sh (2026-12-14) — fill in the same-p comparison of the two W_pre dropout forms (untruncated W_pre).
# Existing p grids: coordinatewise 0.05 0.1 0.15 0.2 0.3; SVD directions 0.1 0.2 0.3 0.4 0.5 (shared: 0.1 0.2 0.3).
# Arms (ARMS chooses; default "svd015"):
#   svd015   SVD directions p 0.15                       15 runs (5 PZ x seeds 0-2)
#   p025     coordinatewise p 0.25 and SVD p 0.25        30 runs (only if you decide p 0.25 is needed)
# Same arguments as run_batch2.sh's cl / clsvd arms (lr 2e-4, Pt measured after, adapters of every epoch to obs_r08/),
# pinned to the same card as every other new-environment run (GPU-4a14), log and done file in logs_env1202/.
# Time (median duration of the new-environment untruncated runs: coord 10.5 min, SVD 13.2 min), not counting waits for the card:
#   svd015 about 3.3 h; p025 about 6 h more.
# Usually started through exp_fixed_r08/queue_p_fill.sh (waits for the current queues). By hand, from the PSIM folder:
#   DRY=1 bash exp_fixed_r08/run_batch5.sh                      # prints the runs, trains nothing
#   ARMS="svd015 p025" DRY=1 bash exp_fixed_r08/run_batch5.sh
# Stop: pkill -f queue_p_fill.sh; pkill -f run_batch5.sh; then touch logs/STOP_env1202d (checked before every run and retry).
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
[ -f "$CHOICE" ] || { echo "$CHOICE missing"; exit 1; }
NAME=env1202d; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
ARMS="${ARMS:-svd015}"
JOBS=()                                   # "form p" pairs, in the order they run within a seed
for a in $ARMS; do
  case $a in
    svd015) JOBS+=("svd 0.15") ;;
    p025)   JOBS+=("coord 0.25" "svd 0.25") ;;
    *) echo "unknown arm $a" | tee -a "$LOGFILE"; exit 1 ;;
  esac
done
mapfile -t ROWS < <(tail -n +2 "$CHOICE")
for fs in 0 1 2; do                       # seed outer, so a stop leaves whole seeds
  for job in "${JOBS[@]}"; do
    read -r form P <<< "$job"
    for label in n1500_s0_ep2 n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2 n1500_s4_ep2; do
      PZ=$(printf '%s\n' "${ROWS[@]}" | awk -F'\t' -v l="$label" '$1==l {print $4}')
      [ -f "$PZ" ] || { echo "PZ file for $label missing ($PZ), skipping" | tee -a "$LOGFILE"; continue; }
      orig=(--pz_path "$PZ" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}")
      if [ "$form" = svd ]; then
        run variant_finetune.py "env1202d $label orig p$P ft$fs clsvd lr2e-4" "${orig[@]}" --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd
      else
        run variant_finetune.py "env1202d $label orig p$P ft$fs cl lr2e-4" "${orig[@]}" --use_pretrained_dropout --cl_dropout_p "$P"
      fi
    done
  done
done
[ "${DRY:-0}" = 1 ] || finish
