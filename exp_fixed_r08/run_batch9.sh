#!/bin/bash
# exp_fixed_r08/run_batch9.sh (2026-12-23) — the "not tested" cell of the Ch 7 comparison table:
#   truncated W_pre,K (whiten, eta 0.8) + coordinatewise W_pre dropout p 0.2 + penalty lambda_orth 10 (our form, k = rank of
#   each W_pre,K module), 5 panel PZ x fine-tune seeds 0-2 = 15 runs.
# Arguments: exactly those of run_batch6.sh's trpen arm (env1202e, "wh0.8 p0.2 clsvd+tr lam10 kauto") without --cl_form svd,
#   so Cl takes its default coordinatewise form, as in the "wh0.8 p0.2 cl" runs (psel_R08, psel_C). Same W_pre,K files
#   (logs/wpre/choice_fixed_r0.8.tsv), penalty form (--tr_form default "ours"), lr 2e-4, 20 epochs and linear schedule (script
#   defaults), Pt measured after training, last-epoch evaluation, per-epoch adapters under obs_r08/ as in run_batch6.sh.
# Card: v2_common.sh's run() and pick_gpu_ada unchanged, for every run: the RTX 6000 Ada with the least memory in use (or the
#   Ada you already hold). OOM handling unchanged: wait RETRY_WAIT (300 s), pick the card again, start the run again from scratch.
#   EXPECTED_GPU is unchanged, so variant_finetune.py's own GPU check still stops any card that is not an Ada.
# Log and done file in logs_env1202/ (NAME env1202h); read them with ft_logs.runs(glob.glob("logs_env1202/*.log")).
# From the PSIM folder:
#   DRY=1 bash exp_fixed_r08/run_batch9.sh                  # prints the 15 runs, trains nothing
#   nohup bash exp_fixed_r08/run_batch9.sh > /dev/null 2>&1 &
# Stop: touch logs/STOP_env1202h (checked before every run and every OOM retry); pkill -f run_batch9.sh stops the queue itself.
cd "$(dirname "$0")/.." || exit 1
CHOICE=logs/wpre/choice_fixed_r0.8.tsv
[ -f "$CHOICE" ] || { echo "$CHOICE missing"; exit 1; }
NAME=env1202h; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
echo "run_batch9.sh: code $CODE_HASH (env1202e's K+SVD+penalty runs used 3c49a98d); card: v2_common.sh's pick_gpu_ada per run" | tee -a "$LOGFILE"
for fs in 0 1 2; do                     # seed outer, so a stop leaves whole seeds
  while IFS=$'\t' read -r label r json pz; do
    [ "$label" = label ] && continue
    if [ "${DRY:-0}" != 1 ]; then
      [ -f "$pz" ] || { echo "PZ for $label missing ($pz), skipping" | tee -a "$LOGFILE"; continue; }
      wj="pz_wpre/$(basename "$json")"
      [ -f "$wj" ] || { echo "W_pre,K for $label missing ($wj), skipping" | tee -a "$LOGFILE"; continue; }
    fi
    run variant_finetune.py "env1202h $label wh0.8 p0.2 ft$fs cl+tr lam10 kauto lr2e-4" \
      --pz_path "$pz" --wpre_file "pz_wpre/$(basename "$json")" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}" \
      --use_orthogonal_penalty --tr_lambda 10 --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2
  done < "$CHOICE"
done
[ "${DRY:-0}" = 1 ] || finish
