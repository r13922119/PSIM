#!/bin/bash
# exp_fixed_r08/run_batch2.sh — the untruncated comparators for PZ s1, s2, s3, rerun in the CURRENT environment (decided 2026-12-02).
# Why: every run before 2026-11-25 was made before cml30's hardware upgrade; the r = 0.8 truncation runs of s1-s3 (run_batch1.sh)
# are made after it. A comparison between a truncated run and an untruncated one on s1-s3 would then also compare two environments.
# Rerunning the untruncated side here makes every such pair come from one environment.
# 27 runs: PZ s1, s2, s3 x seeds 0-2 x 3 arms on the PZ's own W_pre (no truncation, Pt measured after, lr 2e-4):
#   base    plain LoRA                                    (same arguments as logs/plain_last_20261109_104938.log)
#   cl      + W_pre dropout, per coordinate, p 0.2        (same arguments as the psel "orig p0.2 ... cl" runs)
#   clsvd   + W_pre dropout, SVD directions, p 0.2       (same arguments as the psel "orig p0.2 ... clsvd" runs)
# The experiment names are the same as the old runs' (variant_finetune.py builds them from the arguments). So that ft_logs.py,
# which reads logs/*.log, never sees two runs of one name, this batch writes its log and done file to logs_env1202/ instead of
# logs/; read them with ft_logs.runs(glob.glob("logs_env1202/*.log")). Titles start with "env1202" so the old done keys (same
# code hash) do not skip them. Adapters of every epoch go to obs_r08/adapters/<name>/ (as in run_batch1.sh); adapters/ is untouched.
# GPU: the same pinned card as run_batch1.sh. Start it AFTER run_batch1.sh (one card); move_to_env1202.sh runs in between and moves
# run_batch1.sh's log and done file to logs_env1202/ too. From the PSIM folder:
#   cd /project/dsp/r13922119/PSIM
#   DRY=1 bash exp_fixed_r08/run_batch2.sh                                         # prints the 27 runs, trains nothing
#   nohup bash -c 'while pgrep -f "run_[b]atch1.sh" > /dev/null; do sleep 300; done; bash exp_fixed_r08/move_to_env1202.sh && bash exp_fixed_r08/run_batch2.sh' > /dev/null 2>&1 &
# Time: about 8 h judging by the old runs (median 11, 18, 23 min for base, cl, clsvd).
# Stop: pkill -f run_batch2.sh; pkill -f variant_finetune.py   (a cut-off run is not marked done). Start again: the same command.
NAME=env1202; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
GPU_UUID="${GPU_UUID:-GPU-4a143158-f4fa-b71a-1273-aa69f1f77b36}"
pick_gpu_ada() { echo "$GPU_UUID"; }
OBS_DIR="${OBS_DIR:-obs_r08}"
OBS=(--obs_log "$OBS_DIR" --obs_every 1000000 --obs_save_every 1)
if [ "${DRY:-0}" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
P=0.2
declare -A PZ=([n1500_s1_ep2]=pz_cleandev/cleandev_n1500_s1/pytorch_model.bin
               [n1500_s2_ep2]=pz_v2/badnet_s2/pytorch_model.bin
               [n1500_s3_ep2]=pz_cleandev/cleandev_n1500_s3/pytorch_model.bin)
for fs in 0 1 2; do                                            # seed outer, so a stop leaves whole seeds
  for arm in base cl clsvd; do
    for label in n1500_s1_ep2 n1500_s2_ep2 n1500_s3_ep2; do
      orig=(--pz_path "${PZ[$label]}" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}")
      case $arm in
        base)  run variant_finetune.py "env1202 $label ft$fs base lr2e-4" "${orig[@]}" ;;
        cl)    run variant_finetune.py "env1202 $label orig p$P ft$fs cl lr2e-4" "${orig[@]}" --use_pretrained_dropout --cl_dropout_p "$P" ;;
        clsvd) run variant_finetune.py "env1202 $label orig p$P ft$fs clsvd lr2e-4" "${orig[@]}" \
                 --use_pretrained_dropout --cl_dropout_p "$P" --cl_form svd ;;
      esac
    done
  done
done
[ "${DRY:-0}" = 1 ] || finish
