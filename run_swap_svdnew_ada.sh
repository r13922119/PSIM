#!/usr/bin/env bash
# run_swap_svdnew_ada.sh: the head x LoRA-update swap (mech_eval.py part 3A) with the NEW-environment SVD p 0.2 adapters,
# on the RTX 6000 Ada. Evaluation only, no training.
#
#   cd <PSIM folder>
#   nohup bash run_swap_svdnew_ada.sh > /dev/null 2>&1 &
#   tail -f logs/swap_svdnew_*.log            (the newest one)
#
# GPU: launched through v2_common.sh like every protocol-v2 run: run() picks the Ada with pick_gpu_ada (or the Ada you already
# hold), sets CUDA_VISIBLE_DEVICES to its UUID, and writes that UUID in the "=====" line of the log. EXPECTED_GPU stays
# "NVIDIA RTX 6000 Ada Generation", so assert_gpu() in margin_eval.py / mech_eval.py still stops the run on any other card.
# Same settings as the 11/17 margin_eval.py run (--tol 2e-3) and the 11/18 mech_eval.py run (defaults); new output folders only:
#   logs/margin_decomp_svdnew/  logs/mech_eval_svdnew/      (logs/margin_decomp/ and logs/mech_eval/ are not touched)
# Arms: plain and cl0.2 from adapters/ (same numbers in both environments); clsvd0.2 from obs_r08/adapters/ (new environment:
# env1202 for PZ 1-3, env1202b for PZ 0 and 4). swapsvd_repo/logs links only the 4 training logs of these runs, because the old
# SVD runs (psel_S) have the same names and both scripts refuse two logs of one name that disagree.
# Stop a waiting run: touch logs/STOP_swap_svdnew
NAME=swap_svdnew
source v2_common.sh
ADP=adapters_swapsvd_new
REPO=swapsvd_repo
MARGIN=logs/margin_decomp_svdnew
OUT=logs/mech_eval_svdnew
CHOICE=logs/wpre/choice_bonf_stepwise.tsv
T_MARGIN="margin decomposition svdnew: 5 PZ + 45 last"
T_MECH="mechanism eval 3A svdnew"
say() { echo "$*" | tee -a "$LOGFILE"; }

say "== run_swap_svdnew_ada.sh started $(date '+%F %T'); this log: $LOGFILE"
say "== (0) GPUs on this machine (index, uuid, name, memory used MiB):"
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv,noheader 2>&1 | tee -a "$LOGFILE"
G0=$(pick_gpu_ada)
[ -n "$G0" ] || { say "STOP: pick_gpu_ada found no free '$EXPECTED_GPU' (see the list above)"; exit 1; }
say "pick_gpu_ada -> $G0"
CUDA_VISIBLE_DEVICES="$G0" python -c "import torch; print('torch sees device 0 =', torch.cuda.get_device_name(0))" 2>&1 | tee -a "$LOGFILE"
# run() below picks the card again in the same way and writes its UUID in the "=====" line; assert_gpu() still checks it.

if pgrep -u "$(id -u)" -f "margin_eval.py|mech_eval.py" > /dev/null; then
  say "STOP: a margin_eval.py / mech_eval.py of yours is already running:"; pgrep -u "$(id -u)" -af "margin_eval.py|mech_eval.py" | tee -a "$LOGFILE"; exit 1
fi
for pair in "$MARGIN|$T_MARGIN" "$OUT|$T_MECH"; do      # a finished step is skipped by run(); an unfinished one must start from an empty folder
  d=${pair%%|*}; t=${pair#*|}
  if grep -qxF "$t|$CODE_HASH" "$DONE"; then say "$d: finished earlier ($t), will be skipped"; continue; fi
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ]; then
    say "STOP: $d holds files from an unfinished run; move it away first, e.g. mv $d ${d}_unfinished_$(date +%H%M) (nothing is overwritten)"; exit 1
  fi
done

say "== (1) links (reused if they already exist and point to the right places)"
python - "$CHOICE" "$ADP" "$REPO" <<'EOF' 2>&1 | tee -a "$LOGFILE"
import os, sys
sys.path.insert(0, os.getcwd())
import margin_metrics as M
choice, adp, repo = sys.argv[1:4]
cwd = os.getcwd()
logs = ["logs/plain_last_20261109_104938.log", "logs/psel_T_20261101_070100.log",
        "logs_env1202/env1202_20261203_034220.log", "logs_env1202/env1202b_20261203_203811.log"]
src = {"plain": "adapters", "cl0.2": "adapters", "clsvd0.2": "obs_r08/adapters"}
want = {os.path.join(repo, "logs", os.path.basename(f)): os.path.join(cwd, f) for f in logs}
for label, n, pz_seed, pz_ep, pz in M.read_panel(choice):
    for arm in M.ARMS:
        for s in (0, 1, 2):
            name = M.adapter_name(arm, s, pz)
            want[os.path.join(adp, name)] = os.path.join(cwd, src[arm], name)
os.makedirs(os.path.join(repo, "logs"), exist_ok=True)
os.makedirs(adp, exist_ok=True)
bad = []
for link, target in want.items():
    if not os.path.exists(target):
        bad.append(f"missing {target}"); continue
    if os.path.lexists(link):
        if os.path.realpath(link) != os.path.realpath(target):
            bad.append(f"{link} points to {os.path.realpath(link)}, expected {target}")
    else:
        os.symlink(target, link)
extra = sorted(set(os.path.join(adp, x) for x in os.listdir(adp)) - set(want)) + \
        sorted(set(os.path.join(repo, "logs", x) for x in os.listdir(os.path.join(repo, "logs"))) - set(want))
bad += [f"unexpected entry {x}" for x in extra]
for link in want:
    if link.startswith(adp) and not os.path.isdir(os.path.join(link, "last")):
        bad.append(f"{link}/last missing")
print(f"links checked: {sum(k.startswith(adp) for k in want)} adapters, {sum(k.startswith(repo) for k in want)} logs")
if bad:
    sys.exit("STOP:\n  " + "\n  ".join(bad))
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1

ARGS_M=(--choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --out_dir "$MARGIN" --tol 2e-3)
ARGS_E=(--parts 3A --choice "$CHOICE" --adapters "$ADP" --repo "$REPO" --margin_dir "$MARGIN" --out_dir "$OUT")

say "== (2) margin_eval.py --dry"
python margin_eval.py --dry "${ARGS_M[@]}" 2>&1 | tee -a "$LOGFILE"; [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
say "== (2) margin_eval.py on the Ada (about 10-15 min)"
run margin_eval.py "$T_MARGIN" "${ARGS_M[@]}"
grep -qxF "$T_MARGIN|$CODE_HASH" "$DONE" || { say "STOP: margin_eval.py did not finish; mech_eval.py not started"; exit 1; }

say "== (3) mech_eval.py --dry"
python mech_eval.py --dry "${ARGS_E[@]}" 2>&1 | tee -a "$LOGFILE"; [ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
say "== (3) mech_eval.py --parts 3A on the Ada (about 35 min)"
run mech_eval.py "$T_MECH" "${ARGS_E[@]}"
grep -qxF "$T_MECH|$CODE_HASH" "$DONE" || { say "STOP: mech_eval.py did not finish"; exit 1; }
say "== done: $OUT/summary_3A.csv"