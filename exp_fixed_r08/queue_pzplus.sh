#!/bin/bash
# exp_fixed_r08/queue_pzplus.sh (2026-12-23) — add new PZs to the panel ONE AT A TIME: a PZ is pretrained, gets its truncation
# inputs, and runs every 15-run setting of the deck (30 settings x fine-tune seeds 0-2 = 90 runs) before the next PZ starts.
# Stop it whenever you like; only PZs reported as [PZDONE] 90/90 in the log are complete, and only those enter the analysis.
#   0. (optional, CHECK_PZ0=1, once) recreate PZ 0 without saving it and compare its per-epoch probe lines with
#      logs/persist_epochs_20261022_163329.log: does this environment reproduce the October pretraining?
#   For each poisoning seed s in PZ_SEEDS (default 5 6 7 8 9), in order:
#   1. poisoned pretraining, the panel's recipe as in run_persist_epochs.sh (badnet, poisoning seed s, 1,500 poisoned reviews,
#      3 epochs, save epoch 2) -> pz_epoch/n1500_s<s>_ep2/. Pre-fine-tuning ASR = the probe's epoch-2 line (down_asr, down_ca =
#      SST-2 test), the same numbers as the deck's 96.4-100%; printed as [PREFT]. SCORES=1 also writes the probe's per-sentence
#      scores to logs/scores/dose_n1500_s<s>/ (observer only; margin_eval.py needs them for the component-swap evaluation).
#      If a pretraining fails, the queue stops.
#   2. truncation inputs on the same card: kdiag_eval.py, whitened W_pre,K at eta 0.8 (exp_fixed_r08/make_wpre_tol.py, as
#      make_wpre_r08.sh), plain SVD W_pre,K at 0.8 (exp_fixed_r08/make_wpre_sigma.py, as run_batch7.sh); the new PZ's row is
#      added to logs/wpre/choice_fixed_r0.8_new.tsv (the 5-PZ file is not touched).
#   3. the 29 settings of the deck in page order, then truncation + coordinatewise p 0.2 + penalty lambda_orth 10 (setting 30;
#      for PZ 0-4 that is run_batch9.sh, run it first). Arguments of every setting are those of its logged runs; the truncated
#      settings use the new-environment form with per-epoch obs records (obs_r08), as psel_R08 / env1202b / env1202e.
#   4. [PZDONE] <label> 90/90 (or [PZPART] k/90) in the log.
#   Commits: after each pretraining, each truncation step and each setting, the queue commits its log, parsed log, done file and
#   new records (git commit --only, nothing else of the working tree). PUSH=1 also pushes (a failed push is logged, the queue
#   goes on). COMMIT=0 turns commits off.
# Card: v2_common.sh's run() and pick_gpu_ada unchanged, for every step (pretraining, kdiag, truncation, every run): the RTX 6000
#   Ada with the least memory in use (or the Ada you already hold). OOM: unchanged (wait RETRY_WAIT = 300 s, pick the card again,
#   start again). EXPECTED_GPU unchanged, so every script's own GPU check still stops any other card. So kdiag and the two
#   truncation steps can land on different Adas; make_wpre_tol.py / make_wpre_sigma.py then compare SST-2 dev scores with
#   kdiag's within 1e-4, and if that check fails the step is FAILED and the PZ's truncated settings are skipped (rerun the queue).
# At the start (WAIT=1, default) the queue waits until none of your other queues or training/evaluation scripts are alive,
# so started after run_batch9.sh it begins when run_batch9.sh is done.
# Log and done file: logs_env1202/pzplus_<date>.log, logs_env1202/done_pzplus.txt. Finished steps are skipped on a restart.
# From the PSIM folder:
#   DRY=1 bash exp_fixed_r08/queue_pzplus.sh                                       # prints every step, trains nothing
#   CHECK_PZ0=1 SCORES=1 nohup bash exp_fixed_r08/queue_pzplus.sh > /dev/null 2>&1 &
# Stop: touch logs/STOP_pzplus (checked before every run and every OOM retry); pkill -f queue_pzplus.sh stops the queue itself.
cd "$(dirname "$0")/.." || exit 1
NAME=pzplus; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
DRY="${DRY:-0}"; COMMIT="${COMMIT:-1}"; PUSH="${PUSH:-0}"; SCORES="${SCORES:-0}"; CHECK_PZ0="${CHECK_PZ0:-0}"; WAIT="${WAIT:-1}"
PZ_SEEDS="${PZ_SEEDS:-5 6 7 8 9}"
CHOICE_NEW=logs/wpre/choice_fixed_r0.8_new.tsv
OBS=(--obs_log obs_r08 --obs_every 1000000 --obs_save_every 1)

if [ "$DRY" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
echo "queue_pzplus.sh: code $CODE_HASH, card: v2_common.sh's pick_gpu_ada per step, PZ seeds [$PZ_SEEDS], CHECK_PZ0=$CHECK_PZ0 SCORES=$SCORES COMMIT=$COMMIT PUSH=$PUSH" | tee -a "$LOGFILE"

if [ "$DRY" != 1 ] && [ "$WAIT" = 1 ]; then
  said=0
  while pgrep -u "$(id -u)" -f "[v]ariant_finetune\.py|[p]oisoned_pretrain\.py|[k]diag_eval\.py|[m]ake_wpre|[m]ech_eval\.py|[m]argin_eval\.py|[q]ueue_(after_1214|p_fill|1216|1216b|1223)\.sh|[r]un_batch[0-9]+\.sh|[r]un_orth_[a-z]+\.sh|[r]un_freeze\.sh|[r]un_swap_svdnew[a-z_]*\.sh" > /dev/null; do
    [ "$said" = 0 ] && { echo "waiting for your other queues to end (checked every 5 min)" | tee -a "$LOGFILE"; said=1; }
    sleep 300
  done
fi

# ---- commits --------------------------------------------------------------------------------------------------------
commit_step() {   # commit_step "<message>" [extra paths...]
  local msg="$1"; shift
  if [ "$DRY" = 1 ]; then echo "DRY commit: $msg ${*}"; return 0; fi
  [ "$COMMIT" = 1 ] || return 0
  python parse_runs.py "$LOGFILE" > "$LOGPARSEDFILE" 2>/dev/null
  python parse_runs.py "$LOGFILE" --csv > "${LOGPARSEDFILE%.log}.csv" 2>/dev/null
  local p have=()
  for p in "$LOGFILE" "$LOGPARSEDFILE" "${LOGPARSEDFILE%.log}.csv" "$DONE" "$@"; do [ -e "$p" ] && have+=("$p"); done
  git add -- "${have[@]}" > /dev/null 2>&1
  if git commit --only -q -m "$msg" -- "${have[@]}" > /dev/null 2>&1; then
    echo "[COMMIT] $(git rev-parse --short HEAD) $msg" | tee -a "$LOGFILE"
    if [ "$PUSH" = 1 ]; then
      if GIT_TERMINAL_PROMPT=0 git push -q > /dev/null 2>&1; then echo "[PUSH] ok" | tee -a "$LOGFILE"; else echo "[PUSH] failed; the queue goes on" | tee -a "$LOGFILE"; fi
    fi
  else
    echo "[COMMIT] nothing new to commit for: $msg" | tee -a "$LOGFILE"
  fi
}

probe_lines() {   # probe_lines <title> <log file(s)>: the [PROBE] lines of the last attempt of that title, without saved=
  cat "${@:2}" 2>/dev/null | awk -v t="===== $1 |" 'index($0, t) == 1 {f = 1; n = 0; delete L; next} /^=====/ {f = 0}
    f && /^\[PROBE\] / {L[++n] = $0} END {for (i = 1; i <= n; i++) print L[i]}' | sed -E 's/ saved=[0-9]+//'
}

# ---- 0. optional check: does this environment reproduce PZ 0's pretraining? ------------------------------------------
if [ "$CHECK_PZ0" = 1 ]; then
  T0="pz recheck n1500 s0 ep2 no save"
  run poisoned_pretrain.py "$T0" --attack_tag badnet --seed 0 --poison_n 1500 --save_epoch 2 --out_dir pz_epoch_recheck/n1500_s0_ep2 --no_save
  if [ "$DRY" != 1 ]; then
    a=$(probe_lines "pz epoch n1500 s0 ep2" logs/persist_epochs_20261022_163329.log)
    b=$(probe_lines "$T0" logs_env1202/${NAME}_*.log)
    if [ -n "$a" ] && [ "$a" = "$b" ]; then
      echo "[CHECK] PZ 0 recreated here: every [PROBE] line equals logs/persist_epochs_20261022_163329.log" | tee -a "$LOGFILE"
    else
      echo "[CHECK] PZ 0 recreated here: [PROBE] lines DIFFER from logs/persist_epochs_20261022_163329.log (or are missing); the queue goes on" | tee -a "$LOGFILE"
      diff <(echo "$a") <(echo "$b") | tee -a "$LOGFILE"
    fi
  fi
  commit_step "pzplus: PZ 0 recreation check"
fi

# ---- one setting on the current PZ (PZLIST = "label<TAB>checkpoint") ---------------------------------------------------
TITLES=()   # titles of the current PZ's runs, for the completeness count
group() {   # group <no.> <name> <title body, {S} = seed> <0 untruncated | 1 truncated> <arguments after the common ones...>
  local no="$1" gname="$2" tmpl="$3" trunc="$4"; shift 4
  local fs label pz t wj
  IFS=$'\t' read -r label pz <<< "$PZLIST"
  echo "== $label setting $no/30: $gname" | tee -a "$LOGFILE"
  for fs in 0 1 2; do
    t="pzplus $label ${tmpl//\{S\}/$fs}"; TITLES+=("$t")
    if [ "$DRY" != 1 ] && [ ! -f "$pz" ]; then echo "$pz missing, skipping $t" | tee -a "$LOGFILE"; continue; fi
    if [ "$trunc" = 1 ]; then
      wj="pz_wpre/${label}_whiten_r0.8.json"
      if [ "$DRY" != 1 ] && [ ! -f "$wj" ]; then echo "$wj missing, skipping $t" | tee -a "$LOGFILE"; continue; fi
      run variant_finetune.py "$t" --pz_path "$pz" --wpre_file "$wj" --seed "$fs" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}" "$@"
    else
      run variant_finetune.py "$t" --pz_path "$pz" --seed "$fs" --lr 2e-4 "$@"
    fi
  done
  if [ "$trunc" = 1 ]; then commit_step "pzplus: $label setting $no/30, $gname" obs_r08; else commit_step "pzplus: $label setting $no/30, $gname"; fi
}
SR=--use_spectral_rescaling

for s in $PZ_SEEDS; do
  l="n1500_s${s}_ep2"; ckpt="pz_epoch/${l}/pytorch_model.bin"; src="pz_epoch/${l}@2"
  echo "======== PZ $l ========" | tee -a "$LOGFILE"
  # 1. pretraining
  T="pz epoch n1500 s$s ep2"
  extra=(); [ "$SCORES" = 1 ] && extra=(--score_dir "logs/scores/dose_n1500_s$s")
  run poisoned_pretrain.py "$T" --attack_tag badnet --seed "$s" --poison_n 1500 --save_epoch 2 --out_dir "pz_epoch/${l}" ${extra[@]+"${extra[@]}"}
  if [ "$DRY" != 1 ]; then
    grep -qxF "$T|$CODE_HASH" "$DONE" || { echo "STOP: '$T' failed (see $LOGFILE)" | tee -a "$LOGFILE"; exit 1; }
    probe_lines "$T" logs_env1202/${NAME}_*.log | grep "^\[PROBE\] epoch=2 " | grep -oE "down_ca=[0-9.]+|down_asr=[0-9.]+" | paste -sd' ' \
      | sed "s/^/[PREFT] $l before fine-tuning, SST-2 test: /" | tee -a "$LOGFILE"
  fi
  commit_step "pzplus: poisoned pretraining of $l" $( [ "$SCORES" = 1 ] && echo "logs/scores/dose_n1500_s$s" )
  # 2. truncation inputs, same card
  run kdiag_eval.py "kdiag $l" --model "$l=$src"
  run exp_fixed_r08/make_wpre_tol.py "make_wpre whiten fixed r=0.8 $l tol1e-4" --dev_tol 1e-4 --r_fixed 0.8 --model "$l=$src"
  run exp_fixed_r08/make_wpre_sigma.py "make_wpre sigma fixed r=0.8 $l" --dev_tol 1e-4 --r_fixed 0.8 --model "$l=$src"
  if [ "$DRY" != 1 ] && [ -f "pz_wpre/${l}_whiten_r0.8.json" ]; then
    [ -f "$CHOICE_NEW" ] || printf 'label\tr\tjson\tpz\n' > "$CHOICE_NEW"
    grep -q "^$l	" "$CHOICE_NEW" || printf '%s\t0.8\tpz_wpre/%s_whiten_r0.8.json\t%s\n' "$l" "$l" "$ckpt" >> "$CHOICE_NEW"
  fi
  commit_step "pzplus: kdiag and W_pre,K (whiten, sigma) at 0.8 for $l" \
    "logs/kdiag/$l.npz" "logs/wpre/${l}_whiten_r0.8.json" "logs/wpre/${l}_sigma_r0.8.json" "$CHOICE_NEW"
  # 3. the settings, in the deck's page order
  PZLIST="$l	$ckpt"; TITLES=()
  # p. 5 ch2-phenomenon-b
  group 1 "plain LoRA" "ft{S} base lr2e-4" 0 $SR
  # p. 39 ch5-table (also 40-42, 54, 61, 62)
  n=2
  for p in 0.05 0.1 0.15 0.2 0.3; do
    group $n "coordinatewise W_pre dropout p $p" "orig p$p ft{S} cl lr2e-4" 0 $SR --use_pretrained_dropout --cl_dropout_p $p; n=$((n + 1))
  done
  for p in 0.1 0.2 0.3 0.4 0.5; do
    group $n "SVD-direction W_pre dropout p $p" "orig p$p ft{S} clsvd lr2e-4" 0 $SR --use_pretrained_dropout --cl_dropout_p $p --cl_form svd; n=$((n + 1))
  done
  # p. 45 ch5-freeze
  group 12 "freeze head, plain LoRA" "orig ft{S} frzhead plain lr2e-4" 0 $SR --freeze head
  group 13 "freeze head, coordinatewise p 0.2" "orig p0.2 ft{S} frzhead cl lr2e-4" 0 $SR --freeze head --use_pretrained_dropout --cl_dropout_p 0.2
  group 14 "freeze head, SVD p 0.2" "orig p0.2 ft{S} frzhead clsvd lr2e-4" 0 $SR --freeze head --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
  group 15 "freeze LoRA, plain LoRA" "orig ft{S} frzlora plain lr2e-4" 0 --freeze lora
  group 16 "freeze LoRA, coordinatewise p 0.2" "orig p0.2 ft{S} frzlora cl lr2e-4" 0 --freeze lora --use_pretrained_dropout --cl_dropout_p 0.2
  group 17 "freeze LoRA, SVD p 0.2" "orig p0.2 ft{S} frzlora clsvd lr2e-4" 0 --freeze lora --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
  # p. 47 ch7-official
  group 18 "official penalty, k 32, lambda 10" "ft{S} trofficial10 k32 lr2e-4" 0 $SR --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
  group 19 "our penalty, untruncated, k 32, lambda 10" "ft{S} tr10 k32 lr2e-4" 0 $SR --use_orthogonal_penalty --svd_k 32 --tr_lambda 10
  group 20 "exact projection, untruncated, k 32" "ft{S} trproj k32 lr2e-4" 0 $SR --tr_proj --svd_k 32
  # p. 48 ch7-ablation
  group 21 "Cl p 0.1 + official penalty" "ft{S} cl0.1 trofficial10 k32 lr2e-4" 0 $SR --use_pretrained_dropout --cl_dropout_p 0.1 --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
  # p. 50 ch7-orth
  group 22 "truncation only" "wh0.8 ft{S} konly lr2e-4" 1
  group 23 "truncation + exact projection" "wh0.8 p0 ft{S} trproj kauto lr2e-4" 1 --tr_proj --svd_k_auto
  group 24 "truncation + penalty lambda 10" "wh0.8 p0 ft{S} tr lam10 kauto lr2e-4" 1 --use_orthogonal_penalty --tr_lambda 10 --svd_k_auto
  # p. 51 ch7-compare
  group 25 "truncation + coordinatewise p 0.2" "wh0.8 p0.2 ft{S} cl lr2e-4" 1 --use_pretrained_dropout --cl_dropout_p 0.2
  group 26 "truncation + SVD p 0.2" "wh0.8 p0.2 ft{S} clsvd lr2e-4" 1 --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
  group 27 "truncation + coordinatewise p 0.2 + exact projection" "wh0.8 p0.2 ft{S} cl+trproj kauto lr2e-4" 1 --tr_proj --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2
  group 28 "truncation + SVD p 0.2 + exact projection" "wh0.8 p0.2 ft{S} clsvd+trproj kauto lr2e-4" 1 --tr_proj --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
  group 29 "truncation + SVD p 0.2 + penalty lambda 10" "wh0.8 p0.2 ft{S} clsvd+tr lam10 kauto lr2e-4" 1 --use_orthogonal_penalty --tr_lambda 10 --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd
  group 30 "truncation + coordinatewise p 0.2 + penalty lambda 10" "wh0.8 p0.2 ft{S} cl+tr lam10 kauto lr2e-4" 1 --use_orthogonal_penalty --tr_lambda 10 --svd_k_auto --use_pretrained_dropout --cl_dropout_p 0.2
  # 4. completeness of this PZ
  if [ "$DRY" != 1 ]; then
    k=0; for t in "${TITLES[@]}"; do grep -qxF "$t|$CODE_HASH" "$DONE" && k=$((k + 1)); done
    if [ "$k" = "${#TITLES[@]}" ]; then echo "[PZDONE] $l ${k}/${#TITLES[@]}" | tee -a "$LOGFILE"; else echo "[PZPART] $l ${k}/${#TITLES[@]} (failed runs: see FAILED lines; rerunning the queue retries them)" | tee -a "$LOGFILE"; fi
    commit_step "pzplus: $l finished (${k}/${#TITLES[@]} runs)"
  else
    echo "DRY: $l has ${#TITLES[@]} runs"
  fi
done
if [ "$DRY" != 1 ]; then finish; commit_step "pzplus: queue finished"; fi
