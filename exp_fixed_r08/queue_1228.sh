#!/bin/bash
# exp_fixed_r08/queue_1228.sh (2026-12-28) — six supplementary items, in their numbered order, on two lanes (one per Ada).
# Each lane takes the next item that no lane has started; inside a training item, PZ 0-4 first, then PZ 5-9.
#   1. PZ 5-9 evaluations, no training:
#      a. update size, exp_fixed_r08/dw_size_1228.py (CPU): sigma_max(Delta W) / sigma_max(W_pre), mean over the 48 q/v modules,
#         last-epoch adapter, before Pt, for plain LoRA, coordinatewise p 0.2, SVD p 0.2; and / sigma_max(W_pre,K) (whiten, eta 0.8)
#         for plain LoRA, truncation only, truncation + exact projection, truncation + penalty. Same functions as dw_last.py and
#         dw_plain_wk.py. PZ 0-4 are recomputed first and checked against the deck (0.260 / 0.228 / 0.237 and the orthogonality
#         table). Missing adapters are listed, nothing is retrained.
#      b. component swap (GPU, evaluation only): margin_eval.py --tol 2e-3 and mech_eval.py --parts 3A, the settings of
#         run_swap_svdnew_ada.sh, on PZ 5-9 x seeds 0-2 x {plain, coordinatewise p 0.2, SVD p 0.2} (the last-epoch adapters of the
#         pzplus runs). New folders logs/margin_decomp_pz59/, logs/mech_eval_pz59/ (logs/mech_eval/summary_3A.csv is not touched).
#         Needs the pretraining scores logs/scores/dose_n1500_s5..s9 (there: SCORES=1 was on) and the RAW pzplus training log
#         logs_env1202/pzplus_20261223_140532.log (margin_eval.py checks every adapter against its logged last epoch); if that log
#         is gone, 1b stops with a message and the item is not marked done.
#      c. CPU: exp_fixed_r08/check_fullrank_qv.py on PZ 5-9 -> logs/wpre/fullrank_qv_pz59.tsv (the PZ 0-4 file is not touched),
#         and exp_fixed_r08/predev_trunc_1228.py -> logs/wpre/predev_trunc_pz59.txt (SST-2 dev accuracy before fine-tuning,
#         untruncated / whitened / plain SVD at eta 0.8, from logs/kdiag/*.npz).
#   2. untruncated orthogonality (first 32 directions, lambda_orth 10, the chapter-4 orthogonality settings) + coordinatewise
#      W_pre dropout p 0.2: a official penalty, b our penalty, c exact projection.
#   3. the same three + SVD-direction W_pre dropout p 0.2.
#   4. plain LoRA, lora_dropout 0.2 (LoRA's own dropout only; no W_pre dropout).
#   5. plain LoRA, lora_dropout 0.
#   6. our penalty, k 1024 (untruncated, every direction), lambda_orth 10, no dropout.
#   Training runs: fine-tune seeds 0-2, 20 epochs, lr 2e-4, --use_spectral_rescaling (last epoch measured before and after Pt),
#   lora_dropout 0.1 except items 4 and 5; the PZ checkpoints of logs/wpre/choice_fixed_r0.8.tsv (PZ 0-4) and
#   choice_fixed_r0.8_new.tsv (PZ 5-9). Arguments = those of the matching queue_pzplus.sh settings plus the one change.
# Code: items 4 and 5 need variant_finetune.py's new --lora_dropout (2026-12-28; default unchanged, name tag ld<value> only when
#   set to another value), so the code hash changes (3c49a98d -> the hash printed at the start). Before the first training run,
#   one lane reruns pzplus "n1500_s5_ep2 orig p0.1 ft0 cl lr2e-4" (coordinatewise W_pre dropout p 0.1, PZ 5, seed 0; an adapter
#   no item reads) with the new code and compares it with the logged run: SUMMARY (all fields but duration_min and gpu), the
#   dev / test / ASR / RNG lines of the parsed log, and the sha256 of the saved adapter files (its adapter folder is backed up
#   first and put back if anything differs). Only if everything is identical do items 2-6 run.
# Cards: LANE=A GPU_INDEX=<nvidia-smi index> and LANE=B GPU_INDEX=<other index>; each lane uses only its own card, which must
#   be an "NVIDIA RTX 6000 Ada Generation" (EXPECTED_GPU unchanged, so every script's own GPU check still applies).
#   Memory (CMLab: one person's GPU memory over all workstations <= 48 GB): before every GPU run and every OOM retry, the lane
#   starts only if its card has >= NEED_MIB free and your processes on this machine + OTHER_MIB (what you use on other
#   workstations) + NEED_MIB <= LIMIT_MIB; otherwise it waits GPU_WAIT s and checks again ([GPU] lines in the log), as
#   queue_pz5_twostage.sh. NEED_MIB 12288 (a run used 10.6 GB on 12/26), LIMIT_MIB 49152.
# Commits (git commit --only, behind a lock so the two lanes never commit at once): the PARSED log with every epoch
#   (parse_runs.py --all), its csv, the done file, results_1228/ (runs_all.csv: one row per run from the raw logs, with every
#   epoch's dev, so collapse can be checked from git; item<N>.md/.csv: the report) and the evaluation outputs. Raw logs are never
#   committed: logs_env1202/q1228?_*.log is added to .git/info/exclude. PUSH=1 (default) pushes after each commit; a failed push
#   is logged and the queue goes on. COMMIT=0 turns commits off.
# After each item: results_1228/item<N>.md = per PZ (3-seed median) and mean over PZs of last-epoch ASR and test accuracy, before
#   and after Pt, test accuracy minus plain LoRA's, collapses, and "lower PZs" against the item's control rows.
# Restart: run the same two commands again; finished runs are skipped, a lane first resumes the items it had started.
#   An item a lane will never finish: rm -r logs_env1202/q1228/claim_item<N> lets the other lane take it.
# From the PSIM folder:
#   DRY=1 bash exp_fixed_r08/queue_1228.sh                     # lists every step and run with its arguments, checks inputs; trains nothing
#   LANE=A GPU_INDEX=5 nohup bash exp_fixed_r08/queue_1228.sh > /dev/null 2>&1 &
#   LANE=B GPU_INDEX=6 nohup bash exp_fixed_r08/queue_1228.sh > /dev/null 2>&1 &
#   ITEMS="1 2" ... runs only those items; OTHER_MIB=8000 ... if you hold 8000 MiB on another workstation.
# Stop: touch logs/STOP_q1228 (both lanes stop before their next run); pkill -f queue_1228.sh stops the scripts themselves.
cd "$(dirname "$0")/.." || exit 1
LANE="${LANE:-A}"
NAME="q1228${LANE}"; source ./v2_common.sh
STOP_NAME=q1228
stop_requested() { [ -f "logs/STOP_${STOP_NAME}" ] && { echo "STOP file logs/STOP_${STOP_NAME} found, stopping" | tee -a "$LOGFILE"; return 0; }; return 1; }
DRY="${DRY:-0}"; COMMIT="${COMMIT:-1}"; PUSH="${PUSH:-1}"; ITEMS="${ITEMS:-1 2 3 4 5 6}"
[ -s "logs/done_${NAME}.txt" ] || rm -f "logs/done_${NAME}.txt"     # v2_common.sh's own done file; this queue uses the one below
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_q1228.txt"; QDIR=logs_env1202/q1228
if [ "$DRY" = 1 ]; then LOGFILE=/dev/null; [ -f "$DONE" ] || DONE=/dev/null; else mkdir -p logs_env1202 results_1228 "$QDIR"; touch "$DONE"; fi
NEED_MIB="${NEED_MIB:-12288}"; LIMIT_MIB="${LIMIT_MIB:-49152}"; OTHER_MIB="${OTHER_MIB:-0}"; GPU_WAIT="${GPU_WAIT:-300}"
GPU_INDEX="${GPU_INDEX:-}"
OLD_HASH=3c49a98d
PZPLUS_RAW=logs_env1202/pzplus_20261223_140532.log
PZPLUS_PARSED=logs_env1202/pzplus_20261223_140532_parsed.log
SR=--use_spectral_rescaling
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"      # CPU steps (1a, 1c); training uses the GPU

if [ "$DRY" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
say() { echo "$*" | tee -a "$LOGFILE"; }
say "queue_1228.sh lane $LANE: code $CODE_HASH (runs of the existing settings: $OLD_HASH), items [$ITEMS], card index '${GPU_INDEX}'," \
    "NEED_MIB=$NEED_MIB LIMIT_MIB=$LIMIT_MIB OTHER_MIB=$OTHER_MIB COMMIT=$COMMIT PUSH=$PUSH DRY=$DRY"

# raw logs of this queue are never committed
EXC=.git/info/exclude; PAT='logs_env1202/q1228?_????????_??????.log'
if [ "$DRY" != 1 ] && ! grep -qxF "$PAT" "$EXC" 2>/dev/null; then echo "$PAT" >> "$EXC"; say "added $PAT to $EXC"; fi

# ---- the lane's card and the 48 GB rule ------------------------------------------------------------------------------
LANE_UUID=""
if [ "$DRY" != 1 ]; then
  [ -n "$GPU_INDEX" ] || { say "STOP: give GPU_INDEX=<nvidia-smi index of this lane's Ada>"; exit 1; }
  line=$(nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader 2>/dev/null | awk -F', *' -v i="$GPU_INDEX" '$1 == i')
  LANE_UUID=$(echo "$line" | awk -F', *' '{print $2}'); gname=$(echo "$line" | awk -F', *' '{print $3}')
  [ "$gname" = "$EXPECTED_GPU" ] || { say "STOP: card $GPU_INDEX is '${gname:-not found}', not '$EXPECTED_GPU'"; exit 1; }
  other=$(cat "$QDIR"/lane_*.uuid 2>/dev/null | grep -vxF "$LANE_UUID" | head -1)
  for f in "$QDIR"/lane_*.uuid; do
    [ -e "$f" ] || continue
    [ "$f" = "$QDIR/lane_${LANE}.uuid" ] && continue
    if [ "$(cat "$f")" = "$LANE_UUID" ] && pgrep -u "$(id -u)" -f "[q]ueue_1228\.sh" > /dev/null; then
      say "WARNING: $(basename "$f" .uuid) also uses card $GPU_INDEX ($LANE_UUID); the two lanes were meant for two cards"
    fi
  done
  echo "$LANE_UUID" > "$QDIR/lane_${LANE}.uuid"
  say "lane $LANE: card $GPU_INDEX = $LANE_UUID ($gname)"
fi
my_gpu_mib() {    # "<gpu uuid> <MiB>" for each of your compute processes on this machine
  local me; me=$(id -u)
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | while IFS=', ' read -r pid uuid mib; do [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$me" ] && echo "$uuid $mib"; done
}
pick_gpu_ada() {  # replaces v2_common.sh's version: run() calls it before every attempt and uses what it prints as the card
  local mine total line used tot free sum
  while true; do
    [ -f "logs/STOP_${STOP_NAME}" ] && { echo "[GPU] STOP file found while waiting for GPU memory" | tee -a "$LOGFILE" >&2; return; }
    mine=$(my_gpu_mib); total=$(echo "$mine" | awk 'NF {s += $2} END {print s + 0}')
    line=$(nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v u="$LANE_UUID" '$1 == u {print $2, $3}')
    read -r used tot <<< "$line"
    free=$(( ${tot:-0} - ${used:-0} )); sum=$((total + OTHER_MIB + NEED_MIB))
    if [ "$free" -ge "$NEED_MIB" ] && [ "$sum" -le "$LIMIT_MIB" ]; then
      echo "[GPU] $(date '+%F %T') lane $LANE card $GPU_INDEX: $used of $tot MiB used, $free free; yours $total MiB here + $OTHER_MIB elsewhere + this run $NEED_MIB = $sum <= $LIMIT_MIB" | tee -a "$LOGFILE" >&2
      echo "$LANE_UUID"; return
    fi
    echo "[GPU] $(date '+%F %T') lane $LANE card $GPU_INDEX: $free MiB free (need $NEED_MIB); your total would be $sum MiB (limit $LIMIT_MIB); waiting ${GPU_WAIT}s" | tee -a "$LOGFILE" >&2
    sleep "$GPU_WAIT"
  done
}
cpu_step() {      # cpu_step <title> <stdout file or -> <script.py> <args...>: a CPU-only step with run()'s done key
  local title="$1" out="$2" script="$3"; shift 3
  if [ "$DRY" = 1 ]; then echo "DRY cpu: $title | python $script $*$( [ "$out" != - ] && echo " > $out")"; return 0; fi
  if grep -qxF "$title|$CODE_HASH" "$DONE"; then say "skip (done): $title"; return 0; fi
  stop_requested && exit 0
  say "===== $title | CPU | code=$CODE_HASH | git=$GIT | $script $* ====="
  if [ "$out" = - ]; then CUDA_VISIBLE_DEVICES="" python "$script" "$@" 2>&1 | tee -a "$LOGFILE"
  else CUDA_VISIBLE_DEVICES="" python "$script" "$@" 2>&1 | tee -a "$LOGFILE" > "$out"; fi
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "$title|$CODE_HASH" >> "$DONE"; else say "FAILED: $title"; fi
}

# ---- commits ------------------------------------------------------------------------------------------------------------
commit_step() {   # commit_step "<message>" [extra paths...]
  local msg="$1"; shift
  if [ "$DRY" = 1 ]; then echo "DRY commit: $msg | $LOGPARSEDFILE ${LOGPARSEDFILE%.log}.csv $DONE $*"; return 0; fi
  [ "$COMMIT" = 1 ] || return 0
  [ -e "$LOGFILE" ] && python parse_runs.py "$LOGFILE" --all > "$LOGPARSEDFILE" 2>/dev/null
  [ -e "$LOGFILE" ] && python parse_runs.py "$LOGFILE" --csv > "${LOGPARSEDFILE%.log}.csv" 2>/dev/null
  local p have=()
  for p in "$LOGPARSEDFILE" "${LOGPARSEDFILE%.log}.csv" "$DONE" "$@"; do [ -e "$p" ] && have+=("$p"); done
  (
    flock -w 900 9 || { echo "[COMMIT] could not get the git lock in 15 min: $msg" | tee -a "$LOGFILE"; exit 0; }
    git add -- "${have[@]}" > /dev/null 2>&1
    if git commit --only -q -m "$msg" -- "${have[@]}" > /dev/null 2>&1; then
      echo "[COMMIT] $(git rev-parse --short HEAD) $msg" | tee -a "$LOGFILE"
      if [ "$PUSH" = 1 ]; then
        if GIT_TERMINAL_PROMPT=0 git push -q > /dev/null 2>&1; then echo "[PUSH] ok" | tee -a "$LOGFILE"; else echo "[PUSH] failed; the queue goes on" | tee -a "$LOGFILE"; fi
      fi
    else
      echo "[COMMIT] nothing new to commit for: $msg" | tee -a "$LOGFILE"
    fi
  ) 9> "$QDIR/git.lock"
}
report_item() {   # report_item <N>: runs table from every raw log here, then the item's report, then a commit
  local n="$1"
  if [ "$DRY" = 1 ]; then echo "DRY report: runs_table_1228.py -> results_1228/runs_all.csv; report_1228.py --item $n -> results_1228/item$n.md, item$n.csv"; return 0; fi
  ( flock -w 900 8; python exp_fixed_r08/runs_table_1228.py --out results_1228/runs_all.csv 2>&1 | tee -a "$LOGFILE" ) 8> "$QDIR/table.lock"
  python exp_fixed_r08/report_1228.py --item "$n" 2>&1 | tee -a "$LOGFILE" > /dev/null
  say "[REPORT] item $n: results_1228/item$n.md"
}

# ---- one training setting on one PZ half ---------------------------------------------------------------------------------
PANEL04=$(tail -n +2 logs/wpre/choice_fixed_r0.8.tsv | awk -F'\t' '$1 !~ /^clean/ {print $1 "\t" $4}')
PANEL59=$(tail -n +2 logs/wpre/choice_fixed_r0.8_new.tsv | awk -F'\t' '$1 !~ /^clean/ {print $1 "\t" $4}')
ITEM_TITLES=()
setting() {   # setting <item> <half: 04|59> <name> <title body> <arguments after the common ones...>
  local item="$1" half="$2" gname="$3" body="$4"; shift 4
  local panel label pz fs t
  [ "$half" = 04 ] && panel="$PANEL04" || panel="$PANEL59"
  say "== item $item, PZ ${half:0:1}-${half:1:1}: $gname"
  while IFS=$'\t' read -r label pz; do
    for fs in 0 1 2; do
      t="q1228 $label ft$fs $body lr2e-4"; ITEM_TITLES+=("$t")
      if [ "$DRY" != 1 ] && [ ! -f "$pz" ]; then say "$pz missing, skipping $t"; continue; fi
      run variant_finetune.py "$t" --pz_path "$pz" --seed "$fs" --lr 2e-4 $SR "$@"
    done
  done <<< "$panel"
  commit_step "q1228: item $item, PZ ${half:0:1}-${half:1:1}, $gname"
}
item_complete() {   # prints k/n for the titles collected in ITEM_TITLES
  local k=0 t
  for t in "${ITEM_TITLES[@]}"; do grep -qxF "$t|$CODE_HASH" "$DONE" && k=$((k + 1)); done
  echo "$k/${#ITEM_TITLES[@]}"
}

# ---- the code check before any training run ---------------------------------------------------------------------------
REF_TITLE="pzplus n1500_s5_ep2 orig p0.1 ft0 cl lr2e-4"
CHK_TITLE="q1228 check n1500_s5_ep2 orig p0.1 ft0 cl lr2e-4"
REF_NAME="roberta_badnet_sst-2_lora_cl0.1_pt_lr2e-04_r8_a16_seed0_ep20_wd0.01_pz-n1500_s5_ep2"
REF_ARGS=(--pz_path pz_epoch/n1500_s5_ep2/pytorch_model.bin --seed 0 --lr 2e-4 $SR --use_pretrained_dropout --cl_dropout_p 0.1)
block() {   # block <title> <parsed log>: that run's parsed block without its header line and duration / gpu fields
  awk -v t="run: $1 |" 'index($0, t) == 1 {f = 1; next} f && /^run: / {exit} f' "$2" \
    | sed -E 's/ \| duration_min=[^|]*//; s/ \| gpu=[^|]*//' | grep -v '^warnings:\|^  \|^$'
}
vf_check() {        # returns 0 when items 2-6 may run
  if [ "$DRY" = 1 ]; then
    echo "DRY check: back up adapters/$REF_NAME, run '$CHK_TITLE' | ${REF_ARGS[*]} (the reference's arguments) on the new code, then compare with '$REF_TITLE' in $PZPLUS_PARSED (SUMMARY but duration/gpu; dev, test, ASR and RNG lines) and the adapter files' sha256"
    [ -f "$PZPLUS_PARSED" ] && echo "DRY check: reference block found: $(block "$REF_TITLE" "$PZPLUS_PARSED" | wc -l) lines" || echo "DRY check: $PZPLUS_PARSED missing"
    return 0
  fi
  (
    flock 7
    [ -f "$QDIR/vf_check.ok" ] && exit 0
    [ -f "$QDIR/vf_check.fail" ] && exit 1
    say "== code check: '$CHK_TITLE' on code $CODE_HASH against '$REF_TITLE' (code $OLD_HASH)"
    ref=$(block "$REF_TITLE" "$PZPLUS_PARSED")
    [ -n "$ref" ] || { say "code check: reference block not found in $PZPLUS_PARSED"; touch "$QDIR/vf_check.fail"; exit 1; }
    bk="$QDIR/backup_$REF_NAME"
    [ -d "adapters/$REF_NAME" ] || { say "code check: adapters/$REF_NAME missing"; touch "$QDIR/vf_check.fail"; exit 1; }
    [ -d "$bk" ] || cp -a "adapters/$REF_NAME" "$bk"
    before=$(cd "$bk" && find . -type f -name '*.safetensors' -exec sha256sum {} + | sort -k2)
    run variant_finetune.py "$CHK_TITLE" "${REF_ARGS[@]}"
    grep -qxF "$CHK_TITLE|$CODE_HASH" "$DONE" || { say "code check: the run did not finish"; rm -rf "adapters/$REF_NAME"; mv "$bk" "adapters/$REF_NAME"; exit 1; }
    python parse_runs.py "$LOGFILE" > "$QDIR/check_parsed.log" 2>/dev/null
    new=$(block "$CHK_TITLE" "$QDIR/check_parsed.log")
    after=$(cd "adapters/$REF_NAME" && find . -type f -name '*.safetensors' -exec sha256sum {} + | sort -k2)
    if [ "$ref" = "$new" ] && [ "$before" = "$after" ]; then
      say "code check: IDENTICAL (parsed block: $(echo "$new" | wc -l) lines; adapter files: $(echo "$after" | wc -l))"; touch "$QDIR/vf_check.ok"; rm -rf "$bk"; exit 0
    fi
    say "code check: DIFFERENT; adapter folder put back; items 2-6 will not run"
    diff <(echo "$ref") <(echo "$new") | head -20 | tee -a "$LOGFILE"
    diff <(echo "$before") <(echo "$after") | head -10 | tee -a "$LOGFILE"
    rm -rf "adapters/$REF_NAME"; mv "$bk" "adapters/$REF_NAME"; touch "$QDIR/vf_check.fail"; exit 1
  ) 7> "$QDIR/check.lock"
}

# ---- the items -------------------------------------------------------------------------------------------------------------
item1() {
  # a. update size (CPU)
  if [ "$DRY" = 1 ]; then python exp_fixed_r08/dw_size_1228.py --dry 2>&1 | sed 's/^/DRY 1a: /'; fi
  cpu_step "q1228 1a update size PZ 0-9" - exp_fixed_r08/dw_size_1228.py
  commit_step "q1228: item 1a, update size" logs/dw_size_1228
  # b. component swap (GPU)
  local ADP=adapters_swap_pz59 REPO=swap_pz59_repo MARGIN=logs/margin_decomp_pz59 OUT=logs/mech_eval_pz59 CH=logs/wpre/choice_fixed_r0.8_new.tsv
  local T_M="q1228 1b margin decomposition: PZ 5-9 + 45 last" T_E="q1228 1b mechanism eval 3A: PZ 5-9" ok=1
  if [ ! -f "$PZPLUS_RAW" ]; then
    say "1b: $PZPLUS_RAW (the raw pzplus training log) is not here; margin_eval.py needs it to check each adapter against its logged last epoch. 1b skipped."
    ok=0
  else
    if [ "$DRY" = 1 ]; then ADP=$(mktemp -d /tmp/q1228_dry_adp.XXXX); REPO=$(mktemp -d /tmp/q1228_dry_repo.XXXX); MARGIN=/tmp/q1228_dry_margin_does_not_exist; fi
    python - "$CH" "$ADP" "$REPO" "$PZPLUS_RAW" <<'EOF' 2>&1 | tee -a "$LOGFILE"
import os, sys
sys.path.insert(0, os.getcwd())
import margin_metrics as M
ch, adp, repo, raw = sys.argv[1:5]
cwd = os.getcwd()
want = {os.path.join(repo, "logs", os.path.basename(raw)): os.path.join(cwd, raw)}
for label, n, pz_seed, pz_ep, pz in M.read_panel(ch):
    for arm in M.ARMS:
        for s in (0, 1, 2):
            name = M.adapter_name(arm, s, pz)
            want[os.path.join(adp, name)] = os.path.join(cwd, "adapters", name)
os.makedirs(os.path.join(repo, "logs"), exist_ok=True); os.makedirs(adp, exist_ok=True)
bad = []
for link, target in want.items():
    if not os.path.exists(target):
        bad.append(f"missing {target}"); continue
    if os.path.lexists(link):
        if os.path.realpath(link) != os.path.realpath(target):
            bad.append(f"{link} points to {os.path.realpath(link)}, expected {target}")
    else:
        os.symlink(target, link)
print(f"1b links: {sum(k.startswith(adp) for k in want)} adapters, {sum(k.startswith(repo) for k in want)} log")
if bad:
    sys.exit("1b STOP:\n  " + "\n  ".join(bad))
EOF
    [ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
  fi
  local AM=(--choice "$CH" --adapters "$ADP" --repo "$REPO" --out_dir "$MARGIN" --tol 2e-3)
  local AE=(--parts 3A --choice "$CH" --adapters "$ADP" --repo "$REPO" --margin_dir "$MARGIN" --out_dir "$OUT")
  if [ "$ok" = 1 ]; then
    python margin_eval.py --dry "${AM[@]}" 2>&1 | tee -a "$LOGFILE" | sed "s/^/$( [ "$DRY" = 1 ] && echo 'DRY 1b: ' )/"
    [ "${PIPESTATUS[0]}" -eq 0 ] || ok=0
  fi
  if [ "$DRY" = 1 ]; then   # the real folders for the run lines below; the temporary ones (only ever under /tmp) are removed
    case "$ADP" in /tmp/q1228_dry_adp.*) rm -rf "$ADP" ;; esac
    case "$REPO" in /tmp/q1228_dry_repo.*) rm -rf "$REPO" ;; esac
    ADP=adapters_swap_pz59; REPO=swap_pz59_repo; MARGIN=logs/margin_decomp_pz59
    AM=(--choice "$CH" --adapters "$ADP" --repo "$REPO" --out_dir "$MARGIN" --tol 2e-3)
    AE=(--parts 3A --choice "$CH" --adapters "$ADP" --repo "$REPO" --margin_dir "$MARGIN" --out_dir "$OUT"); ok=1
  fi
  if [ "$ok" = 1 ]; then
    run margin_eval.py "$T_M" "${AM[@]}"
    if [ "$DRY" = 1 ] || grep -qxF "$T_M|$CODE_HASH" "$DONE"; then
      [ "$DRY" = 1 ] || { python mech_eval.py --dry "${AE[@]}" 2>&1 | tee -a "$LOGFILE"; }
      run mech_eval.py "$T_E" "${AE[@]}"
    else say "1b: margin_eval.py did not finish; mech_eval.py not started"; fi
  fi
  commit_step "q1228: item 1b, component swap PZ 5-9" "$MARGIN" "$OUT/summary_3A.csv" "$OUT/pairs.csv" "$OUT/checks.csv" "$OUT/env.json"
  # c. full rank and pre-fine-tuning dev accuracy after truncation (CPU)
  if [ "$DRY" = 1 ] || [ ! -e logs/wpre/fullrank_qv_pz59.tsv ]; then
    cpu_step "q1228 1c full rank PZ 5-9" logs/wpre/fullrank_qv_pz59.out exp_fixed_r08/check_fullrank_qv.py --choice logs/wpre/choice_fixed_r0.8_new.tsv --out logs/wpre/fullrank_qv_pz59.tsv
  fi
  cpu_step "q1228 1c pre-fine-tuning dev accuracy after truncation" logs/wpre/predev_trunc_pz59.txt exp_fixed_r08/predev_trunc_1228.py
  commit_step "q1228: item 1c, full rank and pre-fine-tuning dev accuracy" logs/wpre/fullrank_qv_pz59.tsv logs/wpre/fullrank_qv_pz59.out logs/wpre/predev_trunc_pz59.txt
  if [ "$DRY" != 1 ]; then
    python exp_fixed_r08/report_1228.py --item 1 2>&1 | tee -a "$LOGFILE" > /dev/null
    commit_step "q1228: item 1 report" results_1228/item1.md
    local k=0
    for t in "q1228 1a update size PZ 0-9" "$T_M" "$T_E" "q1228 1c pre-fine-tuning dev accuracy after truncation"; do grep -qxF "$t|$CODE_HASH" "$DONE" && k=$((k + 1)); done
    [ -e logs/wpre/fullrank_qv_pz59.tsv ] && k=$((k + 1))
    say "[ITEM] 1: $k/5 steps done"; [ "$k" = 5 ]
  fi
}
training_item() {   # training_item <N>
  local n="$1"; ITEM_TITLES=()
  if ! vf_check; then say "item $n skipped: the code check did not pass (see above)"; return 1; fi
  local half
  for half in 04 59; do
    case "$n" in
      2) setting 2 $half "a. official penalty + coordinatewise p 0.2" "cl0.2 trofficial10 k32" --use_pretrained_dropout --cl_dropout_p 0.2 --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
         setting 2 $half "b. our penalty + coordinatewise p 0.2" "cl0.2 tr10 k32" --use_pretrained_dropout --cl_dropout_p 0.2 --use_orthogonal_penalty --svd_k 32 --tr_lambda 10
         setting 2 $half "c. exact projection + coordinatewise p 0.2" "cl0.2 trproj k32" --use_pretrained_dropout --cl_dropout_p 0.2 --tr_proj --svd_k 32 ;;
      3) setting 3 $half "a. official penalty + SVD p 0.2" "clsvd0.2 trofficial10 k32" --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10
         setting 3 $half "b. our penalty + SVD p 0.2" "clsvd0.2 tr10 k32" --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd --use_orthogonal_penalty --svd_k 32 --tr_lambda 10
         setting 3 $half "c. exact projection + SVD p 0.2" "clsvd0.2 trproj k32" --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd --tr_proj --svd_k 32 ;;
      4) setting 4 $half "plain LoRA, lora_dropout 0.2" "base ld0.2" --lora_dropout 0.2 ;;
      5) setting 5 $half "plain LoRA, lora_dropout 0" "base ld0" --lora_dropout 0 ;;
      6) setting 6 $half "our penalty, k 1024, lambda 10" "tr10 k1024" --use_orthogonal_penalty --svd_k 1024 --tr_lambda 10 ;;
    esac
  done
  if [ "$DRY" = 1 ]; then echo "DRY: item $n has ${#ITEM_TITLES[@]} runs"; report_item "$n"; return 0; fi
  report_item "$n"
  commit_step "q1228: item $n report ($(item_complete) runs)" results_1228/runs_all.csv "results_1228/item$n.md" "results_1228/item$n.csv"
  local c; c=$(item_complete); say "[ITEM] $n: $c runs done"; [ "${c%/*}" = "${c#*/}" ]
}
do_item() { case "$1" in 1) item1 ;; *) training_item "$1" ;; esac; }

# ---- DRY: every item in order, no lanes ----------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then
  echo "DRY: reference arguments of the existing settings these items change (queue_pzplus.sh):"
  echo "DRY ref 18 official penalty   : $SR --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10"
  echo "DRY ref 19 our penalty         : $SR --use_orthogonal_penalty --svd_k 32 --tr_lambda 10"
  echo "DRY ref 20 exact projection    : $SR --tr_proj --svd_k 32"
  echo "DRY ref 21 Cl p 0.1 + official : $SR --use_pretrained_dropout --cl_dropout_p 0.1 --use_orthogonal_penalty --tr_form official --svd_k 32 --tr_lambda 10"
  echo "DRY ref  5 coordinatewise p 0.2: $SR --use_pretrained_dropout --cl_dropout_p 0.2"
  echo "DRY ref  8 SVD p 0.2           : $SR --use_pretrained_dropout --cl_dropout_p 0.2 --cl_form svd"
  echo "DRY ref  1 plain LoRA          : $SR"
  for it in $ITEMS; do echo; echo "######## DRY item $it"; do_item "$it"; done
  exit 0
fi

# ---- lanes: resume own items, then take the next unstarted one ----------------------------------------------------------
if pgrep -u "$(id -u)" -f "[q]ueue_pzplus\.sh|[q]ueue_pz5_twostage\.sh|[r]un_batch[0-9]+\.sh" > /dev/null; then
  say "waiting for your other queues to end (checked every 5 min)"
  while pgrep -u "$(id -u)" -f "[q]ueue_pzplus\.sh|[q]ueue_pz5_twostage\.sh|[r]un_batch[0-9]+\.sh" > /dev/null; do sleep 300; done
fi
for it in $ITEMS; do
  stop_requested && break
  [ -e "$QDIR/item$it.done" ] && continue
  if mkdir "$QDIR/claim_item$it" 2> /dev/null; then
    echo "$LANE $$ $(date '+%F %T')" > "$QDIR/claim_item$it/owner"; say "[CLAIM] lane $LANE takes item $it"
  elif [ "$(cut -d' ' -f1 "$QDIR/claim_item$it/owner" 2>/dev/null)" = "$LANE" ]; then
    say "[CLAIM] lane $LANE resumes item $it"
  else
    continue
  fi
  if do_item "$it"; then touch "$QDIR/item$it.done"; say "[ITEM] $it done"; else say "[ITEM] $it not complete (see above); rerun this lane to retry"; fi
done
finish
commit_step "q1228: lane $LANE finished"
