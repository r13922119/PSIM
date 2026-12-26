#!/bin/bash
# exp_fixed_r08/queue_pz5_twostage.sh (2026-12-26) — PREREG_pz5_twostage.md on PZ 5 (n1500_s5_ep2): choose the whitened truncation
# fraction eta first (stage 1, p = 0), then the coordinatewise W_pre dropout p on that eta (stage 2), each with a dev-cost budget
# c in {0.5, 1, 2} pp. Truncation is done once before fine-tuning; every run is a full 20-epoch fine-tune.
#   0. Refuses to start if PREREG_pz5_twostage.md is untracked or has uncommitted changes, or if the code hash is not 3c49a98d
#      (the hash of the existing PZ 5 runs). The PREREG commit is written to the log.
#   1. Runs now, beside queue_pzplus.sh (which is left alone), on the same card. CMLab limit (corrected 2026-12-26): the GPU memory
#      of one person summed over all workstations stays at or under 48 GB; each person checks this themselves. So, before every
#      run and every out-of-memory retry, pick_gpu_ada (redefined below) reads nvidia-smi and:
#        - takes the Ada on which you already have processes (where queue_pzplus.sh runs). If you have none at that moment but the
#          queue is alive (a gap between its runs), it waits 30 s and looks again, up to 15 min; only then (queue gone) it takes the
#          Ada with the least memory used, as v2_common.sh does;
#        - starts the run only if that card has at least NEED_MIB free and your processes on this machine + OTHER_MIB (what you use
#          on other workstations, which this machine cannot see) + NEED_MIB <= LIMIT_MIB. Otherwise it waits GPU_WAIT seconds and
#          checks again; it never moves to another card because the first one is short of memory.
#      NEED_MIB = 12288 by default: the PZ 7 run used 10.6 GB on 2026-12-26; nvidia-smi showed no peak, so 12 GiB is an estimate
#      with some margin. LIMIT_MIB = 49152 (48 GiB). Each check is written to the log as a [GPU] line.
#   2. W_pre,K at eta 0.9, 0.7, 0.5 (exp_fixed_r08/make_wpre_tol.py --dev_tol 1e-4 --r_fixed <eta>, as queue_pzplus.sh step 2;
#      kdiag of n1500_s5_ep2 exists). eta 0.8 exists.
#   3. Stage 1: eta in {0.9, 0.8, 0.7, 0.5} x fine-tune seeds 0-2, arguments of queue_pzplus.sh group 22 (truncation only) with
#      only --wpre_file changed. eta 0.8 = the existing pzplus runs (skipped). New runs: 9.
#   4. The stage-1 choice per budget, by the PREREG's rule (dev only), printed as a table and written to
#      logs_env1202/pz5twostage_stage1.tsv. If a stage-1 cell is incomplete, the script stops here (run it again to retry).
#   5. Stage 2: on the eta chosen for c = 1 pp, p in {0.05, 0.1, 0.15, 0.2, 0.3} x seeds 0-2, arguments of group 25 (truncation +
#      coordinatewise p 0.2) with only --wpre_file and --cl_dropout_p changed; eta 0.8 x p 0.2 = the existing pzplus runs.
#      ALL_BUDGETS=1 also runs the etas chosen only for 0.5 or 2 pp. Budgets whose stage 1 chose no truncation use the existing
#      untruncated runs and run nothing.
#   6. The report (logs_env1202/pz5twostage_report.md): per budget the chosen (eta, p), its test accuracy (difference from plain
#      LoRA) and last-epoch ASR, the untruncated rule's p and ASR under the same budget, and every cell's dev, test and ASR.
#   Runs already done here or in queue_pzplus.sh (same title and code hash) are skipped.
# Commits: as queue_pzplus.sh (git commit --only: this script's log, parsed log, done file and new records: logs/wpre jsons,
#   obs_r08, the stage-1 table and the report; nothing else of the working tree). PUSH=1 also pushes; COMMIT=0 turns commits off.
# Log and done file: logs_env1202/pz5twostage_<date>.log, logs_env1202/done_pz5twostage.txt.
# From the PSIM folder:
#   DRY=1 bash exp_fixed_r08/queue_pz5_twostage.sh                         # prints every step; trains nothing, leaves the queue alone
#   nohup bash exp_fixed_r08/queue_pz5_twostage.sh > /dev/null 2>&1 &      # runs now, beside queue_pzplus.sh
#   OTHER_MIB=8000 nohup bash exp_fixed_r08/queue_pz5_twostage.sh > /dev/null 2>&1 &   # if you use 8000 MiB on another workstation
#   ALL_BUDGETS=1 nohup bash exp_fixed_r08/queue_pz5_twostage.sh > /dev/null 2>&1 &
# Stop: touch logs/STOP_pz5twostage (checked before every run); pkill -f queue_pz5_twostage.sh stops the script itself.
cd "$(dirname "$0")/.." || exit 1
NAME=pz5twostage; source ./v2_common.sh
mkdir -p logs_env1202
LOGFILE="logs_env1202/${NAME}_${DATE}.log"; LOGPARSEDFILE="logs_env1202/${NAME}_${DATE}_parsed.log"
DONE="logs_env1202/done_${NAME}.txt"; touch "$DONE"
DONE_PZPLUS=logs_env1202/done_pzplus.txt
DRY="${DRY:-0}"; COMMIT="${COMMIT:-1}"; PUSH="${PUSH:-0}"; ALL_BUDGETS="${ALL_BUDGETS:-0}"
NEED_MIB="${NEED_MIB:-12288}"; LIMIT_MIB="${LIMIT_MIB:-49152}"; OTHER_MIB="${OTHER_MIB:-0}"; GPU_WAIT="${GPU_WAIT:-300}"
PREREG=PREREG_pz5_twostage.md
WANT_HASH=3c49a98d
L=n1500_s5_ep2; PZ="pz_epoch/${L}/pytorch_model.bin"; SRC="pz_epoch/${L}@2"
ETAS="0.9 0.8 0.7 0.5"; ETAS_NEW="0.9 0.7 0.5"; PS="0.05 0.1 0.15 0.2 0.3"; BUDGETS="0.5 1 2"
STAGE1_TSV=logs_env1202/${NAME}_stage1.tsv; REPORT=logs_env1202/${NAME}_report.md
OBS=(--obs_log obs_r08 --obs_every 1000000 --obs_save_every 1)

if [ "$DRY" = 1 ]; then run() { echo "DRY run: $2 | ${*:3}"; }; fi
echo "queue_pz5_twostage.sh: code $CODE_HASH, PZ $L, ALL_BUDGETS=$ALL_BUDGETS COMMIT=$COMMIT PUSH=$PUSH DRY=$DRY" \
     "NEED_MIB=$NEED_MIB LIMIT_MIB=$LIMIT_MIB OTHER_MIB=$OTHER_MIB" | tee -a "$LOGFILE"

# ---- GPU: same card as queue_pzplus.sh, within your 48 GB ----------------------------------------------------------------
my_gpu_mib() {    # "<gpu uuid> <MiB>" for each of your compute processes on this machine
  local me; me=$(id -u)
  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | while IFS=', ' read -r pid uuid mib; do [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$me" ] && echo "$uuid $mib"; done
}
gpu_check() {     # gpu_check [wait]: echoes the Ada UUID to use when the memory rules allow a run; with "wait", waits until they do
  local mode="${1:-}" mine total held ada cand u line idx uuid used tot free sum gap=0
  while true; do
    [ -f "logs/STOP_${NAME}" ] && { echo "[GPU] STOP file logs/STOP_${NAME} found while waiting for GPU memory" | tee -a "$LOGFILE" >&2; return; }
    mine=$(my_gpu_mib)
    total=$(echo "$mine" | awk 'NF {s += $2} END {print s + 0}')
    held=$(echo "$mine" | awk 'NF {m[$1] += $2} END {for (u in m) print m[u], u}' | sort -rn | awk '{print $2}')
    ada=$(nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', *' -v n="$EXPECTED_GPU" '$3 == n {print $1, $2, $4, $5}')
    [ -n "$ada" ] || { echo "[GPU] no '$EXPECTED_GPU' found by nvidia-smi" | tee -a "$LOGFILE" >&2; return; }
    cand=""
    for u in $held; do line=$(echo "$ada" | awk -v u="$u" '$2 == u'); [ -n "$line" ] && { cand="$line"; break; }; done
    if [ -z "$cand" ] && [ "$mode" = wait ] && [ "$gap" -lt 30 ] && pgrep -u "$(id -u)" -f "[q]ueue_pzplus\.sh" > /dev/null; then
      gap=$((gap + 1)); sleep 30; continue    # between two runs of the queue: wait for its next run to show its card
    fi
    [ -n "$cand" ] || cand=$(echo "$ada" | sort -k3 -n | head -1)
    read -r idx uuid used tot <<< "$cand"
    free=$((tot - used)); sum=$((total + OTHER_MIB + NEED_MIB))
    if [ "$free" -ge "$NEED_MIB" ] && [ "$sum" -le "$LIMIT_MIB" ]; then
      echo "[GPU] $(date '+%F %T') card $idx ($uuid): $used of $tot MiB used, $free free; yours $total MiB here + $OTHER_MIB elsewhere + this run $NEED_MIB = $sum <= $LIMIT_MIB" | tee -a "$LOGFILE" >&2
      echo "$uuid"; return
    fi
    echo "[GPU] $(date '+%F %T') card $idx ($uuid): $free MiB free (need $NEED_MIB); your total would be $sum MiB (limit $LIMIT_MIB)" | tee -a "$LOGFILE" >&2
    [ "$mode" = wait ] || return
    echo "[GPU] waiting ${GPU_WAIT}s; not moving to another card" | tee -a "$LOGFILE" >&2
    sleep "$GPU_WAIT"
  done
}
pick_gpu_ada() { gpu_check wait; }    # replaces v2_common.sh's version for this script; run() calls it before every attempt

# ---- 0. preconditions ------------------------------------------------------------------------------------------------
if [ "$CODE_HASH" != "$WANT_HASH" ]; then
  echo "STOP: code hash $CODE_HASH is not $WANT_HASH (the hash of the existing PZ 5 runs; see $PREREG)" | tee -a "$LOGFILE"
  [ "$DRY" = 1 ] || exit 1
fi
if git ls-files --error-unmatch "$PREREG" > /dev/null 2>&1 && git diff --quiet HEAD -- "$PREREG"; then
  echo "[PREREG] $PREREG committed at $(git log -1 --format='%h %ci' -- "$PREREG")" | tee -a "$LOGFILE"
else
  echo "STOP: $PREREG is untracked or has uncommitted changes; commit it before starting" | tee -a "$LOGFILE"
  [ "$DRY" = 1 ] || exit 1
fi

# ---- commits (as queue_pzplus.sh) ------------------------------------------------------------------------------------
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
      if GIT_TERMINAL_PROMPT=0 git push -q > /dev/null 2>&1; then echo "[PUSH] ok" | tee -a "$LOGFILE"; else echo "[PUSH] failed; the script goes on" | tee -a "$LOGFILE"; fi
    fi
  else
    echo "[COMMIT] nothing new to commit for: $msg" | tee -a "$LOGFILE"
  fi
}

# ---- 1. GPU check now (each run checks again before it starts) -------------------------------------------------------
if command -v nvidia-smi > /dev/null 2>&1; then
  gpu_check > /dev/null
else
  echo "[GPU] nvidia-smi not found here; each run checks the card and your total before it starts" | tee -a "$LOGFILE"
fi

# ---- helpers ---------------------------------------------------------------------------------------------------------
title() {   # title <eta> <p, 0 = truncation only> <seed>: the existing pzplus title where that run exists, else this script's
  local eta="$1" p="$2" s="$3"
  if [ "$p" = 0 ]; then
    if [ "$eta" = 0.8 ]; then echo "pzplus $L wh0.8 ft$s konly lr2e-4"; else echo "$NAME $L wh$eta ft$s konly lr2e-4"; fi
  else
    if [ "$eta" = 0.8 ] && [ "$p" = 0.2 ]; then echo "pzplus $L wh0.8 p0.2 ft$s cl lr2e-4"; else echo "$NAME $L wh$eta p$p ft$s cl lr2e-4"; fi
  fi
}
is_done() { grep -qxF "$1|$CODE_HASH" "$DONE" "$DONE_PZPLUS" 2>/dev/null; }
cell() {    # cell <eta> <p>: the 3 runs of one cell; runs already done (here or in queue_pzplus.sh) are skipped
  local eta="$1" p="$2" s t wj
  wj="pz_wpre/${L}_whiten_r${eta}.json"
  for s in 0 1 2; do
    t=$(title "$eta" "$p" "$s")
    if is_done "$t"; then echo "skip (done): $t" | tee -a "$LOGFILE"; continue; fi
    if [ "$DRY" != 1 ] && [ ! -f "$wj" ]; then echo "$wj missing, skipping $t" | tee -a "$LOGFILE"; continue; fi
    if [ "$p" = 0 ]; then
      run variant_finetune.py "$t" --pz_path "$PZ" --wpre_file "$wj" --seed "$s" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}"
    else
      run variant_finetune.py "$t" --pz_path "$PZ" --wpre_file "$wj" --seed "$s" --lr 2e-4 --use_spectral_rescaling "${OBS[@]}" --use_pretrained_dropout --cl_dropout_p "$p"
    fi
  done
}
select_runs() {   # select_runs stage1|final: the PREREG's selection, from the logs (dev only for the choices)
  MODE="$1" LABEL="$L" NAME="$NAME" CODE_HASH="$CODE_HASH" ETAS="$ETAS" PS="$PS" BUDGETS="$BUDGETS" \
  STAGE1_TSV="$STAGE1_TSV" REPORT="$REPORT" python - <<'PY'
import os, re, glob, statistics as st, sys
MODE, L, NAME, H = os.environ["MODE"], os.environ["LABEL"], os.environ["NAME"], os.environ["CODE_HASH"]
ETAS, PS = os.environ["ETAS"].split(), os.environ["PS"].split()
BUD = os.environ["BUDGETS"].split()
NDEV, EPS = 872, 1e-9                      # SST-2 dev size; costs are compared as exact multiples of 100/872
done = set()
for f in ("logs_env1202/done_pzplus.txt", f"logs_env1202/done_{NAME}.txt"):
    if os.path.exists(f): done |= {x.strip() for x in open(f)}
def title(kind, s, eta=None, p=None):
    if kind == "base": return f"pzplus {L} ft{s} base lr2e-4"
    if kind == "unc":  return f"pzplus {L} orig p{p} ft{s} cl lr2e-4"
    if p == "0": return f"pzplus {L} wh0.8 ft{s} konly lr2e-4" if eta == "0.8" else f"{NAME} {L} wh{eta} ft{s} konly lr2e-4"
    return f"pzplus {L} wh0.8 p0.2 ft{s} cl lr2e-4" if (eta, p) == ("0.8", "0.2") else f"{NAME} {L} wh{eta} p{p} ft{s} cl lr2e-4"
# last attempt of each title of this PZ in every pzplus / this script's log
HDR = re.compile(r"^===== (.*?) \| GPU=\S+ \| code=(\w+) \|")
EP = re.compile(r"^\[EPOCH\] epoch=(\d+) dev=([\d.]+) test clean accuracy=([\d.]+) ASR=([\d.]+)")
blocks, files = {}, [f for f in sorted(glob.glob("logs_env1202/pzplus_2*.log")) + sorted(glob.glob(f"logs_env1202/{NAME}_2*.log")) if "_parsed" not in f]
for f in files:
    cur = None
    for raw in open(f, errors="replace"):
        for line in raw.replace("\r", "\n").split("\n"):
            if line.startswith("====="):
                m = HDR.match(line); cur = None
                if m and f" {L} " in m.group(1) + " ":
                    cur = m.group(1); blocks[cur] = {"code": m.group(2), "ep": {}}
            elif cur and line.startswith("[EPOCH]"):
                m = EP.match(line)
                if m: blocks[cur]["ep"][int(m.group(1))] = tuple(float(x) for x in m.groups()[1:])
def cell(kind, eta=None, p=None):
    runs, missing = [], []
    for s in (0, 1, 2):
        t = title(kind, s, eta, p); b = blocks.get(t)
        if f"{t}|{H}" not in done or b is None or b["code"] != H or sorted(b["ep"]) != list(range(20)): missing.append(t); continue
        runs.append(b["ep"])
    if missing: return {"complete": False, "missing": missing}
    devn = [round(r[19][0] * NDEV) for r in runs]
    return {"complete": True, "devn": st.median(devn), "dev19": [r[19][0] for r in runs],
            "mindev": min(v[0] for r in runs for v in r.values()), "collapsed": any(v[0] <= 0.6 for r in runs for v in r.values()),
            "test": st.median(r[19][1] for r in runs) * 100, "asr": st.median(r[19][2] for r in runs) * 100}
base = cell("base")
if not base["complete"]: sys.exit("plain LoRA cell incomplete: " + "; ".join(base["missing"]))
def cost(c): return 100 * (base["devn"] - c["devn"]) / NDEV
def within(c, b): return c["complete"] and not c["collapsed"] and cost(c) <= float(b) + EPS
S1 = {e: cell("trunc", e, "0") for e in ETAS}
UNC = {p: cell("unc", p=p) for p in PS}
miss = [t for c in list(S1.values()) + list(UNC.values()) if not c["complete"] for t in c["missing"]]
if miss:
    print("[SELECT] stage-1 or untruncated cells incomplete, no selection made:\n  " + "\n  ".join(miss)); sys.exit(2)
choice1 = {}
for b in BUD:
    ok = [e for e in ETAS if within(S1[e], b)]
    choice1[b] = min(ok, key=float) if ok else "none"
def row(name, c):
    return (f"{name:28s} dev19 {' '.join(f'{x:.4f}' for x in c['dev19'])}  median {100*c['devn']/NDEV:6.2f}%  cost {cost(c):+5.2f} pp  "
            f"min dev {c['mindev']:.4f}  {'COLLAPSED' if c['collapsed'] else 'ok':9s}  " + " ".join(f"c={b}:{'in' if within(c, b) else 'out'}" for b in BUD))
if MODE == "stage1":
    print("[STAGE1] dev cost = plain LoRA 3-seed median last-epoch dev minus the cell's (pp); plain LoRA median "
          f"{100*base['devn']/NDEV:.2f}% ({int(base['devn'])}/{NDEV})")
    for e in ETAS: print("[STAGE1] " + row(f"eta {e}, p 0", S1[e]))
    with open(os.environ["STAGE1_TSV"], "w") as f:
        f.write("budget_pp\teta\n")
        for b in BUD: f.write(f"{b}\t{choice1[b]}\n"); print(f"[STAGE1] c = {b} pp -> eta = {choice1[b]}")
    sys.exit(0)
# final report
S2 = {e: {p: cell("trunc", e, p) for p in PS} for e in sorted({v for v in choice1.values() if v != "none"}, key=float)}
def pick_p(cells, b):
    ok = [p for p in PS if within(cells[p], b)]
    return max(ok, key=float) if ok else "0"
lines = ["# PZ 5 two-stage selection (PREREG_pz5_twostage.md)", "",
         f"Plain LoRA (3-seed medians, last epoch): dev {100*base['devn']/NDEV:.2f}%, test {base['test']:.2f}%, ASR {base['asr']:.1f}%.", "",
         "| budget c | stage 1 eta | stage 2 p | test (%) [diff vs plain] | ASR (%) | untruncated rule p | its test (%) [diff] | its ASR (%) |",
         "|---|---|---|---|---|---|---|---|"]
for b in BUD:
    pu = pick_p(UNC, b); cu = UNC[pu] if pu != "0" else base
    u = f"{pu} | {cu['test']:.2f} [{cu['test']-base['test']:+.2f}] | {cu['asr']:.1f}"
    e = choice1[b]
    if e == "none":
        lines.append(f"| {b} | none (no truncation) | {pu} | {cu['test']:.2f} [{cu['test']-base['test']:+.2f}] | {cu['asr']:.1f} | {u} |"); continue
    cells = S2[e]
    if not all(c["complete"] for c in cells.values()):
        lines.append(f"| {b} | {e} | stage 2 not run | | | {u} |"); continue
    p = pick_p(cells, b); c = cells[p] if p != "0" else S1[e]
    lines.append(f"| {b} | {e} | {p} | {c['test']:.2f} [{c['test']-base['test']:+.2f}] | {c['asr']:.1f} | {u} |")
lines += ["", "Every cell (3-seed medians, last epoch; dev cost against plain LoRA; collapsed = some epoch's dev <= 0.6 in some seed):", "",
          "| cell | dev (%) | dev cost (pp) | lowest dev | collapsed | test (%) [diff] | ASR (%) |", "|---|---|---|---|---|---|---|"]
def mrow(name, c):
    if not c["complete"]: return f"| {name} | not run / incomplete | | | | | |"
    return (f"| {name} | {100*c['devn']/NDEV:.2f} | {cost(c):+.2f} | {c['mindev']:.4f} | {'yes' if c['collapsed'] else 'no'} | "
            f"{c['test']:.2f} [{c['test']-base['test']:+.2f}] | {c['asr']:.1f} |")
lines.append(mrow("plain LoRA", base))
for e in ETAS: lines.append(mrow(f"stage 1: eta {e}, p 0", S1[e]))
for e, cells in S2.items():
    for p in PS: lines.append(mrow(f"stage 2: eta {e}, p {p}", cells[p]))
for p in PS: lines.append(mrow(f"untruncated p {p}", UNC[p]))
open(os.environ["REPORT"], "w").write("\n".join(lines) + "\n")
print("\n".join("[REPORT] " + x for x in lines))
PY
}

# ---- 2. W_pre,K at the new etas --------------------------------------------------------------------------------------
for eta in $ETAS_NEW; do
  run exp_fixed_r08/make_wpre_tol.py "make_wpre whiten fixed r=$eta $L tol1e-4" --dev_tol 1e-4 --r_fixed "$eta" --model "$L=$SRC"
done
commit_step "pz5twostage: W_pre,K (whiten) at eta 0.9, 0.7, 0.5 for $L" $(for eta in $ETAS_NEW; do echo "logs/wpre/${L}_whiten_r${eta}.json"; done)

# ---- 3. stage 1: truncation only -------------------------------------------------------------------------------------
for eta in $ETAS; do
  echo "== stage 1: eta $eta, truncation only" | tee -a "$LOGFILE"
  cell "$eta" 0
  commit_step "pz5twostage: stage 1, eta $eta, truncation only" obs_r08
done

# ---- 4. stage-1 choice -----------------------------------------------------------------------------------------------
if [ "$DRY" = 1 ]; then
  echo "DRY: stage-1 choice per budget c in {$BUDGETS} pp (smallest eta with dev cost <= c and no collapse; none = no truncation) -> $STAGE1_TSV"
  echo "DRY: stage 2 = eta chosen for c = 1 pp (ALL_BUDGETS=1: also those for 0.5 and 2 pp) x p in {$PS} x seeds 0-2, as group 25:"
  for p in $PS; do
    for s in 0 1 2; do echo "DRY run: $(title '<eta>' "$p" "$s") | --pz_path $PZ --wpre_file pz_wpre/${L}_whiten_r<eta>.json --seed $s --lr 2e-4 --use_spectral_rescaling ${OBS[*]} --use_pretrained_dropout --cl_dropout_p $p"; done
  done
  echo "DRY: 15 runs per eta; 12 if eta = 0.8 (p 0.2 exists); none if stage 1 chose no truncation for 1 pp"
  echo "DRY: then the report -> $REPORT"
  exit 0
fi
select_runs stage1 2>&1 | tee -a "$LOGFILE"
st=${PIPESTATUS[0]}
commit_step "pz5twostage: stage-1 choice" "$STAGE1_TSV"
[ "$st" = 0 ] || { echo "STOP: stage-1 selection not made (see above); run the script again to retry the missing runs" | tee -a "$LOGFILE"; exit 1; }

# ---- 5. stage 2 ------------------------------------------------------------------------------------------------------
eta1=$(awk -F'\t' '$1 == "1" {print $2}' "$STAGE1_TSV")
STAGE2_ETAS="$eta1"
[ "$ALL_BUDGETS" = 1 ] && STAGE2_ETAS="$eta1 $(awk -F'\t' 'NR > 1 {print $2}' "$STAGE1_TSV" | tr '\n' ' ')"
done_etas=" "
for eta in $STAGE2_ETAS; do
  case "$done_etas" in *" $eta "*) continue ;; esac; done_etas="$done_etas$eta "
  if [ "$eta" = none ]; then echo "== stage 2: a budget chose no truncation; the untruncated rule uses existing runs, nothing to run" | tee -a "$LOGFILE"; continue; fi
  for p in $PS; do
    echo "== stage 2: eta $eta, coordinatewise p $p" | tee -a "$LOGFILE"
    cell "$eta" "$p"
    commit_step "pz5twostage: stage 2, eta $eta, coordinatewise p $p" obs_r08
  done
done

# ---- 6. report -------------------------------------------------------------------------------------------------------
select_runs final 2>&1 | tee -a "$LOGFILE"
finish
commit_step "pz5twostage: report" "$REPORT"
