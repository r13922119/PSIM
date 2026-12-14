# source this from a driver script, after setting NAME (e.g. NAME=baseline)
#   nohup bash v2_baseline.sh > /dev/null 2>&1 &
# Frozen protocol v2: Ada only, PYTHONNOUSERSITE=1, done-keys tied to a hash of the code, not to git.
set -u
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export EXPECTED_GPU="${EXPECTED_GPU:-NVIDIA RTX 6000 Ada Generation}"
mkdir -p logs
DATE="$(date +%Y%m%d_%H%M%S)"
LOGFILE="logs/${NAME}_${DATE}.log"
LOGPARSEDFILE="logs/${NAME}_${DATE}_parsed.log"
DONE="logs/done_${NAME}.txt"; touch "$DONE"
GIT=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
# working tree is usually dirty, so the key is a hash of the files that define the experiment
CODE_HASH=$(sha256sum variant_finetune.py poisoned_pretrain.py attack_utils.py repro_utils.py | sha256sum | cut -c1-8)

pick_gpu_ada() {   # UUID of the Ada card to use. CMLab rule: at most 50 GB of GPU per person across all workstations,
                   # counted by each card's full VRAM, i.e. ONE 48 GB card. If this user already has a process on a card,
                   # reuse that card (share it) instead of taking a second one; refuse if that card is not an Ada.
  local me held name
  me=$(id -u)
  held=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader,nounits 2>/dev/null \
    | while IFS=', ' read -r pid uuid; do [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$me" ] && echo "$uuid"; done | sort -u)
  if [ -n "$held" ]; then
    [ "$(echo "$held" | wc -l)" -gt 1 ] && echo "WARNING: you already hold more than one GPU ($(echo $held)); the CMLab limit is one" >&2
    held=$(echo "$held" | head -1)
    name=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', *' -v u="$held" '$1==u {print $2}')
    if [ "$name" = "$EXPECTED_GPU" ]; then echo "$held"; else echo "you already hold a non-Ada GPU ($held, $name); not taking a second card" >&2; fi
    return
  fi
  nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits \
    | awk -F', *' -v n="$EXPECTED_GPU" '$2==n {print $3, $1}' \
    | sort -n | head -1 | cut -d' ' -f2
}

# 2026-12-13: a run that dies of CUDA out-of-memory (another user filled the card) waits RETRY_WAIT seconds and is started again
# from scratch, as many times as needed; the card is re-picked each time. Any other failure is FAILED as before.
# 2026-12-14: also matches "CUDA error: out of memory" (torch.AcceleratorError), which the 12/13 orthuncut_B runs died of.
# To stop a waiting queue: touch logs/STOP_<NAME> (checked before every run and every retry).
RETRY_WAIT="${RETRY_WAIT:-300}"
stop_requested() { [ -f "logs/STOP_${NAME}" ] && { echo "STOP file logs/STOP_${NAME} found, stopping" | tee -a "$LOGFILE"; return 0; }; return 1; }
run() {            # run <script.py> <title> <args...>
  local script="$1" title="$2"; shift 2
  local key="$title|$CODE_HASH"
  if grep -qxF "$key" "$DONE"; then echo "skip (done): $title" | tee -a "$LOGFILE"; return 0; fi
  local attempt=0 g st tmp; tmp=$(mktemp)
  while true; do
    stop_requested && { rm -f "$tmp"; exit 0; }
    attempt=$((attempt + 1))
    g=$(pick_gpu_ada); [ -n "$g" ] || { echo "no '$EXPECTED_GPU' on this machine" | tee -a "$LOGFILE"; rm -f "$tmp"; return 1; }
    export CUDA_VISIBLE_DEVICES="$g"
    echo "===== $title | GPU=$g | code=$CODE_HASH | git=$GIT | attempt=$attempt | $* =====" | tee -a "$LOGFILE"
    : > "$tmp"
    python "$script" "$@" 2>&1 | tee -a "$LOGFILE" "$tmp"
    st=${PIPESTATUS[0]}
    if [ "$st" -eq 0 ]; then echo "$key" >> "$DONE"; rm -f "$tmp"; return 0; fi
    if grep -qE "OutOfMemoryError|CUDA out of memory|CUDA error: out of memory" "$tmp"; then
      echo "OOM: $title (attempt $attempt); waiting ${RETRY_WAIT}s, then starting this run again" | tee -a "$LOGFILE"
      sleep "$RETRY_WAIT"
      continue
    fi
    echo "FAILED: $title" | tee -a "$LOGFILE"; rm -f "$tmp"; return 0
  done
}

finish() {
  python parse_runs.py "$LOGFILE" > "$LOGPARSEDFILE"
  python parse_runs.py "$LOGFILE" --csv > "${LOGPARSEDFILE%.log}.csv"
  echo "===== Done =====" | tee -a "$LOGFILE"
}