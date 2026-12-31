#!/bin/bash
# exp_fixed_r08/run_icpt_flat_1231.sh (2026-12-31): launcher for icpt_flat_1231.py (evaluation only; commits nothing).
#   cd <PSIM folder>
#   bash exp_fixed_r08/run_icpt_flat_1231.sh --dry      # plan, memory estimate and the GPU check below; starts nothing
#   nohup bash exp_fixed_r08/run_icpt_flat_1231.sh > /dev/null 2>&1 &
# GPU (request 2026-12-31 19:29): the card this user's GPU processes are on (the localization queue's, queue_loc_1230.sh), never a
# second card; if this user has no GPU process right now, v2_common.sh's pick_gpu_ada picks one Ada (the queue's next GPU step then
# shares it: pick_gpu_ada reuses the card a user already holds). Before starting:
#   this user's GPU memory now (all of this user's processes on that card) + the measurement's estimate <= LIMIT_GB (default 50), and
#   the card's free memory >= the estimate + 1 GiB;
# otherwise it stops and says why. Other arguments are passed to the python script (e.g. --batch_size 4).
cd "$(dirname "$0")/.." || exit 1
NAME=icptflat1231
source v2_common.sh
LIMIT_GB="${LIMIT_GB:-50}"
DRY=0; ARGS=()
for x in "$@"; do if [ "$x" = "--dry" ]; then DRY=1; else ARGS+=("$x"); fi; done
say() { echo "$*" | tee -a "$LOGFILE"; }

say "===== icpt_flat_1231 | git=$GIT | dry=$DRY | ${ARGS[*]-} ====="
out=$(python exp_fixed_r08/icpt_flat_1231.py --dry ${ARGS[@]+"${ARGS[@]}"} 2>&1); st=$?
echo "$out" | tee -a "$LOGFILE"
[ "$st" -eq 0 ] || { say "stopped: the plan check failed (above)"; exit 1; }
est=$(echo "$out" | awk '$1 == "[MEM]" && $2 == "estimate_mib" {print $3}')
[ -n "$est" ] || { say "stopped: no memory estimate in the plan output"; exit 1; }

# ---- GPU check
me=$(id -u)
queue=$(pgrep -f "[q]ueue_loc_1230\.sh" | head -1)
if [ -n "$queue" ]; then say "[GPU] queue_loc_1230.sh: running, pid $queue"; else say "[GPU] queue_loc_1230.sh: not running"; fi
mine=$(nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null \
  | while IFS=', ' read -r pid used uuid; do [ -n "$pid" ] && [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$me" ] && echo "$pid $used $uuid"; done)
idx_of() { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', *' -v u="$1" '$2==u {print $1}'; }
in_queue() { local p="$1"; while [ -n "$p" ] && [ "$p" -gt 1 ]; do [ "$p" = "$queue" ] && { echo "queue"; return; }; p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); done; echo "not the queue"; }
if [ -n "$mine" ]; then
  say "[GPU] your GPU processes now:"
  while read -r pid used uuid; do
    say "      pid $pid  GPU $(idx_of "$uuid")  ${used} MiB  ($(in_queue "$pid"))  $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-120)"
  done <<< "$mine"
else
  say "[GPU] you have no GPU process right now"
fi
cards=$(echo "$mine" | awk 'NF {print $3}' | sort -u)
ncards=$(echo "$cards" | grep -c .)
if [ "$ncards" -gt 1 ]; then say "stopped: you hold $ncards cards now ($(echo $cards)); not adding to that"; exit 1; fi
if [ "$ncards" -eq 1 ]; then uuid="$cards"; used_me=$(echo "$mine" | awk '{s += $2} END {print s + 0}')
else uuid=$(pick_gpu_ada); used_me=0; fi
[ -n "$uuid" ] || { say "stopped: no '$EXPECTED_GPU' found"; exit 1; }
read -r name total used <<< "$(nvidia-smi --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader,nounits \
  | awk -F', *' -v u="$uuid" '$1==u {gsub(/ /, "_", $2); print $2, $3, $4}')"
name=${name//_/ }
[ "$name" = "$EXPECTED_GPU" ] || { say "stopped: card $uuid is '$name', not '$EXPECTED_GPU'"; exit 1; }
free=$((total - used)); limit=$((LIMIT_GB * 1024)); after=$((used_me + est))
say "[GPU] card GPU $(idx_of "$uuid") ($name): $used of $total MiB in use (all users), $free MiB free"
say "[GPU] yours now $used_me MiB + this measurement about $est MiB = $after MiB; limit ${LIMIT_GB} GB = $limit MiB"
if [ "$after" -gt "$limit" ]; then say "stopped: $after MiB would be over the limit"; exit 1; fi
if [ "$((est + 1024))" -gt "$free" ]; then say "stopped: the card has $free MiB free, the measurement needs about $est MiB + 1 GiB"; exit 1; fi
if [ "$DRY" -eq 1 ]; then say "[GPU] ok; dry run, nothing started"; exit 0; fi

export CUDA_VISIBLE_DEVICES="$uuid"
say "[GPU] starting on GPU $(idx_of "$uuid")"
python exp_fixed_r08/icpt_flat_1231.py ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee -a "$LOGFILE"
exit "${PIPESTATUS[0]}"
