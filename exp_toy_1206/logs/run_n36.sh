#!/bin/bash
cd /home/claude/n36/exp_toy_1206
for phi in relu gelu tanh; do
  echo "=== $phi start $(date '+%F %T')"
  python3 ch4.py main --seeds 20 --steps 60000 --decay 10000 --every 10000 --phis $phi --nres 36 --psi_from8 --tag _n36 > logs/main_${phi}_n36.log 2>&1
  echo "=== $phi exit $? $(date '+%F %T')"
done
