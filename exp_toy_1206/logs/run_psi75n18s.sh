#!/bin/bash
cd /home/claude/n18/exp_toy_1206
echo "=== tanh start $(date '+%F %T')"
python3 ch4.py main --seeds 20 --steps 60000 --decay 10000 --every 10000 --phis tanh --nres 18 --nshared 18 --psi 75 --res_effect 0.2334 --base_auto --tag _psi75n18s > logs/main_tanh_psi75n18s.log 2>&1
echo "=== tanh exit $? $(date '+%F %T')"
