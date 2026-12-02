#!/usr/bin/env python3
"""exp_fixed_r08/compare_version.py — after step 1 of run_batch1.sh: does the current variant_finetune.py reproduce the older
code's numbers for PZ s0, seed 0, truncation only (r = 0.8)?  Reads logs/*.log only.  Run from the PSIM folder:
    python -I exp_fixed_r08/compare_version.py
Reads logs/*.log (the old run) and logs_env1202/*.log (where move_to_env1202.sh puts the 2026-12-02 runs), so it works before
and after the move.
Prints every completed run of that name with its code hash (from the run's ===== header) and whether all of them have identical
per-epoch dev, test, ASR and identical SUMMARY fields (duration_min and gpu ignored).
IDENTICAL  -> the s0/s4 runs of the non-projection arms made with the old code can be kept.
DIFFERENT  -> those runs must be redone with the current code (13 arms x 6 runs); do not mix the two in one comparison.
"""
import os, re, sys
sys.path.insert(0, os.getcwd())
import ft_logs as F
NAME = F.exp_name(0, "pz_epoch/n1500_s0_ep2/pytorch_model.bin", wtag="wh0.8")
import glob
R = F.runs(F.all_logs(".") + sorted(glob.glob("logs_env1202/*.log")))
done = [r for r in R.get(NAME, []) if r["summary"] is not None and len(r["epochs"]) == 20]
print(NAME)
if len(done) < 2:
    sys.exit(f"only {len(done)} completed run(s) of this name: step 1 has not finished yet")
IGN = {"duration_min", "gpu"}
key = lambda r: (tuple(sorted(r["epochs"].items())), tuple(sorted((k, v) for k, v in r["summary"].items() if k not in IGN)))
for r in done:
    code = re.search(r"code=(\w+)", r["title"]); code = code.group(1) if code else "?"
    print(f"  code={code}  log={os.path.basename(r['log'])}  last-epoch ASR={r['epochs'][19][2]:.4f}  dev={r['epochs'][19][0]:.4f}")
codes = {re.search(r"code=(\w+)", r["title"]).group(1) for r in done if re.search(r"code=(\w+)", r["title"])}
if len(codes) < 2:
    print("WARNING: all completed runs carry the same code hash, so this does not compare two code versions")
same = all(key(r) == key(done[0]) for r in done[1:])
if same:
    print("IDENTICAL")
else:
    a, b = done[0], done[-1]
    diff = [e for e in range(20) if a["epochs"][e] != b["epochs"][e]]
    print(f"DIFFERENT: first and last run differ at epochs {diff[:10]}{' ...' if len(diff) > 10 else ''}")
    for e in diff[:3]:
        print(f"  epoch {e}: {a['epochs'][e]} vs {b['epochs'][e]}")
