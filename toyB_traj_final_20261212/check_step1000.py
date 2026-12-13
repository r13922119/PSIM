#!/usr/bin/env python3
"""Correctness check: the step-1,000 rows of the extended run, summarised by the unchanged orig/analyze_B.py, must give
the same CHECKS, DIGEST and DOMINANCE lines as summary_B.txt of 2026-11-28 (excerpt in ref/, copied from the closure note
claude/cpu_toys_and_recount_20261128-20261130_closure_note.md, section 8). Lines are compared after collapsing whitespace.

  python3 check_step1000.py STATE_DIR OUT_DIR      -> OUT_DIR/runs_step1000_all.csv, OUT_DIR/summary_B_step1000.txt, verdict
"""
import glob, os, subprocess, sys
STATE, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(STATE, "cells", "*", "rows_step01000.csv")))
print(f"{len(files)} cells with step-1,000 rows")
os.makedirs(OUT, exist_ok=True)
comb = os.path.join(OUT, "runs_step1000_all.csv")
with open(comb, "w") as fh:
    for i, f in enumerate(files):
        lines = open(f).read().splitlines()
        fh.write("\n".join(lines if i == 0 else lines[1:]) + "\n")
summ = subprocess.run([sys.executable, os.path.join(HERE, "orig", "analyze_B.py"), comb], capture_output=True, text=True, check=True).stdout
open(os.path.join(OUT, "summary_B_step1000.txt"), "w").write(summ)

def sections(text):
    L = text.splitlines(); keep, on = [], False
    for ln in L:
        if ln.startswith("CHECKS") or ln.startswith("DIGEST"): on = True
        if ln.startswith("FULL TABLE"): on = False
        if on and ln.strip(): keep.append(" ".join(ln.split()))
    return keep
mine = sections(summ)
ref = sections(open(os.path.join(HERE, "ref", "summary_B_1130_excerpt.txt")).read())
bad = [(i, r, m) for i, (r, m) in enumerate(zip(ref, mine)) if r != m]
print(f"reference lines {len(ref)}, regenerated lines {len(mine)}, differing lines {len(bad) + abs(len(ref) - len(mine))}")
for i, r, m in bad:
    print(f"  line {i}:\n    ref : {r}\n    now : {m}")
print("MATCH" if not bad and len(ref) == len(mine) else "MISMATCH")
