#!/usr/bin/env python3
"""Compare every row of the w-saving rerun (toyB_w) with the rows already saved, all columns as text, all 28 steps.
Usage: python3 check_w_rerun.py CACHE
Sources of the saved rows: alpha 0.2/0.5/0.8 -> toyB_traj (2026-12-13); alpha 0 -> toyB_main (2026-12-20, all three
methods) and toyB_a0 (2026-12-13 evening; plain LoRA and row(W)-side projection)."""
import sys, os, glob
import pandas as pd

CACHE = sys.argv[1]
MS = ["plain", "proj_two", "proj_row"]
bad, n = [], 0
for cdir in sorted(glob.glob(os.path.join(CACHE, "toyB_w", "cells", "*"))):
    c = os.path.basename(cdir)
    refs = ["toyB_traj"] if "_a0.0_" not in c else ["toyB_main", "toyB_a0"]
    for f in sorted(glob.glob(os.path.join(cdir, "rows_step*.csv"))):
        a = pd.read_csv(f, dtype=str)
        assert sorted(a.method.unique()) == sorted(MS) and len(a) == 60
        for ref in refs:
            b = pd.read_csv(os.path.join(CACHE, ref, "cells", c, os.path.basename(f)), dtype=str)
            for m in MS:
                y = b[b.method == m].reset_index(drop=True)
                if len(y) == 0:
                    continue
                x = a[a.method == m].reset_index(drop=True)
                n += 1
                if not (x.shape == y.shape and (x.values == y.values).all()):
                    bad.append((c, os.path.basename(f), ref, m))
print(n, "method-step blocks of 20 rows compared;", "ALL IDENTICAL" if not bad else f"MISMATCH in {len(bad)}: {bad[:10]}")
sys.exit(1 if bad else 0)
