#!/usr/bin/env python3
"""Compare the A/B/w-saving rerun (toyB_wab: two-sided penalty lam 1 d/k, two-sided projection) with what is saved.
Usage: python3 check_wab_rerun.py CACHE
Rows (all columns as text, 28 steps): alpha 0.2/0.5/0.8 -> toyB_traj; alpha 0 -> toyB_main; the two-sided projection
also -> toyB_w. Head w of the two-sided projection: identical arrays to toyB_w's w_stepNNNNN.npy."""
import sys, os, glob
import numpy as np, pandas as pd

CACHE = sys.argv[1]
MS = ["pen_dk_l1", "proj_two"]
bad, n, nw = [], 0, 0
for cdir in sorted(glob.glob(os.path.join(CACHE, "toyB_wab", "cells", "*"))):
    c = os.path.basename(cdir)
    refs = (["toyB_traj"] if "_a0.0_" not in c else ["toyB_main"]) + ["toyB_w"]
    names = [l.split("\t")[0] for l in open(os.path.join(cdir, "methods.txt")).read().splitlines()]
    wnames = [l.split("\t")[0] for l in open(os.path.join(CACHE, "toyB_w", "cells", c, "methods.txt")).read().splitlines()]
    for f in sorted(glob.glob(os.path.join(cdir, "rows_step*.csv"))):
        a = pd.read_csv(f, dtype=str)
        for ref in refs:
            b = pd.read_csv(os.path.join(CACHE, ref, "cells", c, os.path.basename(f)), dtype=str)
            for m in MS:
                y = b[b.method == m].reset_index(drop=True)
                if len(y) == 0:
                    continue
                x = a[a.method == m].reset_index(drop=True); n += 1
                if not (x.shape == y.shape and (x.values == y.values).all()):
                    bad.append((c, os.path.basename(f), ref, m))
        st = os.path.basename(f)[9:14]
        w1 = np.load(os.path.join(cdir, f"w_step{st}.npy")); w2 = np.load(os.path.join(CACHE, "toyB_w", "cells", c, f"w_step{st}.npy"))
        i, j = names.index("proj_two"), wnames.index("proj_two")
        nw += 1
        if not np.array_equal(w1[i * 20:(i + 1) * 20], w2[j * 20:(j + 1) * 20]):
            bad.append((c, st, "w", "proj_two"))
print(n, "row blocks and", nw, "w arrays compared;", "ALL IDENTICAL" if not bad else f"MISMATCH in {len(bad)}: {bad[:10]}")
sys.exit(1 if bad else 0)
