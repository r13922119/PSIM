#!/usr/bin/env python3
"""Check that running a subset of methods (toy_B_a0.py --methods) gives the same rows as the full-batch run.
Usage: python3 check_subset.py MAIN_STATE CHECK_STATE CELLNAME [CELLNAME ...]
Compares every rows_stepNNNNN.csv present in CHECK_STATE/cells/<cell> with the same file of MAIN_STATE, on the methods
present in the check run, all columns, as written (exact text)."""
import sys, os, glob
import pandas as pd

main_state, chk_state, cells = sys.argv[1], sys.argv[2], sys.argv[3:]
ok = True
for c in cells:
    files = sorted(glob.glob(os.path.join(chk_state, "cells", c, "rows_step*.csv")))
    for f in files:
        a = pd.read_csv(f, dtype=str)
        b = pd.read_csv(os.path.join(main_state, "cells", c, os.path.basename(f)), dtype=str)
        b = b[b.method.isin(set(a.method))].reset_index(drop=True)
        same = a.shape == b.shape and (a.values == b.values).all()
        ok &= bool(same)
        if not same:
            print("MISMATCH", c, os.path.basename(f))
    print(c, len(files), "steps compared")
print("MATCH" if ok else "MISMATCH")
