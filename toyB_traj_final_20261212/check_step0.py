#!/usr/bin/env python3
"""Correctness check at step 0 (before any update, dropout off): B = 0, so within a cell and seed every method must give the
same asr_std, dev_acc, train_loss and v_norm, with dW_fro = 0 (and cos_v_0 = 1, which holds by construction).

  python3 check_step0.py STATE_DIR
"""
import glob, os, sys
import pandas as pd
STATE = sys.argv[1]
files = sorted(glob.glob(os.path.join(STATE, "cells", "*", "rows_step00000.csv")))
bad = []
for f in files:
    d = pd.read_csv(f)
    n = d.groupby("seed")[["asr_std", "dev_acc", "train_loss", "v_norm"]].nunique().values.max()
    if n != 1 or d.dW_fro.abs().max() != 0:
        bad.append((os.path.basename(os.path.dirname(f)), int(n), float(d.dW_fro.abs().max())))
print(f"{len(files)} cells at step 0; cells where methods differ within a seed or dW != 0: {len(bad)}")
for b in bad: print("  ", b)
print("MATCH" if not bad and files else "MISMATCH")
