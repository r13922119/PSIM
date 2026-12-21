#!/usr/bin/env python3
"""Choose the row-side penalty strength from train/dev only (same rule as the two-sided penalty, 2026-12-20).
Usage: python3 select_rowpen.py STATE OUT_FILE
Rule: at step 10,000, alpha in {0.2, 0.5, 0.8} x gamma in {0, 0.25} (20 seeds each), take each setting's mean dev
accuracy; settings whose mean dev is within 0.67 pp of the best are ties (0.67 pp = binomial standard error of one dev
accuracy near 90% on the 2,000-sentence dev set); among ties take the strongest effective strength lam * c, where
c = N/k (= 64/25) for d/k and 1 otherwise. ASR is not read."""
import sys, os, glob, pickle
import numpy as np, pandas as pd

state, outf = sys.argv[1], sys.argv[2]
rows = []
for a in (0.2, 0.5, 0.8):
    for g in (0.0, 0.25):
        f = os.path.join(state, "cells", f"low_gd_a{a}_g{g}_train", "rows_step10000.csv")
        rows.append(pd.read_csv(f, usecols=["alpha", "gamma", "method", "seed", "train_loss", "dev_acc"]))
d = pd.concat(rows)
d = d[d.method.str.startswith("rowpen_")]
PT = pickle.load(open(glob.glob(os.path.join(state, "pretrain_low_seeds20.pkl"))[0], "rb"))
k = {pt["k"] for pt in PT}; assert len(k) == 1; k = k.pop()
cell = d.groupby(["method", "alpha", "gamma"]).agg(loss=("train_loss", "mean"), dev=("dev_acc", "mean")).reset_index()
s = cell.groupby("method").agg(train_loss_max_cell=("loss", "max"), dev_mean=("dev", "mean"), dev_min_cell=("dev", "min"))
s["dev_mean"] *= 100; s["dev_min_cell"] *= 100
s["lam"] = [float(m.split("_l")[1]) for m in s.index]
s["eff_strength"] = s.lam * np.where(s.index.str.contains("_dk_"), 64 / k, 1.0)
SE = 100 * np.sqrt(0.9 * 0.1 / 2000)
best = s.dev_mean.max()
s["tie"] = s.dev_mean >= best - SE
pick = s[s.tie].eff_strength.idxmax()
s = s.sort_values("eff_strength")
print(s.round(3).to_string())
print(f"\nk = {k}, tie band = {SE:.2f} pp below best ({best:.2f}%); chosen: {pick}")
open(outf, "w").write(pick + "\n")
