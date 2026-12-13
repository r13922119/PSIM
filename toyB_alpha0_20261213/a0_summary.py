#!/usr/bin/env python3
"""alpha = 0 add-on: collect per-seed rows and print the numbers quoted in the reply.
Usage: python3 a0_summary.py STATE OUT_DIR
Writes OUT_DIR/toyB_a0_per_seed.csv.gz (every cell, method, seed and evaluated step) and prints, per cell and method,
at steps 1,000 and 10,000: mean ASR (%), mean minus plain LoRA's mean (pp), and the spread over the 20 seeds of the
paired difference method - plain LoRA (same seed = same pretrained model and data): median, q25, q75, min, max;
plus mean train loss, dev accuracy (%) and ||sBA||_F."""
import sys, os, glob
import numpy as np, pandas as pd

state, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(state, "cells", "*", "rows_step*.csv")))], ignore_index=True)
df.to_csv(os.path.join(out, "toyB_a0_per_seed.csv.gz"), index=False)
G = ["rank", "opt", "head", "alpha", "gamma"]
print(df.shape, df.groupby(G).ngroups, "cells;", sorted(df.method.unique()), "; seeds per cell x method x step:",
      df.groupby(G + ["method", "step"]).size().unique())

df["ASR"] = 100 * df.asr_std; df["dev"] = 100 * df.dev_acc
base = df[df.method == "plain"].set_index(G + ["step", "seed"])["ASR"]
df["d"] = df["ASR"] - base.reindex(pd.MultiIndex.from_frame(df[G + ["step", "seed"]])).values
pd.set_option("display.width", 250, "display.max_rows", 500)
for step in (0, 1000, 10000):
    s = df[df.step == step].groupby(G + ["method"]).agg(
        ASR=("ASR", "mean"), diff=("d", "mean"), d_med=("d", "median"), d_q25=("d", lambda x: x.quantile(.25)),
        d_q75=("d", lambda x: x.quantile(.75)), d_min=("d", "min"), d_max=("d", "max"),
        loss=("train_loss", "mean"), dev=("dev", "mean"), dW=("dW_fro", "mean"), n=("seed", "nunique")).reset_index()
    print(f"\n== step {step} ==")
    print(s.round(3).to_string(index=False))
