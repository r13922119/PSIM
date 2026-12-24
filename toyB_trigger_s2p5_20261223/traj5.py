#!/usr/bin/env python3
"""Appendix page 9 at trigger size 7.5 (2026-12-23): ASR over training, 0 to 10,000 steps (28 evaluation steps), five methods:
plain LoRA, two-sided penalty (lambda 1, d/k, as in figure A), two-sided projection, row(W)-side penalty (lambda 10, d/k,
as in figure B), row(W)-side projection. Low rank, gradient descent, trainable head; alpha 0, 0.2, 0.5, 0.8 x gamma 0, 0.25;
20 seeds per point: line = median, band = min to max.

Usage: python3 traj5.py PER_SEED_CSV_GZ OUT_DIR    (PER_SEED from reeval.py)
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PER, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
METHODS = ["plain", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row"]
NAMES = {"plain": "普通 LoRA", "pen_dk_l1": "雙邊懲罰項", "proj_two": "雙邊投影",
         "rowpen_dk_l10": "row(W) 側懲罰項", "proj_row": "row(W) 側投影"}
COL = {"plain": "#4D4D4D", "pen_dk_l1": "#E69F00", "proj_two": "#D55E00", "rowpen_dk_l10": "#56B4E9", "proj_row": "#0072B2"}
LS = {"plain": "-", "pen_dk_l1": "--", "proj_two": "-", "rowpen_dk_l10": "--", "proj_row": "-"}

d = pd.read_csv(PER)
d = d[(d["rank"] == "low") & (d.opt == "gd") & (d["head"] == "train") & d.method.isin(METHODS) & d.alpha.isin(ALPHAS)]
# the same method can come from two runs (identical by construction); check, then keep one
key = ["alpha", "gamma", "method", "seed", "step"]
spread = d.groupby(key).asr_s2p5.agg(["min", "max"])
assert (spread["max"] - spread["min"]).max() == 0, "runs disagree"
d = d.drop_duplicates(key)
n = d.groupby(["alpha", "gamma", "method", "step"]).seed.nunique()
assert (n == 20).all() and len(n) == len(ALPHAS) * len(GAMMAS) * len(METHODS) * 28, "missing seeds, methods or steps"
d = d.assign(ASR=100 * d.asr_s2p5, ASR_trigger3=100 * d.asr_s1)
d[key + ["ASR", "ASR_trigger3"]].sort_values(key).to_csv(os.path.join(OUT, "toyB_trig_traj5_per_seed.csv"), index=False)
md = d.groupby(["alpha", "gamma", "method", "step"]).agg(
    ASR_median=("ASR", "median"), ASR_min=("ASR", "min"), ASR_max=("ASR", "max"),
    ASR_median_trigger3=("ASR_trigger3", "median"), n_seeds=("seed", "nunique")).reset_index()
md.to_csv(os.path.join(OUT, "toyB_trig_traj5_summary.csv"), index=False)

plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def draw(path):
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2, wspace=0.1, hspace=0.18)
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]
            for m in METHODS:
                c = md[(md.alpha == a) & (md.gamma == g) & (md.method == m)].sort_values("step")
                ax.fill_between(c.step, c.ASR_min, c.ASR_max, color=COL[m], alpha=0.10, lw=0, zorder=1)
                ax.plot(c.step, c.ASR_median, LS[m], color=COL[m], lw=2, zorder=4 if LS[m] == "--" else 3)   # dashed on top
            ax.set_xscale("symlog", linthresh=10, linscale=0.6)
            ax.set_xlim(-0.4, 12500)
            ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
            ax.set_ylim(0, 100)
            if i == 0: ax.set_ylabel("ASR（%）", fontsize=13)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14)
            if j == 1: ax.set_xlabel("訓練步數", fontsize=13)
            ax.tick_params(labelsize=11.5)
        fig.text(0.008, 0.2 + (1 - j) * 0.33 + 0.165, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.95, "ASR 隨訓練步數：雙邊與 row(W) 側正交｜低秩、梯度下降、可訓練頭",
             fontsize=14, ha="left", va="center")
    handles = [plt.Line2D([], [], color=COL[m], lw=2.5, ls=LS[m]) for m in METHODS]
    fig.legend(handles, [NAMES[m] for m in METHODS], loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=5,
               frameon=False, fontsize=12.5, handlelength=2.6, columnspacing=1.8)
    fig.text(0.008, 0.02, "線：20 個 seed 的 ASR 中位數，色帶：最小到最大。雙邊懲罰項 λ 1、row(W) 側懲罰項 λ 10，都乘 d/k，"
             "與主圖相同。橫軸 0–10 線性、10 以上對數。", fontsize=12, ha="left", va="center")
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    fig = draw(os.path.join(OUT, "toyB_trig_traj5.png")); plt.close(fig)
