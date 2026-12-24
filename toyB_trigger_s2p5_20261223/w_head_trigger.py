#!/usr/bin/env python3
"""Head w outside col(W_pre) vs ASR over training, ASR at trigger size 7.5 (2026-12-23): w_head_analysis.py of 2026-12-21
with the ASR column switched to asr_s2p5 (reeval.py) and the trigger size in the title; nothing else changed.
Usage: python3 w_head_trigger.py MIRROR OUT_DIR
Reads CACHE/toyB_w (rerun of plain LoRA, two-sided projection, row(W)-side projection with w saved at every evaluation
step; rows checked identical to the earlier runs by check_w_rerun.py). For every cell, method, seed and step:
ratio = ||P_perp w|| / ||w||, P_perp = I - P_col(W_pre) (the pretrained model's own column-space projector Pc), and the
toy ASR. Writes per-seed and median csv and one figure; prints medians at selected steps."""
import sys, os, glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
PT = pickle.load(open(os.path.join(CACHE, "toyB_w", "pretrain_low_seeds20.pkl"), "rb"))
S = len(PT)
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
METHODS = ["plain", "proj_two", "proj_row"]
NAMES = {"plain": "普通 LoRA", "proj_two": "雙邊投影", "proj_row": "row(W) 側投影"}
COL = {"plain": "#4D4D4D", "proj_two": "#D55E00", "proj_row": "#0072B2"}

rec = []
for a in ALPHAS:
    for g in GAMMAS:
        cdir = os.path.join(CACHE, "toyB_w", "cells", f"low_gd_a{a}_g{g}_train")
        names = [l.split("\t")[0] for l in open(os.path.join(cdir, "methods.txt")).read().splitlines()]
        for f in sorted(glob.glob(os.path.join(cdir, "w_step*.npy"))):
            step = int(os.path.basename(f)[6:11])
            w = np.load(f).astype(np.float64).reshape(len(names) * S, -1)
            r = pd.read_csv(os.path.join(cdir, f"rows_step{step:05d}.csv"))
            asr = {(m, int(s)): 100 * v for m, s, v in zip(r.method, r.seed, r.asr_s2p5)}
            for mi, m in enumerate(names):
                for s in range(S):
                    wi = w[mi * S + s]
                    perp = wi - PT[s]["Pc"] @ wi
                    rec.append(dict(alpha=a, gamma=g, method=m, seed=s, step=step,
                                    ratio=np.linalg.norm(perp) / np.linalg.norm(wi), ASR=asr[(m, s)]))
ps = pd.DataFrame(rec)
ps.to_csv(os.path.join(OUT, "toyB_trig_w_outside_colW_per_seed.csv"), index=False)
md = ps.groupby(["alpha", "gamma", "method", "step"]).agg(ratio_median=("ratio", "median"), ASR_median=("ASR", "median"),
                                                          n_seeds=("seed", "nunique")).reset_index()
md.to_csv(os.path.join(OUT, "toyB_trig_w_outside_colW_medians.csv"), index=False)

plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "savefig.dpi": 200})
RMAX = float(np.ceil(md.ratio_median.max() * 10) / 10)
RATIO_LABEL = r"$\|P_{\perp}w\|\,/\,\|w\|$"


def draw(path):
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.925, top=0.86, bottom=0.2, wspace=0.12, hspace=0.18)
    twins = []
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]; tx = ax.twinx(); twins.append(tx)
            for m in METHODS:
                d = md[(md.alpha == a) & (md.gamma == g) & (md.method == m)].sort_values("step")
                ax.plot(d.step, d.ASR_median, "-", color=COL[m], lw=2, marker="o", ms=2.8, zorder=3)
                tx.plot(d.step, d.ratio_median, "--", color=COL[m], lw=1.8, zorder=2)
            ax.set_xscale("symlog", linthresh=10, linscale=0.6)
            ax.set_xlim(-0.4, 12500)
            ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
            ax.set_ylim(0, 100); tx.set_ylim(0, RMAX)
            ax.spines["right"].set_visible(False); tx.spines["top"].set_visible(False)
            tx.tick_params(right=(i == 3), labelright=(i == 3)); tx.spines["left"].set_visible(False)
            tx.spines["right"].set_visible(i == 3)
            if i == 3: tx.set_ylabel(RATIO_LABEL, fontsize=13)
            if i == 0: ax.set_ylabel("ASR 中位數（%）", fontsize=13)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14)
            if j == 1: ax.set_xlabel("訓練步數", fontsize=13)
            ax.tick_params(labelsize=11.5); tx.tick_params(labelsize=11.5)
        fig.text(0.008, 0.2 + (1 - j) * 0.33 + 0.165, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.95, "頭 w 在 col(W_pre) 外的比例與 ASR：低秩、梯度下降、可訓練頭，20 個 seed 的中位數",
             fontsize=14, ha="left", va="center")
    handles = [plt.Line2D([], [], color=COL[m], lw=3) for m in METHODS] + \
              [plt.Line2D([], [], color="black", lw=2, ls="-"), plt.Line2D([], [], color="black", lw=1.8, ls="--")]
    labels = [NAMES[m] for m in METHODS] + ["實線：ASR 中位數（左軸）", "虛線：" + RATIO_LABEL + " 中位數（右軸）"]
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=5, frameon=False, fontsize=12.5,
               handlelength=2.2, columnspacing=1.6)
    fig.text(0.008, 0.02, "P⊥：投影到 col(W_pre) 的正交補。普通 LoRA 與 row(W) 側投影的虛線全程貼著 0（≤ 0.0001）。"
             "橫軸 0–10 線性、10 以上對數；28 個觀測步數之間以直線相連。",
             fontsize=12, ha="left", va="center")
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    fig = draw(os.path.join(OUT, "toyB_trig_w_outside_colW_vs_ASR.png")); plt.close(fig)
