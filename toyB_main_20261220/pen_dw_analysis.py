#!/usr/bin/env python3
"""Two-sided penalty (lam 1, d/k) vs two-sided projection: where Delta W sits, the penalty value, and the head (2026-12-21).
Usage: python3 pen_dw_analysis.py CACHE OUT_DIR
Reads CACHE/toyB_wab (rerun with A, B, w saved at the 28 evaluation steps; rows checked identical by check_wab_rerun.py)
and the medians of plain LoRA and row(W)-side projection from OUT_DIR/w_outside_colW_medians.csv (toyB_w rerun).
Per cell, method, seed and step:
  Delta W = s B A (s = 2);  col share = ||P_col Delta W||_F / ||Delta W||_F;  row share = ||Delta W P_row||_F / ||Delta W||_F
  penalty = lam (c_B ||P_col B||_F^2 + c_A ||A P_row||_F^2), lam = 1, c_B = c_A = N/k (d/k); for the two-sided
            projection the same expression is evaluated on its own A, B (it is not part of its training)
  ratio = ||P_perp w|| / ||w||, P_perp = I - P_col;  toy ASR.
P_col, P_row are the column- and row-space projectors of that seed's pretrained W."""
import sys, os, glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE, OUT = sys.argv[1], sys.argv[2]
with open(os.path.join(CACHE, "toyB_wab", "pretrain_low_seeds20.pkl"), "rb") as fh:
    PT = pickle.load(fh)
S, N, SCALE = len(PT), 64, 2.0
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
NAMES = {"plain": "普通 LoRA", "proj_two": "雙邊投影", "proj_row": "row(W) 側投影", "pen_dk_l1": "雙邊懲罰項 λ 1（d/k）"}
COL = {"plain": "#4D4D4D", "proj_two": "#D55E00", "proj_row": "#0072B2", "pen_dk_l1": "#9B59B6"}

rec = []
for a in ALPHAS:
    for g in GAMMAS:
        cdir = os.path.join(CACHE, "toyB_wab", "cells", f"low_gd_a{a}_g{g}_train")
        with open(os.path.join(cdir, "methods.txt")) as fh:
            names = [l.split("\t")[0] for l in fh.read().splitlines()]
        for f in sorted(glob.glob(os.path.join(cdir, "w_step*.npy"))):
            st = os.path.basename(f)[6:11]; step = int(st)
            w = np.load(f).astype(np.float64).reshape(len(names) * S, -1)
            A = np.load(os.path.join(cdir, f"A_step{st}.npy")).astype(np.float64)
            B = np.load(os.path.join(cdir, f"B_step{st}.npy")).astype(np.float64)
            r = pd.read_csv(os.path.join(cdir, f"rows_step{st}.csv"))
            asr = {(m, int(s)): 100 * v for m, s, v in zip(r.method, r.seed, r.asr_std)}
            for mi, m in enumerate(names):
                for s in range(S):
                    i = mi * S + s; pt = PT[s]; Pc, Pr = pt["Pc"], pt["Pr"]; c = N / pt["k"]
                    dW = SCALE * B[i] @ A[i]; nd = np.linalg.norm(dW)
                    rec.append(dict(alpha=a, gamma=g, method=m, seed=s, step=step, ASR=asr[(m, s)],
                                    ratio=np.linalg.norm(w[i] - Pc @ w[i]) / np.linalg.norm(w[i]),
                                    dW_fro=nd,
                                    col_share=np.linalg.norm(Pc @ dW) / nd if nd > 0 else np.nan,
                                    row_share=np.linalg.norm(dW @ Pr) / nd if nd > 0 else np.nan,
                                    penalty=c * np.linalg.norm(Pc @ B[i]) ** 2 + c * np.linalg.norm(A[i] @ Pr) ** 2))
ps = pd.DataFrame(rec)
ps.to_csv(os.path.join(OUT, "pen_vs_proj_two_per_seed.csv"), index=False)
md = ps.groupby(["alpha", "gamma", "method", "step"])[["ASR", "ratio", "dW_fro", "col_share", "row_share", "penalty"]] \
       .median().reset_index().rename(columns={"ASR": "ASR_median", "ratio": "ratio_median"})
md.to_csv(os.path.join(OUT, "pen_vs_proj_two_medians.csv"), index=False)
# shares of a Delta W at float32 rounding level are noise: not drawn where median ||Delta W||_F <= float32 eps x median ||W||_F
FLOOR = float(np.finfo(np.float32).eps * np.median([np.linalg.norm(pt["W"]) for pt in PT]))
old = pd.read_csv(os.path.join(OUT, "w_outside_colW_medians.csv"))
old = old[old.method.isin(["plain", "proj_row"])]
allm = pd.concat([old[["alpha", "gamma", "method", "step", "ASR_median", "ratio_median"]], md], ignore_index=True)

plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "savefig.dpi": 200})
SYM = dict(linthresh=10, linscale=0.6)


def frame(ax, i, j, a):
    ax.set_xscale("symlog", **SYM); ax.set_xlim(-0.4, 12500)
    ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
    if j == 0: ax.set_title(f"α {a:g}", fontsize=14)
    if j == 1: ax.set_xlabel("訓練步數", fontsize=13)
    ax.tick_params(labelsize=11.5)


def fig_main(path):
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.925, top=0.86, bottom=0.25, wspace=0.12, hspace=0.18)
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]; tx = ax.twinx()
            for m in ["plain", "proj_row", "proj_two", "pen_dk_l1"]:
                d = allm[(allm.alpha == a) & (allm.gamma == g) & (allm.method == m)].sort_values("step")
                ax.plot(d.step, d.ASR_median, "-", color=COL[m], lw=2, marker="o", ms=2.5, zorder=3)
                tx.plot(d.step, d.ratio_median, "--", color=COL[m], lw=1.8, zorder=2)
                if m in ("proj_two", "pen_dk_l1"):
                    e = d[d.dW_fro > FLOOR]
                    tx.plot(e.step, e.col_share, ":", color=COL[m], lw=2.2, zorder=2)
                    tx.plot(e.step, e.row_share, "-.", color=COL[m], lw=1.6, zorder=2)
            frame(ax, i, j, a)
            ax.set_ylim(0, 100); tx.set_ylim(0, 1.02)
            ax.spines["right"].set_visible(False); tx.spines["top"].set_visible(False); tx.spines["left"].set_visible(False)
            tx.tick_params(right=(i == 3), labelright=(i == 3), labelsize=11.5); tx.spines["right"].set_visible(i == 3)
            if i == 3: tx.set_ylabel("比例（右軸）", fontsize=13)
            if i == 0: ax.set_ylabel("ASR 中位數（%）", fontsize=13)
        fig.text(0.008, 0.25 + (1 - j) * 0.305 + 0.15, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.95, "雙邊懲罰項與雙邊投影：ΔW 落在哪裡、頭 w 在 col(W_pre) 外的比例、ASR｜低秩、梯度下降、可訓練頭，"
             "20 個 seed 的中位數", fontsize=13.5, ha="left", va="center")
    h1 = [plt.Line2D([], [], color=COL[m], lw=3) for m in ["plain", "proj_row", "proj_two", "pen_dk_l1"]]
    fig.legend(h1, [NAMES[m] for m in ["plain", "proj_row", "proj_two", "pen_dk_l1"]], loc="lower left",
               bbox_to_anchor=(0.008, 0.105), ncol=4, frameon=False, fontsize=12.5, handlelength=2.2, columnspacing=1.8)
    h2 = [plt.Line2D([], [], color="black", lw=2, ls=s) for s in ("-", "--", ":", "-.")]
    l2 = ["ASR 中位數（左軸）", r"$\|P_{\perp}w\|/\|w\|$", r"$\|P_{col}\Delta W\|_F/\|\Delta W\|_F$",
          r"$\|\Delta W P_{row}\|_F/\|\Delta W\|_F$"]
    fig.legend(h2, l2, loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=4, frameon=False, fontsize=12.5,
               handlelength=2.6, columnspacing=1.8)
    fig.text(0.008, 0.025, "P_col、P_row：預訓練 W 的 column、row space 投影；P⊥ = I − P_col。ΔW 的比例只畫兩組雙邊方法，"
             "‖ΔW‖_F 低於 float32 解析度的步數不畫。橫軸 0–10 線性、10 以上對數。",
             fontsize=11.5, ha="left", va="center")
    fig.savefig(path)
    return fig


def fig_penalty(path):
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.85, bottom=0.2, wspace=0.12, hspace=0.18)
    lo = md[md.penalty > 0].penalty.min(); hi = md.penalty.max()
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]
            for m in ["proj_two", "pen_dk_l1"]:
                d = md[(md.alpha == a) & (md.gamma == g) & (md.method == m) & (md.penalty > 0)].sort_values("step")
                ax.plot(d.step, d.penalty, "-", color=COL[m], lw=2, marker="o", ms=2.5)
            frame(ax, i, j, a); ax.set_yscale("log"); ax.set_ylim(lo / 3, hi * 3)
            if i == 0: ax.set_ylabel("懲罰項的值（中位數）", fontsize=13)
        fig.text(0.008, 0.2 + (1 - j) * 0.325 + 0.16, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.94, r"懲罰項的值 $c\,(\|P_{col}B\|_F^2 + \|A P_{row}\|_F^2)$，c = 64/25（λ 1，d/k）｜低秩、梯度下降、可訓練頭，"
             "20 個 seed 的中位數", fontsize=13.5, ha="left", va="center")
    h = [plt.Line2D([], [], color=COL[m], lw=3) for m in ["pen_dk_l1", "proj_two"]]
    fig.legend(h, [NAMES["pen_dk_l1"] + "（訓練時用的懲罰項）", NAMES["proj_two"] + "（同一式子算在它的 A、B 上，未用於訓練）"],
               loc="lower left", bbox_to_anchor=(0.008, 0.02), ncol=2, frameon=False, fontsize=12.5)
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    for fn, p in ((fig_main, "pen_vs_proj_two_dW_head_ASR.png"), (fig_penalty, "pen_vs_proj_two_penalty.png")):
        plt.close(fn(os.path.join(OUT, p)))
