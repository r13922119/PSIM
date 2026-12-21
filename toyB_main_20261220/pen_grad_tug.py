#!/usr/bin/env python3
"""Two-sided penalty (lam 1, d/k), low rank, GD, trainable head (2026-12-21): at each saved evaluation step, the B
gradient of the loss alone vs the B gradient of the penalty. No training: A, B, w come from the toyB_wab rerun (saved at
the 28 evaluation steps, rows identical to the earlier runs); data, W and the loss are rebuilt with toy_B_traj.setup.
Usage: python3 pen_grad_tug.py CACHE OUT_DIR
Per seed and step, with the training code's own formulas (no dropout for this method):
  a = X A^T, z = X W^T + s a B^T, g = z w, dg = (sigmoid(g) - y) / n,  grad_B L = s w (a^T dg)^T   (rank 1)
  col share of the loss gradient = ||P_col grad_B L||_F / ||grad_B L||_F
  penalty gradient on B = 2 c_B P_col B (c_B = lam N/k = 64/25); its size ||2 c_B P_col B||_F
  size of the loss gradient's col part ||P_col grad_B L||_F
  cos_push = cos(-P_col grad_B L, P_col B): > 0 means a loss step grows the col(W) part of B that the penalty shrinks."""
import sys, os, glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
STATE = os.path.join(CACHE, "toyB_wab")
sys.argv = [sys.argv[0], "--state", STATE]
import toy_B_traj as TB
T = TB.T
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
M = "pen_dk_l1"
spec = dict(T.methods("low"))[M]
_methods = T.methods
PT = TB.get_PT("low"); S = len(PT)

rec = []
for a_ in ALPHAS:
    for g_ in GAMMAS:
        T.methods = lambda rank: [(M, spec)]
        C = TB.setup(PT, "low", "gd", a_, g_, "train")
        T.methods = _methods
        X, y, Wm, Pc = (C[k].astype(np.float64) for k in ("Xtr", "ytr", "W", "Pc"))
        cB = float(C["cB"][0, 0, 0]); n = X.shape[1]; s_ = T.SCALE
        H0 = np.matmul(X, Wm.transpose(0, 2, 1))
        cdir = os.path.join(STATE, "cells", f"low_gd_a{a_}_g{g_}_train")
        with open(os.path.join(cdir, "methods.txt")) as fh:
            names = [l.split("\t")[0] for l in fh.read().splitlines()]
        i0 = names.index(M) * S
        for f in sorted(glob.glob(os.path.join(cdir, "w_step*.npy"))):
            st = os.path.basename(f)[6:11]; step = int(st)
            w = np.load(f).astype(np.float64)[i0:i0 + S]
            A = np.load(os.path.join(cdir, f"A_step{st}.npy")).astype(np.float64)[i0:i0 + S]
            B = np.load(os.path.join(cdir, f"B_step{st}.npy")).astype(np.float64)[i0:i0 + S]
            a = np.matmul(X, A.transpose(0, 2, 1))
            z = H0 + s_ * np.matmul(a, B.transpose(0, 2, 1))
            gz = np.matmul(z, w[:, :, None])[..., 0]
            dg = (1 / (1 + np.exp(-gz)) - y) / n
            u = np.matmul(a.transpose(0, 2, 1), dg[:, :, None])[..., 0]            # (S, r)
            gB = s_ * w[:, :, None] * u[:, None, :]                                 # (S, N, r) = s w u^T
            PgB = np.matmul(Pc, gB); PB = np.matmul(Pc, B)
            for s in range(S):
                ng, npg, npb = np.linalg.norm(gB[s]), np.linalg.norm(PgB[s]), np.linalg.norm(PB[s])
                perp = np.linalg.norm(w[s] - Pc[s] @ w[s]) / np.linalg.norm(w[s])
                rec.append(dict(alpha=a_, gamma=g_, seed=s, step=step,
                                loss_grad_col_share=npg / ng if ng > 0 else np.nan,
                                from_head=np.sqrt(max(0.0, 1 - perp ** 2)),
                                loss_grad_col_size=npg, pen_grad_size=2 * cB * npb,
                                cos_push=float(np.sum(-PgB[s] * PB[s]) / (npg * npb)) if npg > 0 and npb > 0 else np.nan))
ps = pd.DataFrame(rec)
os.makedirs(OUT, exist_ok=True)
ps.to_csv(os.path.join(OUT, "pen_grad_tug_per_seed.csv"), index=False)
md = ps.groupby(["alpha", "gamma", "step"]).median(numeric_only=True).reset_index().drop(columns="seed")
md.to_csv(os.path.join(OUT, "pen_grad_tug_medians.csv"), index=False)

plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "savefig.dpi": 200})
C_LOSS, C_PEN, C_SHARE = "#9B59B6", "#E69F00", "#4D4D4D"


def draw(path):
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.925, top=0.86, bottom=0.2, wspace=0.12, hspace=0.18)
    pos = md[(md.step > 0)]
    lo = min(pos.loss_grad_col_size[pos.loss_grad_col_size > 0].min(), pos.pen_grad_size[pos.pen_grad_size > 0].min())
    hi = max(pos.loss_grad_col_size.max(), pos.pen_grad_size.max())
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]; tx = ax.twinx()
            d = md[(md.alpha == a) & (md.gamma == g) & (md.step > 0)].sort_values("step")
            ax.plot(d.step, d.loss_grad_col_size, "-", color=C_LOSS, lw=2, marker="o", ms=2.5, zorder=3)
            ax.plot(d.step, d.pen_grad_size, "-", color=C_PEN, lw=2, marker="o", ms=2.5, zorder=3)
            dd = md[(md.alpha == a) & (md.gamma == g)].sort_values("step")
            tx.plot(dd.step, dd.loss_grad_col_share, "--", color=C_SHARE, lw=1.8, zorder=2)
            ax.set_xscale("symlog", linthresh=10, linscale=0.6); ax.set_xlim(-0.4, 12500)
            ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
            ax.set_yscale("log"); ax.set_ylim(lo / 2, hi * 2); tx.set_ylim(0, 1.05)
            ax.spines["right"].set_visible(False); tx.spines["top"].set_visible(False); tx.spines["left"].set_visible(False)
            tx.tick_params(right=(i == 3), labelright=(i == 3), labelsize=11.5); tx.spines["right"].set_visible(i == 3)
            ax.tick_params(labelsize=11.5)
            if i == 3: tx.set_ylabel("比例（右軸）", fontsize=13)
            if i == 0: ax.set_ylabel("梯度大小（左軸，對數）", fontsize=13)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14)
            if j == 1: ax.set_xlabel("訓練步數", fontsize=13)
        fig.text(0.008, 0.2 + (1 - j) * 0.33 + 0.165, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.95, "雙邊懲罰項 λ 1（d/k）：loss 與懲罰項對 B 的梯度｜低秩、梯度下降、可訓練頭，20 個 seed 的中位數",
             fontsize=14, ha="left", va="center")
    h = [plt.Line2D([], [], color=C_LOSS, lw=3), plt.Line2D([], [], color=C_PEN, lw=3),
         plt.Line2D([], [], color=C_SHARE, lw=1.8, ls="--")]
    l = [r"loss 梯度在 col(W_pre) 內的大小 $\|P_{col}\nabla_B L\|_F$", r"懲罰項的梯度大小 $\|2c_B P_{col}B\|_F$",
         r"$\|P_{col}\nabla_B L\|_F\,/\,\|\nabla_B L\|_F$（右軸）"]
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=3, frameon=False, fontsize=12.5,
               handlelength=2.4, columnspacing=1.6)
    fig.text(0.008, 0.025, "L：訓練 loss，不含懲罰項；c_B = 64/25。在每個已存的觀測步用當時的 A、B、w 算，第 0 步 B = 0 不畫梯度大小。"
             "橫軸 0–10 線性、10 以上對數。", fontsize=11.5, ha="left", va="center")
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    plt.close(draw(os.path.join(OUT, "pen_grad_tug.png")))
