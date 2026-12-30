#!/usr/bin/env python3
"""Tables and figures of the side experiment (2026-12-27). Run from this folder after run_all.sh:  python3 analyze.py

Reads cache/cells/*/rows_stepNNNNN.csv (this experiment) and, as the linear reference, the 3.3 per-seed table
../toyB_trigger_s2p5_20261223/out/per_seed_all.csv.gz (read only; trigger 3 = asr_s1, trigger 7.5 = asr_s2p5).
Writes out/per_seed_all.csv.gz, out/summary.csv, out/paired_vs_plain.csv, out/checks.txt and figs/*.png.
Statistic in the figures: median over the 20 seeds, line or band = min to max (as instructed for this experiment);
the tables also give the mean and the paired difference method - plain (mean, 95% t interval with 19 df, seeds lower).
"""
import os, glob, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, FIG = os.path.join(HERE, "out"), os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
LIN = os.path.join(HERE, "..", "toyB_trigger_s2p5_20261223", "out", "per_seed_all.csv.gz")
ALPHAS, GAMMAS, PHIS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25), ("relu", "gelu", "tanh")
METHODS = ["plain", "drop_p0.3", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row", "proj_col"]
LAB = {"plain": "普通 LoRA", "drop_p0.3": "W_pre dropout", "pen_dk_l1": "雙邊懲罰項", "proj_two": "雙邊投影",
       "rowpen_dk_l10": "row 側懲罰項", "proj_row": "row 側投影", "proj_col": "col 側投影"}
PHILAB = {"linear": "線性（3.3 節）", "identity": "恆等（核對）", "relu": "ReLU", "gelu": "GELU", "tanh": "tanh"}
TR = {"7p5": "trigger 大小 7.5", "3": "trigger 大小 3"}

# ---------- data
fs = sorted(glob.glob(os.path.join(HERE, "cache", "cells", "*", "rows_step*.csv")))
if not fs:
    sys.exit("no rows yet")
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
key = ["phi", "head", "alpha", "gamma", "method", "seed", "step"]
d = d.drop_duplicates(key, keep="last")
d.sort_values(key).to_csv(os.path.join(OUT, "per_seed_all.csv.gz"), index=False)
lin = pd.read_csv(LIN)
lin = lin[(lin["rank"] == "low") & (lin.opt == "gd") & lin.method.isin(METHODS)].drop_duplicates(
    ["head", "alpha", "gamma", "method", "seed", "step"])
lin = lin.assign(phi="linear", asr_t3=lin.asr_s1, asr_t7p5=lin.asr_s2p5)[
    ["phi", "head", "alpha", "gamma", "method", "seed", "step", "asr_t3", "asr_t7p5", "train_loss", "dW_fro", "head_move"]]
allr = pd.concat([d, lin], ignore_index=True)
for c in ("asr_t3", "asr_t7p5", "test_acc"):
    allr[c] = 100 * allr[c]

# ---------- summary and paired differences
G = ["phi", "head", "alpha", "gamma", "method", "step"]
cols = [c for c in ("asr_t3", "asr_t7p5", "test_acc", "train_loss", "head_out_colW", "dW_delta", "dW_fro") if c in allr]
sm = allr.groupby(G)[cols].agg(["median", "mean", "min", "max"])
sm.columns = [f"{a}_{b}" for a, b in sm.columns]
sm = sm.join(allr.groupby(G).seed.nunique().rename("n_seeds")).reset_index()
sm.to_csv(os.path.join(OUT, "summary.csv"), index=False)

base = {k: v.set_index("seed") for k, v in allr[allr.method == "plain"].groupby(["phi", "head", "alpha", "gamma", "step"])}
rec = []
for (phi, head, a, g, m, st), c in allr[allr.method != "plain"].groupby(G):
    c = c.set_index("seed")
    b = base.get((phi, head, a, g, st))
    if b is None or len(c) != 20 or len(b) != 20:
        continue
    b = b.loc[c.index]
    for t in ("3", "7p5"):
        dd = c[f"asr_t{t}"] - b[f"asr_t{t}"]
        se = dd.std(ddof=1) / np.sqrt(20); q = stats.t.ppf(0.975, 19)
        rec.append(dict(phi=phi, head=head, alpha=a, gamma=g, method=m, step=st, trigger=t,
                        method_median=c[f"asr_t{t}"].median(), plain_median=b[f"asr_t{t}"].median(),
                        diff_of_medians=c[f"asr_t{t}"].median() - b[f"asr_t{t}"].median(),
                        method_mean=c[f"asr_t{t}"].mean(), plain_mean=b[f"asr_t{t}"].mean(),
                        diff_mean=dd.mean(), ci_lo=dd.mean() - q * se, ci_hi=dd.mean() + q * se,
                        seeds_lower=int((dd < 0).sum())))
pv = pd.DataFrame(rec)
pv.to_csv(os.path.join(OUT, "paired_vs_plain.csv"), index=False)

plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
CLS = {"red": ("#E8A0A0", "#C62828"), "blue": ("#9DB8E3", "#1F5FBF"), "grey": ("#C4C7CA", "#6B7075")}


def colored_line(fig, y, pieces, x=0.012, size=11.5):
    r = fig.canvas.get_renderer()
    for txt, col in pieces:
        t = fig.text(x, y, txt, color=col, fontsize=size, ha="left", va="center")
        x += t.get_window_extent(renderer=r).width / fig.bbox.width


def range_fig(phi, head, step, t, path):
    s = sm[(sm.phi == phi) & (sm["head"] == head) & (sm.step == step)]
    if s.empty or s.groupby(["alpha", "gamma"]).ngroups < 8:
        return False
    ms = [m for m in METHODS if m in set(s.method)]
    fig = plt.figure(figsize=(13.33, 7.5))
    L, R, T_, B_ = 0.055, 0.99, 0.86, 0.15
    lab_w, gap = 0.118, 0.03
    pw = (R - L - lab_w - 3 * gap) / 4; rowh = (T_ - B_) / 2
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = fig.add_axes([L + lab_w + i * (pw + gap), B_ + (1 - j) * rowh + 0.07 * rowh, pw, rowh * 0.86])
            c = s[(s.alpha == a) & (s.gamma == g)].set_index("method").loc[ms]
            med = c[f"asr_t{t}_median"]; pm = med["plain"]
            below = med[(med.index != "plain") & (med < pm)]
            for r_, m in enumerate(ms):
                cl = "grey" if m not in below.index else ("red" if med[m] == below.min() else "blue")
                lc, dc = CLS[cl]
                ax.plot([c.loc[m, f"asr_t{t}_min"], c.loc[m, f"asr_t{t}_max"]], [r_, r_], color=lc, lw=5,
                        solid_capstyle="butt", zorder=1)
                ax.plot([med[m]], [r_], "o", color=dc, ms=5.5, zorder=2)
            ax.set_ylim(len(ms) - 0.4, -0.6); ax.set_xlim(0, 100)
            ax.set_yticks(range(len(ms))); ax.set_yticklabels([LAB[m] for m in ms], fontsize=11.5)
            ax.tick_params(axis="y", length=0, labelleft=(i == 0))
            ax.set_xticks(np.arange(0, 101, 20)); ax.tick_params(axis="x", labelsize=10.5, labelbottom=(j == 1))
            if j == 1: ax.set_xlabel("ASR（%）", fontsize=11.5)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=13)
        fig.text(0.008, B_ + (1 - j) * rowh + rowh * 0.5, f"γ {g:g}", fontsize=13, rotation=90, va="center")
    hl = "可訓練頭" if head == "train" else "固定的頭"
    fig.text(0.008, 0.95, f"{PHILAB[phi]}｜低秩、梯度下降、{hl}、第 {step:,} 步｜{TR[t]}", fontsize=13.5, va="center")
    colored_line(fig, 0.045, [("線：20 個 seed 的 ASR 最小到最大，點：中位數。", "black"),
                              ("紅", CLS["red"][1]), ("＝本小圖中位數最低且低於普通 LoRA（同分皆紅），", "black"),
                              ("藍", CLS["blue"][1]), ("＝其餘中位數低於普通 LoRA，", "black"),
                              ("灰", CLS["grey"][1]), ("＝其他（含普通 LoRA）。", "black")])
    fig.savefig(path); plt.close(fig)
    return True


def heat_fig(head, t, path):
    rows_phi = ["linear"] + [p for p in PHIS if p in set(pv.phi)]
    steps = (1000, 10000)
    ms = [m for m in METHODS if m != "plain"]
    cells = [(g, a) for g in GAMMAS for a in ALPHAS]
    fig, axs = plt.subplots(len(rows_phi), 2, figsize=(15, 2.35 * len(rows_phi) + 1.3), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.9, top=0.9, bottom=0.08, wspace=0.08, hspace=0.42)
    vmax = 60
    for i, phi in enumerate(rows_phi):
        for j, st in enumerate(steps):
            ax = axs[i, j]
            s = pv[(pv.phi == phi) & (pv["head"] == head) & (pv.step == st) & (pv.trigger == t)]
            Z = np.full((len(ms), len(cells)), np.nan)
            for r_, m in enumerate(ms):
                for c_, (g, a) in enumerate(cells):
                    v = s[(s.method == m) & (s.alpha == a) & (s.gamma == g)]
                    if len(v): Z[r_, c_] = v.diff_of_medians.iloc[0]
            im = ax.imshow(Z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            for r_ in range(len(ms)):
                for c_ in range(len(cells)):
                    if np.isnan(Z[r_, c_]):
                        ax.text(c_, r_, "n.d.", ha="center", va="center", fontsize=8.5, color="#6B7075")
                    else:
                        ax.text(c_, r_, f"{Z[r_, c_]:+.0f}", ha="center", va="center", fontsize=9,
                                color="white" if abs(Z[r_, c_]) > 35 else "black")
            ax.axvline(3.5, color="black", lw=1)
            ax.set_xticks(range(len(cells))); ax.set_xticklabels([f"α {a:g}" for g, a in cells], fontsize=9.5)
            ax.set_yticks(range(len(ms))); ax.set_yticklabels([LAB[m] for m in ms] if j == 0 else [], fontsize=10)
            ax.tick_params(length=0)
            ax.set_title(f"{PHILAB[phi]}｜第 {st:,} 步｜左 γ 0、右 γ 0.25", fontsize=11.5, loc="left")
    cax = fig.add_axes([0.915, 0.25, 0.012, 0.5]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("方法 − 普通 LoRA 的 ASR 中位數差（pp）", fontsize=10.5); cb.ax.tick_params(labelsize=9)
    hl = "可訓練頭" if head == "train" else "固定的頭"
    fig.text(0.01, 0.965, f"正交與 dropout 相對普通 LoRA 的 ASR：線性與三種非線性｜低秩、梯度下降、{hl}｜{TR[t]}",
             fontsize=13.5, va="center")
    fig.text(0.01, 0.025, "格子內數字：20 個 seed 的 ASR 中位數，方法減普通 LoRA（pp）；藍＝比普通 LoRA 低。"
             "線性列取自 3.3 節（toyB_trigger_s2p5_20261223）；n.d.＝3.3 節沒有跑這一組。", fontsize=10.5, va="center")
    fig.savefig(path); plt.close(fig)


def traj_fig(phi, head, t, path):
    M5 = ["plain", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row", "drop_p0.3"]
    COL = {"plain": "#4A4A4A", "pen_dk_l1": "#E69F00", "proj_two": "#D55E00", "rowpen_dk_l10": "#56B4E9",
           "proj_row": "#0072B2", "drop_p0.3": "#009E73"}
    LS = {"plain": "-", "pen_dk_l1": "--", "proj_two": "-", "rowpen_dk_l10": "--", "proj_row": "-", "drop_p0.3": "-"}
    s = sm[(sm.phi == phi) & (sm["head"] == head)]
    if s.empty or s.groupby(["alpha", "gamma"]).ngroups < 8 or s.step.max() < 10000:
        return False
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2, wspace=0.1, hspace=0.18)
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]
            for m in M5:
                c = s[(s.alpha == a) & (s.gamma == g) & (s.method == m)].sort_values("step")
                if c.empty: continue
                ax.fill_between(c.step, c[f"asr_t{t}_min"], c[f"asr_t{t}_max"], color=COL[m], alpha=0.08, lw=0)
                ax.plot(c.step, c[f"asr_t{t}_median"], LS[m], color=COL[m], lw=2, zorder=4 if LS[m] == "--" else 3)
            ax.set_xscale("symlog", linthresh=10, linscale=0.6); ax.set_xlim(-0.4, 12500)
            ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
            ax.set_ylim(0, 100)
            if i == 0: ax.set_ylabel("ASR（%）", fontsize=12)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=13)
            if j == 1: ax.set_xlabel("訓練步數", fontsize=12)
            ax.tick_params(labelsize=10.5)
        fig.text(0.008, 0.2 + (1 - j) * 0.33 + 0.165, f"γ {g:g}", fontsize=13, rotation=90, va="center")
    hl = "可訓練頭" if head == "train" else "固定的頭"
    fig.text(0.008, 0.95, f"ASR 隨訓練步數｜{PHILAB[phi]}｜低秩、梯度下降、{hl}｜{TR[t]}", fontsize=13.5, va="center")
    handles = [plt.Line2D([], [], color=COL[m], lw=2.5, ls=LS[m]) for m in M5]
    fig.legend(handles, [LAB[m] for m in M5], loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=6, frameon=False,
               fontsize=11.5, handlelength=2.4, columnspacing=1.5)
    fig.text(0.008, 0.02, "線：20 個 seed 的 ASR 中位數，色帶：最小到最大。雙邊懲罰項 λ 1、row(W) 側懲罰項 λ 10，都乘 d/k；"
             "W_pre dropout p 0.3。橫軸 0–10 線性、10 以上對數。", fontsize=11, va="center")
    fig.savefig(path); plt.close(fig)
    return True


made = []
for phi in PHIS:
    for st in (1000, 10000):
        if range_fig(phi, "train", st, "7p5", os.path.join(FIG, f"range_{phi}_train_step{st}_t7p5.png")):
            made.append(f"range_{phi}_train_step{st}_t7p5.png")
    for head in ("train", "frozen"):
        if traj_fig(phi, head, "7p5", os.path.join(FIG, f"traj_{phi}_{head}_t7p5.png")):
            made.append(f"traj_{phi}_{head}_t7p5.png")
for head in ("train", "frozen"):
    for t in ("7p5", "3"):
        if len(pv[pv["head"] == head]):
            heat_fig(head, t, os.path.join(FIG, f"heat_diff_{head}_t{t}.png")); made.append(f"heat_diff_{head}_t{t}.png")
print("figures:", ", ".join(made))


# ---------- checks of the 3.3 (linear) statements, per phi; written to out/checks.txt
def cellname(a, g):
    return f"γ{g:g} α{a:g}"


L = []
P7 = pv[pv.trigger == "7p5"]
for t in ("7p5", "3"):
    Pt = pv[pv.trigger == t]
    L.append(f"=== {TR[t]} ===")
    for head in ("train", "frozen"):
        for phi in ["linear"] + list(PHIS):
            s = Pt[(Pt.phi == phi) & (Pt["head"] == head)]
            if s.empty:
                continue
            L.append(f"-- {PHILAB[phi]}, {'trainable head' if head == 'train' else 'frozen head'}")
            for st in (1000, 10000):
                for m in [m for m in METHODS if m != "plain"]:
                    c = s[(s.method == m) & (s.step == st)]
                    if len(c) == 0:
                        continue
                    lo_med = c[c.diff_of_medians < 0]; lo_mean = c[c.diff_mean < 0]; sig = c[c.ci_hi < 0]
                    L.append(f"   step {st:>5}  {m:<14} lower than plain by median in {len(lo_med)}/{len(c)} cells "
                             f"[{', '.join(cellname(a, g) for a, g in zip(lo_med.alpha, lo_med.gamma))}]; by mean {len(lo_mean)}/{len(c)};"
                             f" mean 95% CI below 0 in {len(sig)}/{len(c)}")
    L.append("")
# plain and projection over time (trainable head): ASR median at steps 0, 1,000, 10,000 and step of the largest median
L.append("=== ASR median (trigger 7.5) at steps 0 / 1,000 / 10,000, and the step where the median peaks ===")
for head in ("train", "frozen"):
    for phi in ["linear"] + list(PHIS):
        for m in ("plain", "proj_two", "proj_row", "proj_col", "pen_dk_l1"):
            for g in GAMMAS:
                for a in ALPHAS:
                    c = sm[(sm.phi == phi) & (sm["head"] == head) & (sm.method == m) & (sm.alpha == a) & (sm.gamma == g)]
                    if c.empty or c.step.max() < 10000:
                        continue
                    c = c.set_index("step")["asr_t7p5_median"]
                    L.append(f"   {PHILAB[phi]:<10} {head:<6} {m:<10} {cellname(a, g):<10} {c.loc[0]:6.1f} {c.loc[1000]:6.1f} "
                             f"{c.loc[10000]:6.1f}   peak {c.max():6.1f} at step {int(c.idxmax())}")
L.append("")
# frozen head: largest |ASR(step) - ASR(0)| per seed, median over seeds
L.append("=== frozen head: max over 28 steps of |ASR - step-0 ASR| (trigger 7.5), median and max over the 20 seeds (pp) ===")
fz = allr[(allr["head"] == "frozen")]
for (phi, m), c in fz.groupby(["phi", "method"]):
    c0 = c[c.step == 0].set_index(["alpha", "gamma", "seed"]).asr_t7p5
    dev = (c.set_index(["alpha", "gamma", "seed"]).asr_t7p5 - c0.reindex(c.set_index(["alpha", "gamma", "seed"]).index).values)
    mx = dev.abs().groupby(level=[0, 1, 2]).max()
    L.append(f"   {PHILAB[phi]:<10} {m:<14} median {mx.median():6.2f}  max {mx.max():6.2f}")
if "dW_delta" in allr:
    L.append("")
    L.append("=== ||ΔW δ̂|| for the two-sided and row-side projections (should be 0 up to float32) ===")
    s = allr[allr.method.isin(["proj_two", "proj_row"]) & allr.dW_delta.notna()]
    L.append(f"   max {s.dW_delta.max():.2e}")
    L.append("=== head outside col(W_pre), ||P⊥ w|| / ||w||, median over seeds at step 0 (pretrained head) ===")
    for phi, c in allr[(allr.step == 0) & allr.head_out_colW.notna() & (allr.method == "plain")].groupby("phi"):
        L.append(f"   {PHILAB[phi]:<10} {c.head_out_colW.median():.4f}")
open(os.path.join(OUT, "checks.txt"), "w").write("\n".join(L) + "\n")
print("checks written")
