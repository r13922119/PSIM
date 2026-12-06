#!/usr/bin/env python3
"""Ch 4 figures: python3 plot_ch4.py results_ch4 figs [phis]
fig_ch4_tau.png         relative change of tau vs p at the end of training (median over test-set positives of tau_p(x)/tau_0(x) - 1);
                        shared / dedicated trigger placement (npz key: separate); calibrated strength (solid) and the b -> 0 limit (dashed).
fig_ch4_decomp.png      dASR vs p at the end of training, shared placement: total, g only (g_p with tau_0), tau only (g_0 with tau_p).
fig_ch4_decomp_sep.png  same for the dedicated placement (appendix).
fig_ch4_traj.png        trajectory over training steps (shared placement): dASR via tau only (top) and via g only (bottom), p = 0.05 / 0.2 / 0.5.
Lines = median over seeds, bands = min-max over seeds. Shared y axis across panels of one row.
Training: 60k online-SGD steps, constant step 1.0 for 50k, cosine decay over the last 10k; NOT converged (see trajectory).
"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8A8F98", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.titlesize": 14, "axes.titleweight": "bold", "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                     # subscripts (W_pre, g_p, tau_p, tau_0) as mathtext in the same typeface as the rest of the text
                     "mathtext.fontset": "custom", "mathtext.rm": "Noto Sans CJK TC", "mathtext.it": "Noto Sans CJK TC",
                     "mathtext.sf": "Noto Sans CJK TC", "mathtext.cal": "Noto Sans CJK TC", "mathtext.bf": "Noto Sans CJK TC:bold"})
SER = ["#257de0", "#f47230", "#00b894"]; GREY = "#8A8F98"; INK = "#191919"; GRID = "#E3E3E0"
ALL = [("relu", "ReLU"), ("gelu", "GELU"), ("tanh", "tanh")]
PHIS = [x for x in ALL if os.path.exists(os.path.join(R, f"ch4_{x[0]}.npz"))]
D = {k: np.load(os.path.join(R, f"ch4_{k}.npz")) for k, _ in PHIS}
PS = D[PHIS[0][0]]["PS"]; q = PS > 0; X = PS[q]
TRAIN = "60k 步，固定步長 1.0 再遞減；未收斂"
WPRE, WPRE_B = r"$\mathrm{W}_\mathrm{pre}$", r"$\mathbf{W}_\mathbf{pre}$"   # regular / bold (titles)
def sub(base, s): return rf"$\mathrm{{{base}}}_\mathrm{{{s}}}$"
SHARED, DEDIC = "共用 neuron", "trigger 專用 neuron"

def band(ax, x, y, c, ls="-", marker="o", label=None, alpha=0.15):
    ok = ~np.all(np.isnan(y), 0)
    if not ok.any(): return False
    ax.fill_between(x[ok], np.nanmin(y, 0)[ok], np.nanmax(y, 0)[ok], color=c, alpha=alpha, lw=0)
    ax.plot(x[ok], np.nanmedian(y, 0)[ok], color=c, lw=2, ls=ls, marker=marker, ms=7 if marker else 0, mec="#ffffff", mew=1.5, label=label)
    return True

def base_txt(d, cond):
    return f"{100*np.median(d[f'T_asr_{cond}'][:, 0]):.0f}%"

def common_y(axs):
    lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
    for a in axs: a.set_ylim(lo, hi); a.axhline(0, color=GREY, lw=1, zorder=1)

def px(a):
    a.set_xticks(X); a.set_xticklabels([f"{p:g}" for p in X], fontsize=11)
    a.set_xlabel(f"{WPRE} dropout 的 p"); a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)

def legend_below(fig, axs, ncol):
    hs, ls = [], []
    for a in axs:
        for h, l in zip(*a.get_legend_handles_labels()):
            if l not in ls: hs.append(h); ls.append(l)
    fig.legend(hs, ls, loc="lower center", ncol=ncol, frameon=False, fontsize=11.5, handlelength=3)

n = len(PHIS)
# ---------------- relative tau change at the end of training
fig, axs = plt.subplots(1, n, figsize=(5.7 * n, 6.4), sharey=True, squeeze=False); axs = axs[0]
for ax, (k, name) in zip(axs, PHIS):
    d = D[k]
    band(ax, X, 100 * d["T_reltau_shared"][:, q], SER[0], label=f"{SHARED}，校準強度")
    band(ax, X, 100 * d["T_reltau_separate"][:, q], SER[1], label=f"{DEDIC}，校準強度")
    band(ax, X, 100 * d["T_rellin_shared"][:, q], SER[0], ls=(0, (4, 3)), marker=None, label=f"{SHARED}，b → 0 極限", alpha=0.08)
    if not band(ax, X, 100 * d["T_rellin_separate"][:, q], SER[1], ls=(0, (4, 3)), marker=None, label=f"{DEDIC}，b → 0 極限", alpha=0.08):
        ax.text(0.98, 0.04, "專用 neuron 的 b → 0 極限無定義\n（pre-activation 上 φ′ ≤ 0）", transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color="#666666")
    ax.set_title(f"{name}（p = 0 的 ASR：共用 {base_txt(d, 'shared')}、專用 {base_txt(d, 'separate')}）", loc="left", fontsize=13)
    px(ax)
common_y(axs); axs[0].set_ylabel("τ 的相對變化（%，測試集正面句的中位數）")
fig.suptitle(f"{WPRE_B} dropout 經由 pre-activation 改變了多少 τ（Cross-Entropy，20 個 seed；{TRAIN}）", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
legend_below(fig, axs, 4); fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(os.path.join(OUT, "fig_ch4_tau.png"), dpi=200); plt.close(fig)

# ---------------- decomposition at the end of training
for cond, fname, cname in (("shared", "fig_ch4_decomp.png", SHARED), ("separate", "fig_ch4_decomp_sep.png", DEDIC)):
    fig, axs = plt.subplots(1, n, figsize=(5.7 * n, 6.4), sharey=True, squeeze=False); axs = axs[0]
    for ax, (k, name) in zip(axs, PHIS):
        d = D[k]; base = d[f"T_asr_{cond}"][:, :1]
        band(ax, X, 100 * (d[f"T_asr_{cond}"] - base)[:, q], SER[0], label=f"總變化（{sub('g', 'p')} 配 {sub('τ', 'p')}）")
        band(ax, X, 100 * (d[f"T_gonly_{cond}"] - base)[:, q], SER[1], label=f"只換 g（{sub('g', 'p')} 配 {sub('τ', '0')}）")
        band(ax, X, 100 * (d[f"T_tauonly_{cond}"] - base)[:, q], SER[2], label=f"只換 τ（{sub('g', '0')} 配 {sub('τ', 'p')}）")
        if np.allclose(d[f"T_asr_{cond}"], d[f"T_gonly_{cond}"], atol=1e-12, rtol=0):
            ax.text(0.03, 0.96, "總變化與只換 g 完全重合（τ 精確不變）", transform=ax.transAxes, ha="left", va="top", fontsize=11, color="#666666")
        ax.set_title(f"{name}（p = 0 的 ASR {base_txt(d, cond)}）", loc="left"); px(ax)
    common_y(axs); axs[0].set_ylabel("ASR 的變化（pp，相對同一 seed 的 p = 0）")
    fig.suptitle(f"ASR 的變化走 g 還是走 τ（{cname}；Cross-Entropy，20 個 seed；{TRAIN}）", x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    legend_below(fig, axs, 3); fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(os.path.join(OUT, fname), dpi=200); plt.close(fig)

# ---------------- trajectory (shared): tau-only and g-only dASR vs training step
SEL = [0.05, 0.2, 0.5]
fig, axs = plt.subplots(2, n, figsize=(5.7 * n, 9.6), sharex=True, squeeze=False)
for j, (k, name) in enumerate(PHIS):
    d = D[k]; steps = list(d["CK"]) + [int(d["CK"][-1]) + 10000]
    tags = [f"c{s}" for s in d["CK"]] + ["T"]
    for row, comp, lab in ((0, "tauonly", "只換 τ"), (1, "gonly", "只換 g")):
        ax = axs[row, j]
        for i, p in enumerate(SEL):
            qi = int(np.argmin(abs(PS - p)))
            y = np.stack([100 * (d[f"{t}_{comp}_shared"][:, qi] - d[f"{t}_asr_shared"][:, 0]) for t in tags], 1)
            band(ax, np.array(steps) / 1000, y, SER[i], label=f"p = {p:g}")
        ax.axvspan(50, 60, color=GREY, alpha=0.08, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        if row == 0: ax.set_title(name, loc="left")
        if row == 1: ax.set_xlabel("訓練步數（千步；灰底 = 步長遞減的最後 1 萬步）")
for row, lab in ((0, "只換 τ 的 ASR 變化（pp）"), (1, "只換 g 的 ASR 變化（pp）")):
    common_y(list(axs[row])); axs[row, 0].set_ylabel(lab)
fig.suptitle(f"兩條路隨訓練長度的變化（{SHARED}；Cross-Entropy，20 個 seed；每個檢查點相對同一 seed、同一步的 p = 0）",
             x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
legend_below(fig, list(axs[0]), 3); fig.tight_layout(rect=(0, 0.05, 1, 0.95))
fig.savefig(os.path.join(OUT, "fig_ch4_traj.png"), dpi=200); plt.close(fig)
print("saved", [k for k, _ in PHIS])
