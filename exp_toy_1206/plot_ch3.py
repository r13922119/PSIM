#!/usr/bin/env python3
"""Ch 3 figure: python3 plot_ch3.py results_ch3/ch3.npz figs/fig_ch3.png
Left: dASR (pp) at convergence vs p, CE for three baseline ASRs (median line, min-max band over seeds), first-order prediction
(dashed), MSE (grey). Right: normalised first-order shift of g at the trigger threshold, range over all linear frozen branches
(symmetric GMM, ||mu|| = 1.645, trainable intercept), with the pretrained branches (median, seed range) at 20 / 50 / 80 %.
psi-fixed npz (ch3.py --psi, 2026-12-19): one extra line under the left title with the angle and the clean accuracy (both classes,
median over seeds) before fine-tuning and after it (CE and MSE solutions over all p).
Text: Traditional Chinese (Noto Sans CJK TC), academic terms in English; layout from general rules, no hard-coded data positions.
"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); OUT = sys.argv[2]
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8A8F98", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.titlesize": 14, "axes.titleweight": "bold", "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                     # subscripts (W_pre) as mathtext in the same typeface as the rest of the text
                     "mathtext.fontset": "custom", "mathtext.rm": "Noto Sans CJK TC", "mathtext.it": "Noto Sans CJK TC",
                     "mathtext.sf": "Noto Sans CJK TC", "mathtext.cal": "Noto Sans CJK TC", "mathtext.bf": "Noto Sans CJK TC:bold"})
SER = ["#257de0", "#f47230", "#00b894"]; GREY = "#8A8F98"; INK = "#191919"; GRID = "#E3E3E0"
WPRE = r"$\mathrm{W}_\mathrm{pre}$"
PS = d["PS"]; BASES = d["BASES"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(15.5, 6.6), gridspec_kw={"width_ratios": [1.15, 1]})

# ---------------- left
ends = []
for i, b in enumerate(BASES):
    k = int(round(100 * b))
    ce = d[f"d_ce_{k}"]; fo = d[f"fo_{k}"]; ms = d[f"d_mse_{k}"]
    ax.fill_between(PS, ce.min(1), ce.max(1), color=SER[i], alpha=0.15, lw=0)
    ax.plot(PS, np.median(ce, 1), color=SER[i], lw=2, marker="o", ms=8, mec="#ffffff", mew=2, label=f"Cross-Entropy，基準 ASR {k}%", zorder=3)
    ax.plot(PS, np.median(fo, 1), color=SER[i], lw=2, ls=(0, (4, 3)), zorder=2)
    ax.fill_between(PS, ms.min(1), ms.max(1), color=GREY, alpha=0.10, lw=0)
    ax.plot(PS, np.median(ms, 1), color=GREY, lw=1.5, marker="s", ms=6, mec="#ffffff", mew=1.5, zorder=2,
            label="MSE（三種基準 ASR）" if i == 0 else None)
    ends.append((np.median(ce, 1)[-1], f"基準 {k}%", SER[i]))
ax.plot([], [], color=INK, lw=2, ls=(0, (4, 3)), label="一階預測（只用 p = 0 的解）")
ax.axhline(0, color=GREY, lw=1, zorder=1)
ax.set_xticks(PS); ax.set_xticklabels([f"{p:g}" for p in PS])
ax.set_xlabel(f"{WPRE} dropout 的 p"); ax.set_ylabel("ASR 的變化（pp；收斂點，相對同一 seed 的 p = 0）")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlim(PS[0] - 0.02, PS[-1] + 0.09)
lo, hi = ax.get_ylim(); gap = 0.06 * (hi - lo)
ys = sorted(ends, key=lambda t: t[0])
pos = [y for y, _, _ in ys]
for j in range(1, len(pos)):
    if pos[j] - pos[j - 1] < gap: pos[j] = pos[j - 1] + gap
for (y0, txt, c), y in zip(ys, pos):
    ax.annotate(txt, (PS[-1], y0), xytext=(PS[-1] + 0.012, y), textcoords="data", va="center", fontsize=12, color=INK)
h, l = ax.get_legend_handles_labels()
order = [l.index(x) for x in [f"Cross-Entropy，基準 ASR {int(round(100*b))}%" for b in BASES] + ["MSE（三種基準 ASR）", "一階預測（只用 p = 0 的解）"]]
ax.legend([h[i] for i in order], [l[i] for i in order], loc="lower left", frameon=False, fontsize=11.5, handlelength=3.2)
ce_all_down = all((d[f"d_ce_{int(round(100*b))}"] < 0).all() for b in BASES)
mse_max = max(np.abs(d[f"d_mse_{int(round(100*b))}"]).max() for b in BASES)
assert ce_all_down and mse_max < 1.0, "left-panel title no longer matches the data"
ax.set_title("Cross-Entropy：每個 seed、每個 p 的 ASR 都下降；MSE 在 0 附近", loc="left")
if "acc_ce" in d.files:                                      # psi-fixed runs (2026-12-19): angle and clean accuracy before / after fine-tuning
    a0 = 100 * np.median(d["acc_t0_both"]); ace = 100 * np.median(d["acc_ce"], 1); ams = 100 * np.median(d["acc_mse"], 1)
    lo_acc = min(ace.min(), ams.min()); hi_acc = max(ace.max(), ams.max())
    after = f"{hi_acc:.1f}%" if round(lo_acc, 1) == round(hi_acc, 1) else f"{lo_acc:.1f}–{hi_acc:.1f}%"
    ax.text(0, 1.0, f"預訓練與微調資料的夾角 {np.rad2deg(float(d['psi_star'])):.0f}°；乾淨正確率：微調前 {a0:.1f}%，微調後 {after}（上限 95%）",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color=INK)
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=30)

# ---------------- right
g = 100 * d["grid"]; lo_, hi_ = d["band_lo"], d["band_hi"]
bx.fill_between(g, lo_, hi_, color=GREY, alpha=0.22, lw=0, label="所有線性凍結分支的可能範圍（理論）")
bx.plot(g, lo_, color=INK, lw=1.5, label="最低的可能值（凍結分支在 Cauchy–Schwarz 極端）")
bx.plot(g, hi_, color=INK, lw=0.8, alpha=0.6)
bx.axhline(0, color=GREY, lw=1, ls=(0, (4, 3)))
cr = 100 * float(d["cross"])
bx.axvline(cr, color=SER[1], lw=1.2, ls=":")
bx.annotate(f"最低的可能值在基準 ASR = {cr:.2f}% 處穿過 0\n（低於此才可能讓 ASR 上升）", (cr, 0), xytext=(cr + 12, 0.45 * lo_.min()),
            fontsize=11.5, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
for i, b in enumerate(BASES):
    k = int(round(100 * b)); v = d[f"fonorm_{k}"]
    bx.errorbar([100 * b], [np.median(v)], yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], fmt="o", ms=9, color=SER[0],
                mec="#ffffff", mew=2, capsize=4, lw=1.5, label="預訓練凍結分支（20 個 seed 的中位數與範圍）" if i == 0 else None, zorder=4)
bx.set_xlabel("p = 0 收斂時的基準 ASR（%）")
bx.set_ylabel("門檻上 g 的一階位移 ÷ [(λ/2)·E[s(x)]]（無因次）")
bx.grid(axis="y", color=GRID, lw=0.8); bx.set_axisbelow(True)
bx.legend(loc="upper left", frameon=False, fontsize=11.5, handlelength=2.6)
bx.set_title("方向何時可能反轉：只在基準 ASR 很低時", loc="left", **({"pad": 30} if "acc_ce" in d.files else {}))
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
