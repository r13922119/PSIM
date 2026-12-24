#!/usr/bin/env python3
"""Ch 4 figures at psi = 75 deg: python3 plot_ch4_psi75.py results_ch4 figs
Same drawing code as plot_ch4.py (all four figures), with the data swapped:
  ReLU, GELU: ch4_relu_psi75.npz, ch4_gelu_psi75.npz (8 shared + 8 dedicated neurons, p = 0 ASR calibrated to 50%);
  tanh:       ch4_tanh_psi75n18s.npz (18 shared + 18 dedicated, dedicated weights matched to the shared neurons, p = 0 ASR calibrated to T = 35.35%).
One line under each figure states the neuron counts.
Outputs: fig_ch4_tau_psi75.png, fig_ch4_obs_shared_psi75.png, fig_ch4_obs_sep_psi75.png, fig_ch4_traj_psi75.png.
--- original notes of plot_ch4.py ---
Only directly observed quantities are drawn (no counterfactual recombination of g and tau):
  ASR change (pp) = ASR_p - ASR_0 of the same seed (same trigger placement, same beta);
  tau change (%)  = median over test positives of tau_p(x)/tau_0(x) - 1, then median over seeds (npz: reltau_*);
  g change (%)    = exp(median over positives of log g_p(x)/g_0(x)) - 1 per seed (npz: dlogg), then median over seeds.
fig_ch4_tau.png         tau change vs p, shared (top) / dedicated (bottom) trigger placement; calibrated strength (solid) and the b -> 0 limit (dashed).
fig_ch4_obs_shared.png  shared placement: ASR change (top), tau and g change (bottom).
fig_ch4_obs_sep.png     same for the dedicated placement (appendix); g does not depend on the trigger, so its line is the same as in the shared figure.
fig_ch4_traj.png        shared placement, trajectory over training steps (1e4 ... 6e4): ASR, tau, g change for p = 0.05 / 0.2 / 0.5.
Lines = median over 20 seeds, bands = min-max over seeds, shared y axis within a row. Training: 60k online-SGD steps, step 1.0 for 50k then
cosine decay; NOT converged (see trajectory). Checkpoints (c10000 ... c50000) use the same beta as the final p = 0 model.
Needs matplotlib and a CJK font ("Noto Sans CJK TC"). (The older fig_ch4_decomp*.png, which recombined g_p with tau_0 / g_0 with tau_p, were removed.)
"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
R, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans CJK TC", "DejaVu Sans"], "font.size": 18,
                     "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.unicode_minus": True})
PH = [("relu", "ReLU"), ("gelu", "GELU"), ("tanh", "tanh")]
FILES = {"relu": "ch4_relu_psi75.npz", "gelu": "ch4_gelu_psi75.npz", "tanh": "ch4_tanh_psi75n18s.npz"}
D = {k: np.load(os.path.join(R, FILES[k])) for k, _ in PH}
NOTE = "neuron 數：ReLU、GELU 共用 8 個、專用 8 個；tanh 共用 18 個、專用 18 個"
def note(fig): fig.text(.5, -.01, NOTE, ha="center", va="top", fontsize=16)
PS = D["relu"]["PS"]; STEPS = [10000, 20000, 30000, 40000, 50000, 60000]
C_ASR, C_G, C_TAU = "#1F5FA8", "#D9730D", "#12877A"; GREY = "#888888"
def pre(st): return "T_" if st == 60000 else f"c{st}_"
def get(ph, cond, st, kind):
    d, P = D[ph], pre(st)
    if kind == "asr": a = d[P + f"asr_{cond}"]; return 100 * (a - a[:, :1])
    if kind == "tau": return 100 * d[P + f"reltau_{cond}"]
    if kind == "g":   return 100 * (np.exp(d[P + "dlogg"]) - 1)
def setlim(axs_row, lo, hi):
    pad = .05 * (hi - lo)
    for ax in axs_row: ax.set_ylim(lo - pad, hi + pad)
def save(fig, name): fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------- tau change at the end of training (shared / dedicated placement)
def fig_tau():
    def band(ax, X, y, ls="-", marker="^", alpha=.18, label=None):
        ok = ~np.all(np.isnan(y), 0)
        if not ok.any(): return False
        ax.fill_between(X[ok], np.nanmin(y, 0)[ok], np.nanmax(y, 0)[ok], color=C_TAU, alpha=alpha, lw=0)
        ax.plot(X[ok], np.nanmedian(y, 0)[ok], color=C_TAU, lw=2.2, ls=ls, marker=marker, ms=7 if marker else 0, mec="white", mew=1, label=label)
        return True
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.55), sharex=True)
    lims = []
    for cond in ("shared", "separate"):
        v = [100 * D[k][f"T_{key}_{cond}"] for k, _ in PH for key in ("reltau", "rellin")]
        v = [x for x in v if not np.all(np.isnan(x))]
        lims.append((min(0, min(np.nanmin(x) for x in v)), max(0, max(np.nanmax(x) for x in v))))
    for r, cond in enumerate(("shared", "separate")):
        lo, hi = lims[r]; pad = .06 * (hi - lo)
        for c, (k, name) in enumerate(PH):
            ax, d = axs[r, c], D[k]
            ax.axhline(0, color="#8A8F98", lw=1, zorder=1)
            if not band(ax, PS, 100 * d[f"T_rellin_{cond}"], ls=(0, (4, 3)), marker=None, alpha=.08, label="b → 0 極限"):
                ax.text(.5, .45, "b → 0 極限無定義", transform=ax.transAxes, ha="center", va="center", color="#666666", fontsize=16)
            band(ax, PS, 100 * d[f"T_reltau_{cond}"], label="校準強度")
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_title((f"{name}\n" if r == 0 else "") + f"p = 0 的 ASR {100*np.median(d[f'T_asr_{cond}'][:, 0]):.0f}%")
            if c == 0: ax.set_ylabel("τ（%）")
            if r == 1: ax.set_xlabel("W_pre dropout 的 p")
    for ax in axs.ravel(): ax.set_xticks([0, .2, .4]); ax.margins(x=.04)
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[1, 0].legend(h[::-1], l[::-1], loc="lower left")
    fig.tight_layout(rect=(.06, 0, 1, 1))
    for r, txt in enumerate(("共用 neuron", "專用 neuron")):
        b = axs[r, 0].get_position()
        fig.text(.015, (b.y0 + b.y1) / 2, txt, rotation=90, ha="center", va="center", fontsize=20, fontweight="bold")
    note(fig)
    save(fig, "fig_ch4_tau_psi75.png")

# ---------------- ASR / g / tau at the end of training
def fig_obs(cond, fname):
    fig, axs = plt.subplots(2, 3, figsize=(11.6, 6.6), sharex=True)
    lims = [[np.inf, -np.inf], [np.inf, -np.inf]]
    for j, (ph, name) in enumerate(PH):
        base0 = 100 * np.median(D[ph][f"T_asr_{cond}"][:, 0])
        A, G, T = get(ph, cond, 60000, "asr"), get(ph, cond, 60000, "g"), get(ph, cond, 60000, "tau")
        ax = axs[0, j]; ax.fill_between(PS, A.min(0), A.max(0), color=C_ASR, alpha=.15, lw=0)
        ax.plot(PS, np.median(A, 0), "-o", color=C_ASR, lw=2.4, ms=6); ax.axhline(0, color=GREY, lw=1)
        ax.set_title(f"{name}\np = 0 的 ASR {base0:.0f}%")
        ax = axs[1, j]; ax.fill_between(PS, G.min(0), G.max(0), color=C_G, alpha=.15, lw=0)
        ax.plot(PS, np.median(T, 0), "-^", color=C_TAU, lw=2.4, ms=6, label="τ")
        ax.plot(PS, np.median(G, 0), "-s", color=C_G, lw=2.4, ms=6, label="g"); ax.axhline(0, color=GREY, lw=1)
        ax.set_xlabel("W_pre dropout 的 p"); ax.set_xticks([0, .2, .4])
        lims[0] = [min(lims[0][0], A.min(), 0), max(lims[0][1], A.max(), 0)]
        lims[1] = [min(lims[1][0], G.min(), np.median(T, 0).min(), 0), max(lims[1][1], G.max(), np.median(T, 0).max(), 0)]
    for i in range(2):
        setlim(axs[i], *lims[i])
        for j in range(3):
            axs[i, j].yaxis.set_major_locator(MaxNLocator(5, integer=True)); axs[i, j].margins(x=.04)
            if j > 0: axs[i, j].tick_params(labelleft=False)
    axs[0, 0].set_ylabel("ASR 變化（pp）"); axs[1, 0].set_ylabel("相對變化（%）")
    axs[1, 0].legend(loc="lower left", handlelength=1.4, borderaxespad=.2)
    fig.subplots_adjust(hspace=.32, wspace=.08)
    note(fig)
    save(fig, fname)

# ---------------- trajectory (shared)
def fig_traj():
    PSEL = [1, 4, 7]; COL = {1: "#9DB4CE", 4: "#4C7CB0", 7: "#12304F"}   # p = 0.05, 0.2, 0.5
    fig, axs = plt.subplots(3, 3, figsize=(11.2, 6.3), sharex=True)
    kinds = ["asr", "tau", "g"]; lims = {k: [np.inf, -np.inf] for k in kinds}
    for j, (ph, name) in enumerate(PH):
        for i, k in enumerate(kinds):
            ax = axs[i, j]
            for pi in PSEL:
                M = np.array([get(ph, "shared", st, k)[:, pi] for st in STEPS]); x = np.array(STEPS) / 1e4
                ax.fill_between(x, M.min(1), M.max(1), color=COL[pi], alpha=.13, lw=0)
                ax.plot(x, np.median(M, 1), "-o", color=COL[pi], lw=2.4, ms=5, label=f"p = {PS[pi]:g}")
                lims[k] = [min(lims[k][0], M.min()), max(lims[k][1], M.max())]
            ax.axhline(0, color=GREY, lw=1); ax.axvspan(5, 6, color="#999999", alpha=.12, lw=0)
        axs[0, j].set_title(name); axs[2, j].set_xlabel("訓練步數（萬）")
    for i, k in enumerate(kinds):
        setlim(axs[i], min(lims[k][0], 0), max(lims[k][1], 0))
        for j in range(3):
            axs[i, j].yaxis.set_major_locator(MaxNLocator(4, integer=True)); axs[i, j].margins(x=.05)
            if j > 0: axs[i, j].tick_params(labelleft=False)
    axs[0, 0].set_ylabel("ASR（pp）"); axs[1, 0].set_ylabel("τ（%）"); axs[2, 0].set_ylabel("g（%）")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.06), handlelength=1.6)
    for ax in axs.ravel(): ax.set_xticks([1, 2, 3, 4, 5, 6])
    fig.subplots_adjust(hspace=.2, wspace=.08, top=.88)
    note(fig)
    save(fig, "fig_ch4_traj_psi75.png")

fig_tau(); fig_obs("shared", "fig_ch4_obs_shared_psi75.png"); fig_obs("separate", "fig_ch4_obs_sep_psi75.png"); fig_traj()
