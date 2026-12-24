#!/usr/bin/env python3
"""ReLU, psi = 75 deg (run _psi75, 8 shared + 8 dedicated): the sum on the tau-bound page, N(x) = sum_i [w_i phi'(a_i) u_i]^2,
against the W_pre dropout rate p. No training: uses results_ch4/weights_relu_psi75.pt and rebuilds W_pre with ch4.py's build_frozen.
  sum over all 64 neurons (56 pretrained, including the 8 shared trigger neurons, and 8 dedicated; the dedicated ones have phi' = 0);
  u = W_pre x (bias inside, x0 = 1); a = u + dW_p x, the clean working point of the model fine-tuned at p (no mask);
  sentences: the 100k test positives of ch4.py evaluate() (generator 404, first draw), the same sentences as the tau figure;
  per seed: median over sentences of N_p(x) / N_0(x) - 1 (sentences with N_0(x) = 0 are dropped and counted);
  figure: median over the 20 seeds, band = min to max over seeds.
Also reported (not drawn): sigma'(g) change, same per-sentence rule.
Usage: python3 plot_ch4_relu_sum_psi75.py <out_dir>   (writes fig_ch4_relu_sum_psi75.png and relu_sum_psi75.txt)"""
import sys, os, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
sys.argv = ["ch4.py", "lib"]                                          # defaults = the _psi75 run (8 dedicated, 8 shared)
ns = {"__file__": os.path.join(HERE, "ch4.py")}
exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
C, H, PS = ns["C"], ns["H"], np.array(ns["PS"])
torch.set_default_dtype(torch.float64)
Wf, wf, c0, _, _, _ = ns["build_frozen"]("relu", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_relu_psi75.pt"), weights_only=False)
dW, mu = sv["dW"], sv["mu"]
f, df = C.phi_fn("relu")
ge = torch.Generator().manual_seed(404); Xt = C.sample_pos(ge, mu, 100_000)   # same test positives as evaluate()
S, Q = dW.shape[:2]
rel = np.full((S, Q), np.nan); relsig = np.full((S, Q), np.nan); ndrop = np.zeros(S, int)
for s in range(S):
    u = Xt[s] @ Wf[s].T
    N, SG = [], []
    for q in range(Q):
        a = u + Xt[s] @ dW[s, q].T
        N.append(((wf[s] * df(a) * u) ** 2).sum(-1))
        g = f(a) @ wf[s] + c0[s]; sg = torch.sigmoid(g); SG.append(sg * (1 - sg))
    ok = N[0] > 0; ndrop[s] = int((~ok).sum())
    for q in range(Q):
        rel[s, q] = float((N[q][ok] / N[0][ok] - 1).median())
        relsig[s, q] = float((SG[q] / SG[0] - 1).median())
q2 = int(np.where(np.isclose(PS, 0.2))[0][0])
txt = [__doc__.split("\n")[0], f"sentences with N_0(x) = 0 dropped, per seed: max {ndrop.max()} of {Xt.shape[1]}"]
for name, arr in (("sum N change %", rel), ("sigma'(g) change %", relsig)):
    txt.append(f"{name}: " + " | ".join(f"p{p:g}: {100*np.median(arr[:, q]):+.1f} [{100*arr[:, q].min():+.1f}, {100*arr[:, q].max():+.1f}]" for q, p in enumerate(PS) if p > 0))
txt.append(f"p = 0.2, sum N change % per seed: " + " ".join(f"{100*v:+.1f}" for v in rel[:, q2]))
txt.append(f"p = 0.2: seeds with a higher sum than p = 0: {int((rel[:, q2] > 0).sum())}/{S}")
open(os.path.join(OUT, "relu_sum_psi75.txt"), "w").write("\n".join(txt) + "\n"); print("\n".join(txt))

# figure: same style as fig_ch4_tau_psi75.png (plot_ch4.py rcParams, colors, band, ticks)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans CJK TC", "DejaVu Sans"], "font.size": 18,
                     "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.unicode_minus": True})
C_TAU = "#12877A"
y = 100 * rel
fig, ax = plt.subplots(figsize=(5.6, 4.2))
ax.axhline(0, color="#8A8F98", lw=1, zorder=1)
ax.fill_between(PS, y.min(0), y.max(0), color=C_TAU, alpha=.18, lw=0)
ax.plot(PS, np.median(y, 0), color=C_TAU, lw=2.2, marker="^", ms=7, mec="white", mew=1)
lo, hi = min(0, y.min()), max(0, y.max()); pad = .06 * (hi - lo); ax.set_ylim(lo - pad, hi + pad)
ax.set_title("ReLU")
ax.set_ylabel(r"$\Sigma_i\,[\,w_i\,\varphi'(a_i)\,u_i\,]^2$（%）"); ax.set_xlabel("W_pre dropout 的 p")
ax.set_xticks([0, .2, .4]); ax.margins(x=.04)
fig.tight_layout()
fig.text(.5, -.01, "加總全部 64 個 neuron：56 個預訓練（含 8 個共用）、8 個專用", ha="center", va="top", fontsize=16)
fig.savefig(os.path.join(OUT, "fig_ch4_relu_sum_psi75.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
