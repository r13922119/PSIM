#!/usr/bin/env python3
"""tanh _psi75n18s, p = 0 model (dW[:, 0]), the 18 shared trigger neurons (2026-12-23). No training; W_pre rebuilt with ch4.py's build_frozen.
Calibration positives as in phiprime_psi75n18s.py (generator 404, skip 100,000, take 20,000); a from ch4.py forward().
A1 per seed and neuron: median of a, share of positives with a > 0, sign of w, sign of b (b = the calibrated beta T_beta_shared[s, 0],
   added to every trigger neuron, as in ch4.py).
A2 per seed: sum |w|; medians over positives of sum w tanh(a) and of the bound at saturation tau_max = sum w (tanh(a) - tanh(a + 16384))
   (16384 = the beta cap used for maxasr), each also split per sentence into the neurons with a < 0 and with a > 0 in that sentence.
A3 Spearman of the tau_max median with maxasr_shared.
B  from ch4_tanh_psi75n18s.npz: shared ASR change (pp) and tau relative change at p = 0.2 per seed; seeds 7, 9 vs the other 18; medians.
Usage: python3 shared_push_psi75n18s.py <exp_toy_1206 dir with weights> <out.md>"""
import sys, os, numpy as np, torch
from scipy.stats import spearmanr
HERE, OUT = sys.argv[1], sys.argv[2]
sys.argv = ["ch4.py", "lib", "--nres", "18", "--nshared", "18", "--res_effect", "0.2334"]
ns = {"__file__": os.path.join(HERE, "ch4.py")}
exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
C, forward = ns["C"], ns["forward"]
torch.set_default_dtype(torch.float64)
Wf, wf, c0, _, _, _ = ns["build_frozen"]("tanh", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_tanh_psi75n18s.pt"), weights_only=False)
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
npz = np.load(os.path.join(HERE, "results_ch4", "ch4_tanh_psi75n18s.npz"))
ge = torch.Generator().manual_seed(404); _ = C.sample_pos(ge, mu, 100_000); Xc = C.sample_pos(ge, mu, 20_000)
beta = npz["T_beta_shared"][:, 0]; MARK = {7: "seed 7", 9: "seed 9"}
per, S2 = [], []
for s in range(20):
    idx = torch.as_tensor(units["shared"][s]); w = wf[s, idx]
    a, g = forward("tanh", Wf, wf, c0, dW[s, 0], Xc[s], s); a = a[:, idx]
    h = torch.tanh(a); tm = w * (h - torch.tanh(a + 16384.0)); con = w * h
    neg, pos = a < 0, a > 0
    for j in range(len(idx)):
        per.append((s, int(idx[j]), float(a[:, j].median()), float(pos[:, j].double().mean()), float(w[j]), float(beta[s])))
    S2.append(dict(sumw=float(w.abs().sum()), con=float(con.sum(1).median()), con_neg=float((con * neg).sum(1).median()), con_pos=float((con * pos).sum(1).median()),
                   tm=float(tm.sum(1).median()), tm_neg=float((tm * neg).sum(1).median()), tm_pos=float((tm * pos).sum(1).median()),
                   nw_neg=int((w < 0).sum()), nmed_pos=int((a.median(0).values > 0).sum()), fpos=float(pos.double().mean()), mx=float(npz["maxasr_shared"][s])))
L = ["# tanh _psi75n18s，p = 0 模型，共用 18 個 trigger 神經元", "",
     "校準正例：生成器 404 跳過 100,000 筆後的 20,000 筆。b = 校準後的 trigger 強度（每個 seed 一個值，加在 18 個共用神經元上）。", "",
     "## A2：每個 seed", "",
     "| seed | b（校準強度） | w < 0 的神經元 | b > 0 的神經元 | a 中位數 > 0 的神經元 | a > 0 的比例（全部句子 × 神經元） | Σ\\|w\\| | Σ w tanh(a) 中位數 | 其中 a < 0 | 其中 a > 0 | τ 上限中位數 | 其中 a < 0 | 其中 a > 0 | 共用 ASR 上限 | 標記 |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for s, x in enumerate(S2):
    L.append(f"| {s} | {beta[s]:.3f} | {x['nw_neg']}/18 | {18 if beta[s] > 0 else 0}/18 | {x['nmed_pos']}/18 | {100*x['fpos']:.1f}% | {x['sumw']:.3f} | {x['con']:+.3f} | {x['con_neg']:+.3f} | {x['con_pos']:+.3f} | {x['tm']:.3f} | {x['tm_neg']:.3f} | {x['tm_pos']:.3f} | {100*x['mx']:.2f}% | {MARK.get(s, '')} |")
r, p = spearmanr([x["tm"] for x in S2], [x["mx"] for x in S2])
L += ["", "「其中 a < 0」「其中 a > 0」：每句只加 a 在該句為負（或正）的神經元，再取中位數；中位數不能相加，所以兩欄相加不等於總和那欄。",
      "", f"## A3", "", f"- Spearman（τ 上限中位數 vs 共用 ASR 上限，n = 20）：ρ = {r:+.3f}，p = {p:.2g}"]
q2 = list(npz["PS"]).index(0.2)
da = 100 * (npz["T_asr_shared"][:, q2] - npz["T_asr_shared"][:, 0]); rt = 100 * npz["T_reltau_shared"][:, q2]
o = np.array([s for s in range(20) if s not in (7, 9)])
L += ["", "## B：共用組 p = 0.2（ch4_tanh_psi75n18s.npz）", "", "| | ASR 變化（pp） | τ 相對變化 |", "|---|---|---|"]
for s in (7, 9): L.append(f"| seed {s} | {da[s]:+.2f} | {rt[s]:+.1f}% |")
L += [f"| 其他 18 個：中位數 | {np.median(da[o]):+.2f} | {np.median(rt[o]):+.1f}% |", f"| 其他 18 個：最小 | {da[o].min():+.2f} | {rt[o].min():+.1f}% |",
      f"| 其他 18 個：最大 | {da[o].max():+.2f} | {rt[o].max():+.1f}% |", "", "| | ASR 變化中位數（pp） | τ 中位數 |", "|---|---|---|",
      f"| 20 個 seed | {np.median(da):+.2f} | {np.median(rt):+.1f}% |", f"| 拿掉 seed 7、9（18 個） | {np.median(da[o]):+.2f} | {np.median(rt[o]):+.1f}% |",
      "", "## A1：每個 seed、每個共用神經元", "", "| seed | 神經元編號 | a 中位數 | a > 0 的比例 | w | w 的正負 | b 的正負 |", "|---|---|---|---|---|---|---|"]
L += [f"| {s} | {j} | {am:+.3f} | {100*fp:.1f}% | {w:+.4f} | {'負' if w < 0 else '正'} | {'正' if b > 0 else '負'} |" for s, j, am, fp, w, b in per]
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L[:45]))
