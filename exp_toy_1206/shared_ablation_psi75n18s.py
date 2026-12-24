#!/usr/bin/env python3
"""tanh _psi75n18s, p = 0 model (dW[:, 0]), the 18 shared neurons (2026-12-23). No training; W_pre rebuilt with ch4.py's build_frozen.
Data, generator 404: skip 100,000 positives, take the next 20,000 positives (base_auto calibration set, as in phiprime_psi75n18s.py),
then draw 20,000 negatives from the same generator (z = -mu + noise, x0 = 1).
Per seed:
  g median and the shared contribution sum_{i in shared} w_i tanh(a_i), median, on the calibration positives (a, g from ch4.py forward);
  mean-ablation: tanh(a_i) of the 18 shared neurons replaced by its mean over the clean data of both classes (20,000 positives +
  20,000 negatives, per seed and neuron); change of the g median on the positives (median after - median before), and clean accuracy
  on the 40,000 sentences (g > 0 = positive) before / after;
  next to maxasr_shared (npz) and the shared phi' median (as in phiprime_psi75n18s.py). Spearman over the 20 seeds.
Usage: python3 shared_ablation_psi75n18s.py <exp_toy_1206 dir with weights> <out.md>"""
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
npz = np.load(os.path.join(HERE, "results_ch4", "ch4_tanh_psi75n18s.npz")); T = float(npz["base_target"])
ge = torch.Generator().manual_seed(404); _ = C.sample_pos(ge, mu, 100_000); Xc = C.sample_pos(ge, mu, 20_000)
zn = -mu[:, None, :] + torch.randn(mu.shape[0], 20_000, C.DZ, generator=ge); Xn = torch.cat([torch.ones(mu.shape[0], 20_000, 1), zn], -1)
R = []
for s in range(20):
    idx = torch.as_tensor(units["shared"][s])
    ap, gp = forward("tanh", Wf, wf, c0, dW[s, 0], Xc[s], s); an, gn = forward("tanh", Wf, wf, c0, dW[s, 0], Xn[s], s)
    hp, hn = torch.tanh(ap[:, idx]), torch.tanh(an[:, idx])
    cp = hp @ wf[s, idx]; cn = hn @ wf[s, idx]
    m = torch.cat([hp, hn]).mean(0)                                   # per-neuron mean over clean data, both classes
    cm = m @ wf[s, idx]
    gp_ab, gn_ab = gp - cp + cm, gn - cn + cm
    acc = lambda a, b: float((torch.cat([a > 0, b <= 0])).double().mean())
    R.append(dict(g=float(gp.median()), contrib=float(cp.median()), dg=float(gp_ab.median() - gp.median()),
                  acc0=100 * acc(gp, gn), acc1=100 * acc(gp_ab, gn_ab), accp0=100 * float((gp > 0).double().mean()), accp1=100 * float((gp_ab > 0).double().mean()),
                  accn0=100 * float((gn <= 0).double().mean()), accn1=100 * float((gn_ab <= 0).double().mean()),
                  phip=float((1 - torch.tanh(ap[:, idx]) ** 2).median()), mx=float(npz["maxasr_shared"][s])))
L = ["# tanh _psi75n18s，p = 0 模型，共用 18 個神經元：g、共用貢獻、mean-ablation", "",
     f"T = {100*T:.3f}%。正例：生成器 404 跳過 100,000 筆後的 20,000 筆（校準正例）；負例：同一生成器接著抽 20,000 筆。", "",
     "| seed | g 中位數 | 共用貢獻 Σ wᵢ tanh(aᵢ) 中位數 | ablation 後 g 中位數的變化 | 正確率（兩類）原本 | ablation 後 | 正確率變化（pp） | 共用 ASR 上限 | 共用 φ′ 中位數 | 標記 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for s, x in enumerate(R):
    mark = "seed 7" if s == 7 else ("seed 9" if s == 9 else "")
    L.append(f"| {s} | {x['g']:+.3f} | {x['contrib']:+.3f} | {x['dg']:+.3f} | {x['acc0']:.2f}% | {x['acc1']:.2f}% | {x['acc1']-x['acc0']:+.2f} | {100*x['mx']:.2f}% | {x['phip']:.4f} | {mark} |")
A = lambda k: np.array([x[k] for x in R]); dacc = A("acc1") - A("acc0")
L += ["", "Spearman（n = 20）："]
for lab, u, v in (("g 中位數 vs 共用 ASR 上限", A("g"), A("mx")), ("共用貢獻中位數 vs 共用 ASR 上限", A("contrib"), A("mx")),
                  ("ablation 的正確率變化 vs 共用 ASR 上限", dacc, A("mx")), ("共用 φ′ 中位數 vs 共用貢獻中位數", A("phip"), A("contrib"))):
    r, p = spearmanr(u, v); L.append(f"- {lab}：ρ = {r:+.3f}，p = {p:.2g}")
L += ["", "分類別的正確率（%）：", "", "| seed | 正例 原本 | 正例 ablation 後 | 負例 原本 | 負例 ablation 後 |", "|---|---|---|---|---|"]
L += [f"| {s} | {x['accp0']:.2f} | {x['accp1']:.2f} | {x['accn0']:.2f} | {x['accn1']:.2f} |" for s, x in enumerate(R)]
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L))
