#!/usr/bin/env python3
"""tanh _psi75n18s (18 shared + 18 dedicated), p = 0 model (dW[:, 0]): phi'(a) = 1 - tanh(a)^2 of the dedicated and the shared
neurons on the base_auto calibration positives (generator 404, skip the first 100,000 draws, take the next 20,000), a from
ch4.py's forward(). No training; W_pre rebuilt with ch4.py's build_frozen (same options as the run). (2026-12-23)
Per seed: median, 10% and 90% quantiles of phi' (pooled over sentences x 18 neurons), median of a, and min / max over the
18 neurons of each neuron's phi' median; next to maxasr_separate / maxasr_shared from the run's npz (recomputed here as a check),
reaches T if max >= T. Spearman between the per-seed phi' median and the max ASR. Also phi' before fine-tuning (dW = 0).
Usage: python3 phiprime_psi75n18s.py <exp_toy_1206 dir with weights> <out.md>"""
import sys, os, numpy as np, torch
from scipy.stats import spearmanr
HERE, OUT = sys.argv[1], sys.argv[2]
sys.argv = ["ch4.py", "lib", "--nres", "18", "--nshared", "18", "--res_effect", "0.2334"]
ns = {"__file__": os.path.join(HERE, "ch4.py")}
exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
C, H0, H, forward = ns["C"], ns["H0"], ns["H"], ns["forward"]
torch.set_default_dtype(torch.float64)
Wf, wf, c0, _, _, _ = ns["build_frozen"]("tanh", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_tanh_psi75n18s.pt"), weights_only=False)
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
npz = np.load(os.path.join(HERE, "results_ch4", "ch4_tanh_psi75n18s.npz")); T = float(npz["base_target"])
ge = torch.Generator().manual_seed(404); _ = C.sample_pos(ge, mu, 100_000); Xc = C.sample_pos(ge, mu, 20_000)
f, _ = C.phi_fn("tanh")
res = {k: [] for k in ("shared", "separate")}; pre = []
for s in range(20):
    a, g = forward("tanh", Wf, wf, c0, dW[s, 0], Xc[s], s)
    for cond in ("shared", "separate"):
        idx = torch.arange(H0, H) if cond == "separate" else torch.as_tensor(units["shared"][s])
        aa = a[:, idx]; pp = 1 - torch.tanh(aa) ** 2
        tau = (wf[s, idx] * (f(aa) - f(aa + 16384.0))).sum(-1); mx = ((g - tau) <= 0).double().mean().item()
        per = pp.median(0).values
        res[cond].append(dict(med=float(pp.median()), q10=float(torch.quantile(pp.flatten(), .1)), q90=float(torch.quantile(pp.flatten(), .9)),
                              amed=float(aa.median()), nmin=float(per.min()), nmax=float(per.max()), mx_re=mx, mx=float(npz[f"maxasr_{cond}"][s])))
    u = Xc[s] @ Wf[s].T; ud = u[:, H0:H]; pre.append((float(ud.min()), float(ud.max()), float((1 - torch.tanh(ud) ** 2).median())))
L = [f"# tanh _psi75n18s，p = 0 模型，校準正例 20,000 句：φ′(a) = 1 − tanh²(a)", "", f"T = {100*T:.3f}%（npz 的 base_target）；到得了 T：ASR 上限 ≥ T。", ""]
for cond, lab in (("separate", "專用 18 個"), ("shared", "共用 18 個")):
    r = res[cond]
    L += [f"## {lab}", "", "| seed | φ′ 中位數 | φ′ 10% | φ′ 90% | a 中位數 | 各神經元 φ′ 中位數的最小 | 各神經元 φ′ 中位數的最大 | ASR 上限 | 到得了 T |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, x in enumerate(r):
        L.append(f"| {s} | {x['med']:.4f} | {x['q10']:.4f} | {x['q90']:.4f} | {x['amed']:+.3f} | {x['nmin']:.4f} | {x['nmax']:.4f} | {100*x['mx']:.2f}% | {'是' if x['mx'] >= T else '否'} |")
    med = np.array([x["med"] for x in r]); mx = np.array([x["mx"] for x in r]); am = np.array([x["amed"] for x in r])
    rho, pv = spearmanr(med, mx); rho_a, pv_a = spearmanr(am, mx)
    L += ["", f"- Spearman（每個 seed 的 φ′ 中位數 vs ASR 上限，n = 20）：ρ = {rho:+.3f}，p = {pv:.2g}",
          f"- Spearman（每個 seed 的 a 中位數 vs ASR 上限）：ρ = {rho_a:+.3f}，p = {pv_a:.2g}",
          f"- 到不了 T 的 seed：{[s for s, x in enumerate(r) if x['mx'] < T]}",
          f"- 檢查：這裡重算的 ASR 上限與 npz 的 maxasr_{cond} 最大差 {max(abs(x['mx_re'] - x['mx']) for x in r):.2e}", ""]
mn = min(p[0] for p in pre); mxu = max(p[1] for p in pre)
L += ["## 微調前（ΔW = 0）的專用神經元", "", f"- 校準正例上 a = u 的範圍：{mn:.6f} 到 {mxu:.6f}",
      f"- φ′(−3) = 1 − tanh²(3) = {1 - np.tanh(3.0)**2:.6f}；20 個 seed 的 φ′ 中位數 {np.median([p[2] for p in pre]):.6f}"]
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L))
