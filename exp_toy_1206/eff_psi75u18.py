#!/usr/bin/env python3
"""Dedicated output weight of _psi75u18 for ReLU and GELU (2026-12-23).
--res_effect E makes every dedicated neuron's push-to-the-limit effect |w_res| * lim_{b->inf} Delta phi(b)/b equal to E, with
Delta phi(b) = phi(a+b) - phi(a). For ReLU and GELU the limit is 1, so |w_res| = E.
E = median |w| of the 18 shared neurons, pooled over the 20 block-0 seeds x 18 neurons (psi = 75 deg). The shared neurons are chosen
exactly as ch4.py chooses them: top 18 by E[phi'(u)] |w| among the pretrained neurons with w < 0, inputs from generator 55.
Also printed: the dedicated |w| before the alignment (median |w| of the 56 pretrained neurons, median over seeds) and the smallest
number of pretrained neurons with w < 0. No training: only the pretrained networks (ch4.py build_frozen).
tanh uses E = 0.2334 instead, from measure_shared_effect.py (results_ch4/measure_shared_effect_psi75n18.txt).
Usage: python3 eff_psi75u18.py [out.txt]   (default: results_ch4/eff_psi75u18.txt next to this script)"""
import sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_ch4", "eff_psi75u18.txt")
lines = []
for phi in ("relu", "gelu"):
    sys.argv = ["ch4.py", "lib", "--nres", "18", "--nshared", "18"]
    ns = {"__file__": os.path.join(HERE, "ch4.py")}
    exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
    C, H0 = ns["C"], ns["H0"]; torch.set_default_dtype(torch.float64)
    Wf, wf, c0, a_dir, e_dir, _ = ns["build_frozen"](phi, 20)
    mu = C.mu_at(a_dir, e_dir, np.deg2rad(75.0)); f, df = C.phi_fn(phi)
    gu = torch.Generator().manual_seed(55); Xu, _ = C.sample(gu, mu, 20_000)
    sh, nneg = [], []
    for s in range(20):
        u0 = Xu[s] @ Wf[s].T; sens = df(u0[:, :H0]).mean(0) * wf[s, :H0].abs(); sens[wf[s, :H0] >= 0] = -1
        idx = torch.topk(sens, 18).indices; sh.append(wf[s, idx].abs()); nneg.append(int((wf[s, :H0] < 0).sum()))
    sh = torch.stack(sh)
    lines.append(f"{phi}: pooled median |w| of the 18 shared neurons (20 seeds x 18) = {float(sh.median()):.4f} | "
                 f"dedicated |w| before alignment, median over seeds = {float(wf[:, H0].abs().median()):.4f} | "
                 f"smallest number of w < 0 neurons = {min(nneg)}")
    print(lines[-1], flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
