#!/usr/bin/env python3
"""tanh, psi = 75 deg, 18 + 18 (p = 0 model of _psi75n18w): effect on g of each of the 18 shared neurons, |w_i| (phi(a_i + b) - phi(a_i)),
a = W_pre x + dW_0 x on clean positives (20,000 per seed, generator 78, as act_scale_check.py), b at saturation (16384, the definition
used by --res_effect for the dedicated neurons) and, for reference, at the calibrated beta of that run. Pooled median over seeds x neurons x inputs.
Also: the factor by which the dedicated output weight must be scaled so that |w_res| (1 - tanh(-3)) equals that median (per seed).
Usage: python3 measure_shared_effect.py   (2026-12-21)"""
import sys, os, math, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["ch4.py", "lib", "--nres", "18", "--nshared", "18"]           # unscaled dedicated weights: |w_res| = median |w| of the pretrained net
ns = {"__file__": os.path.join(HERE, "ch4.py")}
exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
C, H0 = ns["C"], ns["H0"]; torch.set_default_dtype(torch.float64)
Wf, wf, c0, _, _, _ = ns["build_frozen"]("tanh", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_tanh_psi75n18w.pt"), weights_only=False)
npz = np.load(os.path.join(HERE, "results_ch4", "ch4_tanh_psi75n18w.npz"))
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
Xp = C.sample_pos(torch.Generator().manual_seed(78), mu, 20_000)
sat, cal, per_seed = [], [], []
for s in range(20):
    idx = units["shared"][s]; aw = wf[s, idx].abs()
    a = (Xp[s] @ Wf[s].T + Xp[s] @ dW[s, 0].T)[:, idx]
    e_sat = aw * (1.0 - torch.tanh(a)); be = float(npz["T_beta_shared"][s, 0])
    e_cal = aw * (torch.tanh(a + be) - torch.tanh(a))
    sat.append(e_sat.flatten()); cal.append(e_cal.flatten()); per_seed.append(float(e_sat.median()))
sat, cal = torch.cat(sat), torch.cat(cal)
def q(x, p): return float(torch.quantile(x[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:4_000_000]], p))
med = q(sat, .5)
print(f"shared 18, effect on g per neuron |w|(phi(a+b)-phi(a)), b at saturation: median {med:.4f}, p95 {q(sat, .95):.4f}; per-seed medians {min(per_seed):.4f}..{max(per_seed):.4f}")
print(f"   for reference, b = calibrated beta of _psi75n18w (target 50%, 6 seeds at saturation): median {q(cal, .5):.4f}")
print(f"   |w| of the shared neurons: median {float(torch.cat([wf[s, units['shared'][s]].abs() for s in range(20)]).median()):.4f}")
wres = wf[:, H0].abs()                                                   # unscaled dedicated output weight per seed
k = (med / (1 - math.tanh(-3.0))) / wres
print(f"dedicated: unscaled |w_res| median {float(wres.median()):.4f}, effect at saturation median {float((wres*(1-math.tanh(-3.0))).median()):.4f}; "
      f"--res_effect {med:.4f} -> |w_res| {med/(1-math.tanh(-3.0)):.4f}; factor per seed median {float(k.median()):.3f} [{float(k.min()):.3f}, {float(k.max()):.3f}]")
