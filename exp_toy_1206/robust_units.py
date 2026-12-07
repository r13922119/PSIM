#!/usr/bin/env python3
"""Robustness of the shared-placement result to how the 8 trigger units are chosen (evaluation only; training does not depend on b).
python3 robust_units.py <phi>: main choice = top-8 sensitivity E_clean[phi'(u)]|w| among pretrained units with w < 0;
alternative = 8 units drawn at random (fixed seed per model seed) among pretrained units with w < 0. Strength calibrated to p = 0 ASR 50%."""
import sys, numpy as np, torch
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)

PHI_ARG = sys.argv[1]; sys.argv = ["ch4.py", "lib"]
exec(open(_os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0])
src = open(_os.path.join(HERE, "ch4.py")).read(); exec(src[src.index("def evaluate("):src.index('if args.mode in ("main", "evalonly"):')])
phi = PHI_ARG
torch.set_default_dtype(torch.float64)
Wf, wf, c0, a_dir, e_dir, _ = build_frozen(phi, 20)
sv = torch.load(f"{HERE}/results_ch4/weights_{phi}.pt", weights_only=False)
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
rnd = {"shared": [], "separate": units["separate"]}
for s in range(20):
    neg = torch.nonzero(wf[s, :H0] < 0)[:, 0]
    gsel = torch.Generator().manual_seed(900 + s)
    rnd["shared"].append(neg[torch.randperm(len(neg), generator=gsel)[:NR]])
ev, _ = evaluate(phi, Wf, wf, c0, mu, {"T": dW}, 20, rnd, gen_seed=404)
o = ev["T"]; b = o["asr_shared"][:, :1]
md = lambda x: np.median(x, 0)
out = [f"{phi}: shared placement, 8 RANDOM units with w < 0 (p = 0 ASR median {100*np.median(b):.1f}%); medians over 20 seeds, end of training"]
for k, lab in (("asr", "dASR total"),):
    out.append(f"  {lab:14s}: " + " | ".join(f"p{p}: {100*md(o[f'{k}_shared']-b)[q]:+.2f}" for q, p in enumerate(PS) if p > 0))
out.append("  rel tau %     : " + " | ".join(f"p{p}: {100*md(o['reltau_shared'])[q]:+.1f}" for q, p in enumerate(PS) if p > 0))
out.append("  rel g %       : " + " | ".join(f"p{p}: {100*np.median(np.exp(o['dlogg'])-1,0)[q]:+.1f}" for q, p in enumerate(PS) if p > 0))
out.append("  seeds lower   : " + " | ".join(f"p{p}: {int((o['asr_shared'][:, q] < o['asr_shared'][:, 0]).sum())}/20" for q, p in enumerate(PS) if p > 0))
print("\n".join(out)); open(f"{HERE}/results_ch4/robust_units_{phi}.txt", "w").write("\n".join(out) + "\n")
np.savez(f"{HERE}/results_ch4/robust_units_{phi}.npz", **{k: v for k, v in o.items()})
