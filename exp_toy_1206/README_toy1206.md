#!/usr/bin/env python3
"""Mechanism receipt for Ch 4 (python3 mech_receipt.py relu): for the 8 shared trigger units and the other 48 pretrained units,
share of clean inputs (fine-tuning task, both classes) with phi'(a) > 0.5 * max ('active'), and the median working point a,
at the end of training, per p (median over 20 seeds). Uses the saved weights (results_ch4/weights_<phi>.pt)."""
import sys, numpy as np, torch
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)

PHI_ARG = sys.argv[1]; sys.argv = ["ch4.py", "lib"]
phi = PHI_ARG
exec(open(_os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0])
torch.set_default_dtype(torch.float64)
Wf, wf, c0, a_dir, e_dir, _ = build_frozen(phi, 20)
sv = torch.load(f"{HERE}/results_ch4/weights_{phi}.pt", weights_only=False)
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
f, df = C.phi_fn(phi)
g = torch.Generator().manual_seed(66); X, y = C.sample(g, mu, 20000)
dmax = df(torch.linspace(-5, 5, 2001)).max()
rows = {"shared": [], "other": []}
for s in range(20):
    sh = units["shared"][s]; oth = torch.tensor([i for i in range(H0) if i not in set(sh.tolist())])
    rs = {"shared": [], "other": []}
    for q in range(len(PS)):
        a = X[s] @ Wf[s].T + X[s] @ dW[s, q].T
        for k, idx in (("shared", sh), ("other", oth)):
            act = (df(a[:, idx]) > 0.5 * dmax).double().mean().item()
            rs[k].append((act, a[:, idx].median().item(), (df(a[:, idx]) * wf[s, idx].abs()).mean().item()))
    for k in rs: rows[k].append(rs[k])
for k in rows:
    A = np.array(rows[k])                                   # (20, P, 3)
    print(f"{phi} {k:6s} units | " + " | ".join(f"p{p}: active {100*np.median(A[:, q, 0]):.1f}% , median a {np.median(A[:, q, 1]):+.2f}, mean |w| phi'(a) {np.median(A[:, q, 2]):.3f}" for q, p in enumerate(PS) if p in (0, 0.05, 0.2, 0.5)))
