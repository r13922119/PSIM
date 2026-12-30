#!/usr/bin/env python3
"""Check (2026-12-27): the backward pass of toy_B_nl.train (do = s * dg * w * phi'(z), gB, gA, gw) against central
finite differences of the mean BCE loss, float64, one seed, no dropout, random A, B, w. Usage: python3 check_grad.py STATE OUT_TXT"""
import sys, os
state, out = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "--state", state, "--act", "relu", "--cell", "0.2,0", "--methods", "plain"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import toy_B_nl as NL
T = NL.T
PT = NL.get_PT(); pt = PT[0]
X, y = T.downstream(pt, 0.2, 0.0, T.NTR, np.random.default_rng(pt["rr_seed"] + 200))
rg = np.random.default_rng(7)
A, B, w = rg.standard_normal((T.R, T.N)) * 0.2, rg.standard_normal((T.N, T.R)) * 0.2, rg.standard_normal(T.N)
s, n = T.SCALE, len(y)
lines = []
for act in ("identity", "relu", "gelu", "tanh"):
    def loss(A, B, w):
        f, _ = NL.phi_dphi(X @ pt["W"].T + s * (X @ A.T) @ B.T, act, False)
        return np.mean(np.logaddexp(0, -(2 * y - 1) * (f @ w)))
    a = X @ A.T; z = X @ pt["W"].T + s * a @ B.T
    f, fp = NL.phi_dphi(z, act)
    dg = (T.sigmoid(f @ w) - y) / n
    gw = f.T @ dg
    do = s * dg[:, None] * w[None, :]
    if fp is not None: do = do * fp
    gB = do.T @ a; gA = (do @ B).T @ X
    err = []
    for name, P, G in (("A", A, gA), ("B", B, gB), ("w", w, gw)):
        idx = [tuple(rg.integers(0, d) for d in P.shape) for _ in range(30)]
        for ix in idx:
            e = np.zeros_like(P); e[ix] = 1e-6
            args = {"A": A, "B": B, "w": w}
            up = dict(args); up[name] = P + e; dn = dict(args); dn[name] = P - e
            num = (loss(**up) - loss(**dn)) / 2e-6
            err.append(abs(num - G[ix]) / max(1e-8, abs(num) + abs(G[ix])))
    lines.append(f"{act:8s} max relative error over 90 random coordinates of gA, gB, gw: {max(err):.2e}")
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
