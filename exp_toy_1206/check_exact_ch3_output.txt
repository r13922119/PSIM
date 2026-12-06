#!/usr/bin/env python3
"""Convergence-trend probe for Ch 4: constant step size, checkpoints every --every steps, 5 seeds, p in {0, 0.2, 0.5}.
Same frozen branch (same pretraining seeds) and psi calibration as ch4.py. Prints, per checkpoint: median over seeds of the
relative tau change (shared, median over positives), dASR (shared total / g only / tau only, separate total) vs p = 0."""
import sys, math, time, argparse, numpy as np, torch
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)

sys.argv_saved = list(sys.argv)
ap = argparse.ArgumentParser(); ap.add_argument("phi"); ap.add_argument("--lr", type=float, default=1.0); ap.add_argument("--steps", type=int, default=100000)
ap.add_argument("--every", type=int, default=10000); ap.add_argument("--psi", type=float, required=True); ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()
sys.argv = ["ch4.py", "lib"]
exec(open(_os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0])
src = open(_os.path.join(HERE, "ch4.py")).read(); exec(src[src.index("def evaluate("):src.index('if args.mode in ("main", "evalonly"):')])
S = a.seeds; P_ = (0.0, 0.2, 0.5)
torch.set_default_dtype(torch.float64)
Wf, wf, c0, a_dir, e_dir, _ = build_frozen(a.phi, 20)
Wf, wf, c0, a_dir, e_dir = Wf[:S], wf[:S], c0[:S], a_dir[:S], e_dir[:S]
torch.set_default_dtype(torch.float32)
f, df = C.phi_fn(a.phi)
mu = C.mu_at(a_dir, e_dir, math.radians(a.psi))
gu = torch.Generator().manual_seed(55); Xu, _ = C.sample(gu, mu, 20_000)
units = {"shared": [], "separate": []}
for s in range(S):
    u0 = Xu[s] @ Wf[s].T; sens = df(u0[:, :H0]).mean(0) * wf[s, :H0].abs(); sens[wf[s, :H0] >= 0] = -1
    units["shared"].append(torch.topk(sens, NR).indices); units["separate"].append(torch.arange(H0, H))
# constant-step training with checkpoints: reuse train() chunk by chunk (constant lr: pass lr0 and a huge 'steps' for the cosine)
fS, dfS = C.phi_fn(a.phi)
mus = mu[:, None, :].expand(S, 3, C.DZ).contiguous()
g = torch.Generator().manual_seed(202)
W32, w32, c032, mu32 = Wf.float(), wf.float(), c0.float(), mus.float()
p = torch.tensor(P_, dtype=torch.float32).view(1, 3, 1, 1)
dW = torch.zeros(S, 3, H, C.DS); B = 512; t0 = time.time()
for t in range(1, a.steps + 1):
    y = torch.where(torch.rand(S, 1, B, generator=g) < 0.5, 1.0, -1.0)
    z = y[..., None] * mu32[:, :1, None, :] + torch.randn(S, 1, B, C.DZ, generator=g)
    X = torch.cat([torch.ones(S, 1, B, 1), z], -1)
    u = torch.einsum("shd,sqbd->sqbh", W32, X); U = torch.rand(S, 1, B, H, generator=g)
    zp = (U >= p).float() / (1 - p) * u + torch.einsum("sqhd,sqbd->sqbh", dW, X)
    out = torch.einsum("sqbh,sh->sqb", fS(zp), w32) + c032[:, None, None]
    G = (-y * torch.sigmoid(-y * out))[..., None] * w32[:, None, None, :] * dfS(zp)
    dW -= a.lr * torch.einsum("sqbh,sqbd->sqhd", G, X.expand(S, 3, B, C.DS)) / B
    if t % a.every == 0:
        ev, _ = evaluate(a.phi, Wf, wf, c0, mu, {"T": dW.double()}, S, units, gen_seed=404)
        o = ev["T"]; base = o["asr_shared"][:, :1]; bs = o["asr_separate"][:, :1]
        md = lambda x: np.median(x, 0)
        print(f"step {t:6d} ({time.time()-t0:.0f}s) | p0.2, p0.5: rel tau shared % {np.round(100*md(o['reltau_shared'])[1:],2)} | dASR shared total {np.round(100*md(o['asr_shared']-base)[1:],2)}"
              f" g-only {np.round(100*md(o['gonly_shared']-base)[1:],2)} tau-only {np.round(100*md(o['tauonly_shared']-base)[1:],2)} | separate {np.round(100*md(o['asr_separate']-bs)[1:],2)}"
              f" | dlog g {np.round(md(o['dlogg'])[1:],3)} | ratio p0 {ratio(Wf, dW.double())[:,0].median():.3f}", flush=True)
        torch.set_default_dtype(torch.float32)
