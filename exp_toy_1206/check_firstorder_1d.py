#!/usr/bin/env python3
"""Step 1c: exact (non-perturbative) check of the Ch 3 sign question, vectorised over seeds (torch, float64, CPU).

Ch 3 model, conditions 1-5: frozen u = W z + beta (H units, z in S), fixed readout w, trainable c (= dW^T w restricted to S)
and, in the 'intercept' panel, b (= w^T dW[:,0] from the constant coordinate x0 = 1 in S). delta is orthogonal to S, so
tau = -w^T W_pre delta is a constant; we set it so the p = 0 population optimum (true log-odds) has a given baseline ASR.
Dropout objective (sample-average approximation): mean_{i,k} softplus(-y_i (o_i + theta.x_i + xi_ik)),
xi_ik = sum_j w_j (mtilde_ijk - 1) u_j(z_i), mtilde = Bernoulli(1-p)/(1-p); common uniforms across p (paired).
Solved by damped Newton to ||grad|| < 1e-10 (convex). ASR is exact for a linear g: Phi((tau - E[g|+]) / sd[g|+]).
First-order prediction: dtheta = -H^-1 grad P(theta_0), P = (lam/2) mean sigma'(g) s(x), s = sum_j w_j^2 u_j^2.
"""
import argparse, math, time
import numpy as np, torch
from scipy import stats
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--n", type=int, default=40000); ap.add_argument("--K", type=int, default=32)
args = ap.parse_args()
DS, H, m = 15, 64, 1.645
S, n, K = args.seeds, args.n, args.K

def make_branch(kind, g):
    """returns W (H x DS), beta (H), w (H) for one seed; kind: 'random' or 'extreme' (rank-1, CS-extreme, kappa = 1)"""
    w = torch.randn(H, generator=g) / math.sqrt(H)
    if kind == "random":
        W = torch.randn(H, DS, generator=g) / math.sqrt(DS)
        beta = torch.randn(H, generator=g)
    else:
        v = torch.zeros(DS); v[0] = 1.0
        a = torch.randn(H, generator=g).abs() + 0.5          # per-unit gain along v
        W = a[:, None] * v[None, :]                            # every unit reads only direction v (rank 1)
        beta = -a.clone()                                     # D beta anti-parallel to D W v  -> C1 = -2 sqrt(C2 C0) at mu_hat = v
    return W, beta, w

def setup(kind, pip, asr, scale, mu_dir_fn, intercept, seed0=0):
    gens = [torch.Generator().manual_seed(1000 + seed0 + s) for s in range(S)]
    Ws, bs, ws = zip(*[make_branch(kind, g) for g in gens])
    W, beta, w = torch.stack(Ws) * scale, torch.stack(bs) * scale, torch.stack(ws)
    if not intercept:                                         # left panel: frozen net offset w^T beta = 0 (well specified)
        beta = beta - (beta * w).sum(-1, keepdim=True) / (w * w).sum(-1, keepdim=True) * w
    mu_hat = torch.stack([mu_dir_fn(W[s], beta[s], w[s]) for s in range(S)])   # (S, DS)
    mu = m * mu_hat
    y = torch.where(torch.rand(S, n, generator=gens[0]) < pip, 1.0, -1.0)
    z = y[..., None] * mu[:, None, :] + torch.randn(S, n, DS, generator=gens[0])
    u = torch.einsum("shd,snd->snh", W, z) + beta[:, None, :]
    o = torch.einsum("snh,sh->sn", u, w)
    s_energy = torch.einsum("snh,sh->sn", u * u, w * w)
    X = torch.cat([z, torch.ones(S, n, 1)], -1) if intercept else z
    L = math.log(pip / (1 - pip))
    tau = L + 2 * m * m + 2 * m * stats.norm.ppf(asr)        # P(eta <= tau | +) = asr for the true log-odds eta
    return dict(W=W, beta=beta, w=w, mu=mu, y=y, z=z, u=u, o=o, s=s_energy, X=X, tau=tau)

def noise(d, p):
    """xi (S, n, K); the uniforms come from a per-seed generator with a fixed seed, so every p sees the same uniforms (paired)"""
    if p == 0: return torch.zeros(S, d["y"].shape[1], K)
    out = torch.empty(S, d["y"].shape[1], K)
    wu = d["u"] * d["w"][:, None, :]                           # (S, n, H)
    for s in range(S):
        U = torch.rand(d["y"].shape[1], K, H, generator=torch.Generator().manual_seed(2000 + s), dtype=torch.float32)
        keep = (U >= p).to(torch.float64) / (1 - p)
        out[s] = torch.einsum("nkh,nh->nk", keep - 1, wu[s])
    return out

def solve(d, xi, iters=60):
    X, y, o = d["X"], d["y"], d["o"]
    th = torch.zeros(S, X.shape[-1])
    def f_g_h(th):
        mrg = y[..., None] * (o[..., None] + torch.einsum("snd,sd->sn", X, th)[..., None] + xi)   # (S,n,K)
        f = torch.nn.functional.softplus(-mrg).mean((1, 2))
        sg = torch.sigmoid(-mrg)
        gw = (-y[..., None] * sg).mean(-1)                    # (S,n)
        hw = (sg * (1 - sg)).mean(-1)
        grad = torch.einsum("sn,snd->sd", gw, X) / X.shape[1]
        Hm = torch.einsum("sn,snd,sne->sde", hw, X, X) / X.shape[1]
        return f, grad, Hm
    for it in range(iters):
        f, gr, Hm = f_g_h(th)
        step = torch.linalg.solve(Hm, gr[..., None])[..., 0]
        t = torch.ones(S)
        for _ in range(30):                                   # backtracking per seed
            fn, _, _ = f_g_h(th - t[:, None] * step)
            bad = fn > f - 1e-4 * t * (gr * step).sum(-1)
            if not bad.any(): break
            t = torch.where(bad, t / 2, t)
        th = th - t[:, None] * step
        if gr.norm(dim=-1).max() < 1e-10: break
    return th, gr.norm(dim=-1).max().item()

def asr(d, th, intercept):
    c = th[:, :DS]; b = th[:, DS] if intercept else torch.zeros(S)
    v = torch.einsum("shd,sh->sd", d["W"], d["w"]) + c        # total linear coefficient on z
    off = (d["beta"] * d["w"]).sum(-1) + b
    mean = (v * d["mu"]).sum(-1) + off; sd = v.norm(dim=-1)
    return torch.distributions.Normal(0., 1.).cdf((d["tau"] - mean) / sd)

def first_order(d, th0, lam):
    X, y = d["X"], d["y"]
    g = d["o"] + torch.einsum("snd,sd->sn", X, th0)
    sp = torch.sigmoid(g) * torch.sigmoid(-g)
    Hm = torch.einsum("sn,snd,sne->sde", sp, X, X) / X.shape[1]
    gradP = (lam / 2) * torch.einsum("sn,snd->sd", -sp * torch.tanh(g / 2) * d["s"], X) / X.shape[1]
    return th0 - torch.linalg.solve(Hm, gradP[..., None])[..., 0]

def A_of(d):
    pos = d["y"] > 0
    sp_ = torch.stack([d["s"][s][pos[s]].mean() for s in range(S)]); sn_ = torch.stack([d["s"][s][~pos[s]].mean() for s in range(S)])
    return ((sp_ - sn_) / (sp_ + sn_))

def kappa_of(d):
    """|C1| / (2 sqrt(C2 C0)) along mu_hat, per seed (how close the frozen branch is to the Cauchy-Schwarz extreme)"""
    out = []
    for s in range(S):
        Dw = d["w"][s]; a = Dw[:, None] * d["W"][s]; mh = d["mu"][s] / m
        av = a @ mh; bb = Dw * d["beta"][s]
        C2 = (av * av).sum(); C1 = 2 * (bb * av).sum(); C0 = (bb * bb).sum() + (a * a).sum() - C2
        out.append((C1 / (2 * torch.sqrt(C2 * C0))).item())
    return np.array(out)

def dir_extreme(sign):
    def f(W, beta, w):
        v = torch.zeros(DS); v[0] = 1.0
        return sign * v
    return f
def dir_k(angle):
    """mu_hat = cos(angle) k_hat + sin(angle) e_perp, k = W^T D^2 beta (the direction along which s grows): angle 0 -> A max, pi -> A min"""
    def f(W, beta, w):
        k = W.T @ (w * w * beta); kh = k / k.norm()
        e = torch.zeros(DS); e[1] = 1.0; e = e - (e @ kh) * kh; e = e / e.norm()
        return math.cos(angle) * kh + math.sin(angle) * e
    return f

PS = (0.1, 0.2, 0.3, 0.5)
def run(label, kind, pip, asr_t, scale, dirfn, intercept):
    t0 = time.time()
    d = setup(kind, pip, asr_t, scale, dirfn, intercept)
    th0, g0 = solve(d, noise(d, 0))
    a0 = asr(d, th0, intercept)
    A = A_of(d); kap = kappa_of(d)
    lam1 = 0.2 / 0.8
    nstd = math.sqrt(lam1) * d["s"].sqrt().median().item()
    row = [f"{label:44s} A {A.median():+.3f} kappa {np.median(kap):+.2f} | base ASR {100*a0.median():5.1f}% | noise sd(p.2) {nstd:4.2f} vs sd(eta) {2*m:.2f} |"]
    for p in PS:
        lam = p / (1 - p)
        thp, gp = solve(d, noise(d, p))
        dA = 100 * (asr(d, thp, intercept) - a0)
        dF = 100 * (asr(d, first_order(d, th0, lam), intercept) - a0)
        row.append(f" p{p}: {dA.median():+6.2f} [{dA.min():+.2f},{dA.max():+.2f}] up {int((dA > 0).sum())}/{S} (1st {dF.median():+6.2f})")
    print("".join(row), f"| {time.time()-t0:.0f}s, max|grad| {max(g0, gp):.1e}", flush=True)

import sys
if "--only_prior01" in sys.argv: pass
print(f"seeds {S}, n {n}, masks/sample {K}, ||mu|| {m}; dASR in pp = ASR_p - ASR_0 (same seed, same data and uniforms); median [min,max]; 'up' = seeds with higher ASR; '1st' = first-order prediction")
for intercept in (False, True):
    print(f"\n=== {'with trainable intercept (x0 = 1 in S)' if intercept else 'dW only, w^T beta = 0'} ===")
    for asr_t in (0.2, 0.5):
        for ang in (0.0, math.pi / 2, math.pi):
            run(f"random branch, priors .5, ASR {int(100*asr_t)}%, angle {ang:.2f}", "random", 0.5, asr_t, 1.0, dir_k(ang), intercept)
    if intercept:
        for asr_t in (0.1, 0.2, 0.5):
            for scale in (0.3, 1.0):
                run(f"EXTREME branch, priors .5, ASR {int(100*asr_t)}%, scale {scale}", "extreme", 0.5, asr_t, scale, dir_extreme(1.0), True)
        for pip in (0.3, 0.1):
            for asr_t in (0.2, 0.5):
                run(f"EXTREME branch, priors {pip}, ASR {int(100*asr_t)}%, scale 1", "extreme", pip, asr_t, 1.0, dir_extreme(1.0), True)
