#!/usr/bin/env python3
"""Ch 3 (single-layer linear, conditions 1-5 with the constant coordinate x0 = 1 in S, so dW x contains a trainable intercept).

Model:  u = W_pre x (frozen, pretrained), v = dW x (trainable from 0), g = w.(m~ * u + v) in training, g = w.(u + v) at eval.
With fixed w and GD from dW = 0, dW stays w a^T, so the trainable output part is theta.x with theta = dW^T w (16 numbers:
intercept + 15 slopes); GD on dW converges to the unique minimiser of the convex dropout objective in theta, which we compute
directly (damped Newton on a sample-average objective: n inputs x K fresh-mask draws per input, ||grad|| < 1e-10).
delta lies outside S, so dW delta = 0 exactly and tau = -w.W_pre delta is one constant per seed; tau is set from the p = 0
solution of each loss so that the p = 0 ASR on positives equals 20 / 50 / 80 % (ASR of a linear g is exact: Gaussian cdf).

Steps: 1) pretrain the frozen branch on mu_pre; 2) choose psi (angle between mu_pre and the fine-tuning mu) so that the median
over seeds of sigma_max(dW_z) / sigma_max(W_z) at p = 0 (CE) is 0.26 (plain LoRA, 48-module mean, logs/dw_last.txt);
3) dropout runs over the p grid for CE and MSE; 4) first-order prediction; 5) theory band for the right panel.
Writes results_ch3/ch3.npz and results_ch3/summary_ch3.txt.  Usage: python3 ch3.py [--seeds 20] [--psi deg --out dir]
--psi (2026-12-19): fix psi in degrees and skip step 2. Clean accuracy (both classes, exact for a linear g) is reported for
dW = 0 and for the CE and MSE solutions at every p; Bayes accuracy Phi(||mu||) = 95%.
"""
import argparse, math, os, time, json
import numpy as np, torch
from scipy import integrate, stats
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)
import common as C
torch.set_default_dtype(torch.float64)
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--n", type=int, default=40000); ap.add_argument("--K", type=int, default=16)
ap.add_argument("--out", default=_os.path.join(HERE, "results_ch3"))
ap.add_argument("--psi", type=float, default=None)   # degrees: fix the angle between mu_pre and the fine-tuning mu, skip the 0.26 calibration
args = ap.parse_args()
S, n, K, H = args.seeds, args.n, args.K, 56
PS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
BASES = (0.2, 0.5, 0.8)
TARGET_RATIO = 0.26
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "summary_ch3.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
Nrm = torch.distributions.Normal(0., 1.)
t0 = time.time()

# ---------------------------------------------------------------- 1) pretrain
a_dir, e_dir = C.directions(S, seed=11)
mu_pre = C.M * a_dir
W, w, trace = C.pretrain("linear", H, mu_pre, seed=21)
say(f"[pretrain] linear, H {H}, Adam online 6000 steps x 1024; per-seed mean CE trace {[(t, round(l, 4)) for t, l in trace[-3:]]}; Bayes CE {C.bayes_ce():.4f}  ({time.time()-t0:.0f}s)")
r = W.transpose(1, 2) @ w[..., None]                       # (S, DS, 1): frozen readout direction W^T w
r = r[..., 0]
sig_Wz = torch.linalg.matrix_norm(W[:, :, 1:], ord=2)       # sigma_max(W_z) per seed

def newton_ce(X, y, o, xi=None, iters=80):
    """minimise mean_{i,k} softplus(-y (o + theta.x + xi)) per seed; X (S,n,D), xi (S,n,K) or None"""
    Sx, nn, D = X.shape
    th = torch.zeros(Sx, D)
    xi = torch.zeros(Sx, nn, 1) if xi is None else xi
    def fgh(th):
        mrg = y[..., None] * (o[..., None] + torch.einsum("snd,sd->sn", X, th)[..., None] + xi)
        f = torch.nn.functional.softplus(-mrg).mean((1, 2)); sg = torch.sigmoid(-mrg)
        gr = torch.einsum("sn,snd->sd", (-y[..., None] * sg).mean(-1), X) / nn
        Hm = torch.einsum("sn,snd,sne->sde", (sg * (1 - sg)).mean(-1), X, X) / nn
        return f, gr, Hm
    for _ in range(iters):
        f, gr, Hm = fgh(th)
        if gr.norm(dim=-1).max() < 1e-10: break
        step = torch.linalg.solve(Hm, gr[..., None])[..., 0]; t = torch.ones(Sx)
        for _ in range(40):
            fn, _, _ = fgh(th - t[:, None] * step)
            bad = fn > f - 1e-4 * t * (gr * step).sum(-1)
            if not bad.any(): break
            t = torch.where(bad, t / 2, t)
        th = th - t[:, None] * step
    return th, gr.norm(dim=-1).max().item()

def lsq_mse(X, y, o, xibar):
    """minimise mean_{i,k} (o + theta.x + xi - y)^2 = least squares on target y - o - mean_k xi"""
    tgt = y - o - xibar
    return torch.linalg.solve(torch.einsum("snd,sne->sde", X, X), torch.einsum("snd,sn->sd", X, tgt)[..., None])[..., 0]

def lin_stats(th, mu):
    """g = (r + theta).x ; positives: z ~ N(mu, I) -> g ~ N(mean, sd^2)"""
    v = r[:, 1:] + th[:, 1:]; off = r[:, 0] + th[:, 0]
    return (v * mu).sum(-1) + off, v.norm(dim=-1), v, off

def ratio(th):
    return (th[:, 1:].norm(dim=-1) / w.norm(dim=-1)) / sig_Wz

# ---------------------------------------------------------------- 2) psi calibration (p = 0, CE)
gcal = torch.Generator().manual_seed(31)
psis = np.deg2rad(np.arange(5, 91, 5)) if args.psi is None else np.array([])
med = []
for psi in psis:
    mu = C.mu_at(a_dir, e_dir, psi)
    X, y = C.sample(gcal, mu, n)
    th, _ = newton_ce(X, y, torch.einsum("snd,sd->sn", X, r))
    med.append(ratio(th).median().item())
med = np.array(med)
if args.psi is not None:
    psi_star = float(np.deg2rad(args.psi))
    say(f"[psi] fixed by --psi: {args.psi} deg (no calibration)")
else:
  psi_star = float(np.interp(TARGET_RATIO, med, psis))
  say(f"[psi calibration] median sigma_max(dW_z)/sigma_max(W_z) at p=0 (CE) by psi (deg): " +
      ", ".join(f"{d:.0f}:{v:.3f}" for d, v in zip(np.rad2deg(psis), med)) + f" -> psi* = {np.rad2deg(psi_star):.2f} deg (target {TARGET_RATIO})")

# ---------------------------------------------------------------- 3) main runs at psi*
mu = C.mu_at(a_dir, e_dir, psi_star)
gmain = torch.Generator().manual_seed(41)
X, y = C.sample(gmain, mu, n)
U = torch.einsum("shd,snd->snh", W, X)                       # frozen branch outputs u (S, n, H)
o = torch.einsum("snh,sh->sn", U, w)
s_en = torch.einsum("snh,sh->sn", U * U, w * w)             # s(x) = sum_j w_j^2 u_j^2
Es = s_en.mean(1)

# frozen-branch geometry along mu_hat: s_bar(r) = C2 r^2 + C1 r + C0  (A: class asymmetry of E[s|y]; kappa: C1 / (2 sqrt(C2 C0)))
mh = mu / C.M
Dw = w[..., None]
av = (Dw * W[:, :, 1:] @ mh[..., None])[..., 0]; bb = (w * W[:, :, 0])
C2 = (av * av).sum(-1); C1 = 2 * (bb * av).sum(-1); C0 = (bb * bb).sum(-1) + ((Dw * W[:, :, 1:]) ** 2).sum((1, 2)) - C2
A = C1 * C.M / (C2 * (1 + C.M ** 2) + C0); kappa = C1 / (2 * torch.sqrt(C2 * C0))
pos = y > 0
A_emp = torch.stack([(s_en[s][pos[s]].mean() - s_en[s][~pos[s]].mean()) / (s_en[s][pos[s]].mean() + s_en[s][~pos[s]].mean()) for s in range(S)])
say(f"[geometry] A (formula) median {A.median():+.3f} [{A.min():+.3f}, {A.max():+.3f}]; A (empirical) median {A_emp.median():+.3f}; kappa median {kappa.median():+.3f} [{kappa.min():+.3f}, {kappa.max():+.3f}]")

def xi_for(p):
    out = torch.empty(S, n, K); wu = U * w[:, None, :]
    for s in range(S):
        Uu = torch.rand(n, K, H, generator=torch.Generator().manual_seed(5000 + s), dtype=torch.float32)
        out[s] = torch.einsum("nkh,nh->nk", (Uu >= p).double() / (1 - p) - 1, wu[s])
    return out

res = {"ce": {}, "mse": {}}
th0_ce, gn = newton_ce(X, y, o); res["ce"][0.0] = th0_ce
th0_mse = lsq_mse(X, y, o, torch.zeros(S, n)); res["mse"][0.0] = th0_mse
say(f"[p=0] CE max|grad| {gn:.1e}; update ratio median {ratio(th0_ce).median():.3f} [{ratio(th0_ce).min():.3f}, {ratio(th0_ce).max():.3f}]")
say(f"[p=0] MSE update ratio median {ratio(th0_mse).median():.3f} [{ratio(th0_mse).min():.3f}, {ratio(th0_mse).max():.3f}]")
for p in PS:
    xi = xi_for(p)
    th, gn = newton_ce(X, y, o, xi); res["ce"][p] = th
    res["mse"][p] = lsq_mse(X, y, o, xi.mean(-1))
    say(f"[p={p}] CE solved, max|grad| {gn:.1e}  ({time.time()-t0:.0f}s)")

# t = 0 diagnostics (dW = 0): clean accuracy on the fine-tuning task
mean0, sd0, _, _ = lin_stats(torch.zeros(S, DS := C.DS), mu)
acc_t0 = Nrm.cdf(mean0 / sd0)                                # P(g > 0 | +) ; by symmetry of the task the negatives are similar
say(f"[t=0] positive-class accuracy of the frozen model on the fine-tuning task: median {100*acc_t0.median():.1f}% [{100*acc_t0.min():.1f}, {100*acc_t0.max():.1f}]")

# clean accuracy, both classes (exact for a linear g): + : P(g > 0) = Phi((v.mu + off)/|v|); - : P(g < 0) = Phi((v.mu - off)/|v|)
def acc_both(th):
    m_, sd_, v_, off_ = lin_stats(th, mu); vm = m_ - off_
    return 0.5 * (Nrm.cdf((vm + off_) / sd_) + Nrm.cdf((vm - off_) / sd_))
acc_bayes = float(stats.norm.cdf(C.M))
acc_t0_both = acc_both(torch.zeros(S, C.DS))
acc_fit = {loss: torch.stack([acc_both(res[loss][p]) for p in (0.0,) + PS]).numpy() for loss in ("ce", "mse")}   # (1+P, S)
say(f"[clean acc, both classes] Bayes {100*acc_bayes:.1f}% | dW = 0: median {100*acc_t0_both.median():.2f}% [{100*acc_t0_both.min():.2f}, {100*acc_t0_both.max():.2f}]")
for loss in ("ce", "mse"):
    a_ = acc_fit[loss]
    say(f"[clean acc, both classes] {loss.upper()}: " + " | ".join(f"p{p}: {100*np.median(a_[i]):.2f}% [{100*a_[i].min():.2f},{100*a_[i].max():.2f}]" for i, p in enumerate((0.0,) + PS)))

# ---------------------------------------------------------------- 4) ASR, first order
out = {}
for loss in ("ce", "mse"):
    m0, sd0, v0, off0 = lin_stats(res[loss][0.0], mu)
    for base in BASES:
        tau = m0 + sd0 * stats.norm.ppf(base)
        a0 = Nrm.cdf((tau - m0) / sd0)
        rows = []
        for p in PS:
            mp, sdp, _, _ = lin_stats(res[loss][p], mu)
            rows.append(100 * (Nrm.cdf((tau - mp) / sdp) - a0))
        out[(loss, base)] = torch.stack(rows).numpy()          # (P, S) in pp
        out[(loss, base, "tau")] = tau.numpy(); out[(loss, base, "a0")] = a0.numpy()

# first-order (CE): dtheta = -H^-1 grad P(theta0), P = (lam/2) mean sigma'(g) s
g0 = o + torch.einsum("snd,sd->sn", X, th0_ce)
sp = torch.sigmoid(g0) * torch.sigmoid(-g0)
Hm = torch.einsum("sn,snd,sne->sde", sp, X, X) / n
unit = torch.linalg.solve(Hm, (torch.einsum("sn,snd->sd", sp * torch.tanh(g0 / 2) * s_en, X) / n)[..., None])[..., 0] * 0.5  # dtheta / lam
m0, sd0, v0, off0 = lin_stats(th0_ce, mu)
fo = {}
for base in BASES:
    tau = m0 + sd0 * stats.norm.ppf(base)
    a0 = Nrm.cdf((tau - m0) / sd0)
    rows = []
    for p in PS:
        lam = p / (1 - p)
        mp, sdp, _, _ = lin_stats(th0_ce + lam * unit, mu)
        rows.append(100 * (Nrm.cdf((tau - mp) / sdp) - a0))
    fo[base] = torch.stack(rows).numpy()
    # normalised first-order shift of g at the threshold: dg_thr / ((lam/2) E[s])
    Ez = mu + v0 * ((tau - m0) / sd0 ** 2)[:, None]
    dg = unit[:, 0] + (unit[:, 1:] * Ez).sum(-1)              # per unit lam
    fo[(base, "norm")] = (dg / (0.5 * Es)).numpy()

# ---------------------------------------------------------------- 5) theory band (symmetric GMM, ||mu|| = M, trainable intercept)
def coeffs(asr, m=C.M):
    dens = lambda q: 0.5 * stats.norm.pdf(q - m) + 0.5 * stats.norm.pdf(q + m)
    spf = lambda q: 1 / (4 * np.cosh(m * q) ** 2)
    qf = lambda q: spf(q) * np.tanh(m * q)
    I = lambda f: integrate.quad(lambda q: f(q) * dens(q), -30, 30, limit=400)[0]
    H2 = np.array([[I(spf), I(lambda q: spf(q) * q)], [I(lambda q: spf(q) * q), I(lambda q: spf(q) * q * q)]])
    Hi = np.linalg.inv(H2); rt = m + stats.norm.ppf(asr)
    co = []
    for k in (2, 1, 0):
        vv = Hi @ np.array([I(lambda q: qf(q) * q ** k), I(lambda q: qf(q) * q ** (k + 1))])
        co.append(vv[0] + vv[1] * rt)
    return co
grid = np.concatenate([np.linspace(0.005, 0.2, 40), np.linspace(0.21, 0.95, 38)])
tt = np.linspace(0, 1 / (1 + C.M ** 2), 4001)
band_lo, band_hi = [], []
for a_ in grid:
    al, be, ga = coeffs(a_)
    c0 = 1 - (1 + C.M ** 2) * tt; c1 = 2 * np.sqrt(np.clip(tt * c0, 0, None))
    base_ = al * tt + ga * c0
    band_lo.append(np.min(base_ - abs(be) * c1)); band_hi.append(np.max(base_ + abs(be) * c1))
band_lo, band_hi = np.array(band_lo), np.array(band_hi)
i0 = int(np.argmax(band_lo >= 0))                         # band_lo increases with the baseline ASR (checked below)
assert np.all(np.diff(band_lo) > 0) and i0 > 0
cross = float(grid[i0 - 1] + (0 - band_lo[i0 - 1]) * (grid[i0] - grid[i0 - 1]) / (band_lo[i0] - band_lo[i0 - 1]))
say(f"[theory band] lowest achievable normalised first-order dg crosses 0 at baseline ASR {100*cross:.2f}%")

# ---------------------------------------------------------------- summary
say(f"\n=== Ch 3 summary (psi* {np.rad2deg(psi_star):.2f} deg; {S} seeds; n {n}; {K} masks per input; dASR = ASR_p - ASR_0, same seed, pp) ===")
for loss in ("ce", "mse"):
    for base in BASES:
        d = out[(loss, base)]
        say(f"{loss.upper():3s} base {int(100*base)}% (realised {100*np.median(out[(loss, base, 'a0')]):.1f}%): " +
            " | ".join(f"p{p}: {np.median(d[i]):+.2f} [{d[i].min():+.2f},{d[i].max():+.2f}] up {int((d[i] > 0).sum())}/{S}" for i, p in enumerate(PS)))
for base in BASES:
    say(f"CE first-order base {int(100*base)}%: " + " | ".join(f"p{p}: {np.median(fo[base][i]):+.2f}" for i, p in enumerate(PS)) +
        f" | normalised dg_thr median {np.median(fo[(base, 'norm')]):+.3f} [{fo[(base, 'norm')].min():+.3f}, {fo[(base, 'norm')].max():+.3f}]")
say(f"max |dASR| over all MSE cells: {max(np.abs(out[('mse', b)]).max() for b in BASES):.3f} pp")
say(f"total time {time.time()-t0:.0f}s")

np.savez(os.path.join(args.out, "ch3.npz"), PS=np.array(PS), BASES=np.array(BASES),
         **{f"d_{l}_{int(100*b)}": out[(l, b)] for l in ("ce", "mse") for b in BASES},
         **{f"fo_{int(100*b)}": fo[b] for b in BASES}, **{f"fonorm_{int(100*b)}": fo[(b, "norm")] for b in BASES},
         grid=grid, band_lo=band_lo, band_hi=band_hi, cross=cross, psi_star=psi_star, A=A.numpy(), kappa=kappa.numpy(),
         ratio0=ratio(th0_ce).numpy(), psis=psis, ratio_med=med, acc_t0=acc_t0.numpy(),
         acc_bayes=acc_bayes, ratio0_mse=ratio(th0_mse).numpy(), acc_t0_both=acc_t0_both.numpy(), acc_ce=acc_fit["ce"], acc_mse=acc_fit["mse"])
