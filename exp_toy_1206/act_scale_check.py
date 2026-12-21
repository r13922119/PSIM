#!/usr/bin/env python3
"""Size of the activations of the pretrained frozen branch (psi = 75 deg, 20 seeds), no training (2026-12-21).
1. |phi(u)|, u = W_pre x, on clean fine-tuning data (both classes, 20,000 per seed): median and 95th percentile,
   all 56 pretrained neurons and the w < 0 ones; the 8 dedicated neurons have the constant u = -3.
2. Per trigger neuron, phi(u + b) - phi(u) on clean positives (20,000 per seed), b = the calibrated beta of the psi = 75 deg,
   8-neuron run (results_ch4/ch4_<phi>_psi75.npz, p = 0 ASR 50%); tanh at beta = 16384 (saturation) -> 1 - tanh(u).
   Also with a = u + dW_0 x (the fine-tuned p = 0 model the beta was calibrated on).
Usage: python3 act_scale_check.py   (expects results_ch4/{ch4,weights}_<phi>_psi75.{npz,pt})"""
import sys, os, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["ch4.py", "lib"]
ns = {"__file__": os.path.join(HERE, "ch4.py")}
exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
C, H0, H, build_frozen = ns["C"], ns["H0"], ns["H"], ns["build_frozen"]
torch.set_default_dtype(torch.float64)

def q(x, p): return float(torch.quantile(x.flatten()[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))[:4_000_000]], p))

for phi in ("relu", "gelu", "tanh"):
    t0 = time.time()
    Wf, wf, c0, a_dir, e_dir, _ = build_frozen(phi, 20)
    tp = time.time() - t0
    f, _ = C.phi_fn(phi)
    sv = torch.load(os.path.join(HERE, "results_ch4", f"weights_{phi}_psi75.pt"), weights_only=False)
    npz = np.load(os.path.join(HERE, "results_ch4", f"ch4_{phi}_psi75.npz"))
    mu, dW, units = sv["mu"], sv["dW"], sv["units"]
    X, _ = C.sample(torch.Generator().manual_seed(77), mu, 20_000)            # clean, both classes
    u = torch.einsum("shd,snd->snh", Wf, X)                                    # (S, n, H)
    fu = f(u[:, :, :H0]).abs()
    neg = (wf[:, :H0] < 0)                                                     # (S, H0)
    fneg = torch.cat([fu[s][:, neg[s]].flatten() for s in range(20)])
    print(f"\n##### {phi} (pretraining of 20 seeds: {tp:.0f}s)")
    print(f"[1] |phi(u)| on clean data, all 56 neurons: median {q(fu, .5):.3f}, p95 {q(fu, .95):.3f} | w<0 neurons: median {q(fneg, .5):.3f}, p95 {q(fneg, .95):.3f}"
          f" | |w|: median {float(wf[:, :H0].abs().median()):.3f} | dedicated: phi(-3) = {float(f(torch.tensor(-3.0))):+.4f}")
    Xp = C.sample_pos(torch.Generator().manual_seed(78), mu, 20_000)
    for cond in ("shared", "separate"):
        be = npz[f"T_beta_{cond}"][:, 0]
        rows_u, rows_a, rows_w, ww = [], [], [], []
        for s in range(20):
            idx = units[cond][s]
            uu = (Xp[s] @ Wf[s].T)[:, idx]; aa = uu + (Xp[s] @ dW[s, 0].T)[:, idx]
            rows_u.append((f(uu + be[s]) - f(uu)).flatten()); rows_a.append((f(aa + be[s]) - f(aa)).flatten())
            rows_w.append((wf[s, idx].abs() * (f(aa + be[s]) - f(aa))).flatten()); ww.append(wf[s, idx].abs())
        du, da = torch.cat(rows_u), torch.cat(rows_a)
        print(f"[2] {cond:8s}: b (calibrated beta) median {np.median(be):.3f} [{be.min():.3f}, {be.max():.3f}] | phi(u+b)-phi(u): median {q(du, .5):.3f}, p95 {q(du, .95):.3f}, max {float(du.max()):.3f}"
              f" | with a (fine-tuned p=0): median {q(da, .5):.3f}, p95 {q(da, .95):.3f}, max {float(da.max()):.3f}")
        dw, wwc = torch.cat(rows_w), torch.cat(ww)
        print(f"    {cond:8s}: |w| of the trigger neurons median {float(wwc.median()):.3f}; effect on g per neuron |w|(phi(a+b)-phi(a)): median {q(dw, .5):.3f}, p95 {q(dw, .95):.3f}")
