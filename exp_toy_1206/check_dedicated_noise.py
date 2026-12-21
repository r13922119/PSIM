#!/usr/bin/env python3
"""tanh: does the dropout noise of the dedicated neurons push their pre-activation, and how large is that noise? (2026-12-21)
No training: uses saved weights. For each run (tag, its ch4.py options):
  - shift of the pre-activation a = u + dW_p x, p vs p = 0 (same seed), median over clean positives and units: dedicated, shared;
  - dropout noise in g at p (masks on u only, the p model): from the dedicated neurons vs from the 56 pretrained neurons,
    noise_D = sum_{j in D} w_j [phi(m_j u_j + v_j) - phi(u_j + v_j)], m_j = Bernoulli(1-p)/(1-p); std and mean over inputs x masks.
Usage: python3 check_dedicated_noise.py [run-name substrings]"""
import sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [("_psi75 (8+8)", "results_ch4/weights_tanh_psi75.pt", []),
        ("_psi75n18w (18+18, w x3.5)", "results_ch4/weights_tanh_psi75n18w.pt", ["--nres", "18", "--nshared", "18", "--res_effect", "0.68"]),
        ("_n36 (17 deg, 8+36)", "results_ch4/weights_tanh_n36.pt", ["--nres", "36"])]
RUNS.append(("_psi75n18s (18+18, dedicated matched to shared)", "results_ch4/weights_tanh_psi75n18s.pt", ["--nres", "18", "--nshared", "18", "--res_effect", "0.2334"]))
if len(sys.argv) > 1: RUNS = [r for r in RUNS if any(k in r[0] for k in sys.argv[1:])]   # e.g. python3 check_dedicated_noise.py _psi75n18s
PSEL = (0.05, 0.2, 0.5); n, K = 4000, 16
for name, wpath, opts in RUNS:
    path = wpath if wpath.startswith("/") else os.path.join(HERE, wpath)
    if not os.path.exists(path): print(f"{name}: missing {path}"); continue
    sys.argv = ["ch4.py", "lib"] + opts
    ns = {"__file__": os.path.join(HERE, "ch4.py")}
    exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
    C, H0, H, PS = ns["C"], ns["H0"], ns["H"], ns["PS"]
    torch.set_default_dtype(torch.float64)
    Wf, wf, c0, _, _, _ = ns["build_frozen"]("tanh", 20)
    sv = torch.load(path, weights_only=False); dW, mu, units = sv["dW"], sv["mu"], sv["units"]
    Xp = C.sample_pos(torch.Generator().manual_seed(79), mu, n)
    print(f"\n##### {name}: dedicated {H - H0}, shared {len(units['shared'][0])}, |w_res| {float(wf[0, H0:].abs()[0]):.4f} (seed 0)")
    for p in PSEL:
        q = list(PS).index(p); sh_d, sh_s, sd_D, sd_P, mn_D, sd_D0 = [], [], [], [], [], []
        gm = torch.Generator().manual_seed(80)
        for s in range(20):
            u = Xp[s] @ Wf[s].T; v0 = Xp[s] @ dW[s, 0].T; vp = Xp[s] @ dW[s, q].T
            ded = torch.arange(H0, H); shd = units["shared"][s]
            sh_d.append(float((vp - v0)[:, ded].median())); sh_s.append(float((vp - v0)[:, shd].median()))
            m = (torch.rand(n, K, H, generator=gm) >= p).double() / (1 - p)
            base = torch.tanh(u + vp)                                              # (n, H)
            dphi = (torch.tanh(m * u[:, None, :] + vp[:, None, :]) - base[:, None, :]) * wf[s]   # (n, K, H)
            nD, nP = dphi[..., H0:].sum(-1), dphi[..., :H0].sum(-1)
            uD, v0D = u[:, H0:], v0[:, H0:]                                        # same masks, dedicated v kept at its p = 0 value (no shift)
            nD0 = ((torch.tanh(m[..., H0:] * uD[:, None, :] + v0D[:, None, :]) - torch.tanh(uD + v0D)[:, None, :]) * wf[s, H0:]).sum(-1)
            sd_D0.append(float(nD0.std()))
            sd_D.append(float(nD.std())); sd_P.append(float(nP.std())); mn_D.append(float(nD.mean()))
        print(f"  p{p}: pre-activation shift vs p=0, median: dedicated {np.median(sh_d):+.3f} [{min(sh_d):+.3f}, {max(sh_d):+.3f}], shared {np.median(sh_s):+.3f}"
              f" | dropout noise in g: std from dedicated {np.median(sd_D):.3f} (if dedicated a had not moved: {np.median(sd_D0):.3f}), from the 56 pretrained {np.median(sd_P):.3f}; mean from dedicated {np.median(mn_D):+.3f}")
