#!/usr/bin/env python3
"""Readings for the two appendix pages redrawn at psi = 75 deg (same data as plot_ch4_psi75.py):
  app-decomp-sep (dedicated placement, end of training) and ch4-traj (shared placement, checkpoints 1e4 ... 6e4).
Usage: python3 readings_appendix_psi75.py results_ch4 > results_ch4/readings_appendix_psi75.txt
Definitions are the ones plot_ch4.py draws (all differences vs p = 0 of the same seed and the same checkpoint):
  ASR change (pp) = 100 * (ASR_p - ASR_0);  tau change (%) = 100 * reltau;  g change (%) = 100 * (exp(dlogg) - 1);
  median [min, max] over the seeds listed; "ASR higher" = number of seeds with ASR_p > ASR_0 (as in ch4.py).
tanh: seeds whose calibration hit the beta cap (beta = 16384, saturation; p = 0 calibration ASR below T = 35.35%) are listed
separately from the seeds calibrated to T. Dedicated: 10 capped seeds; shared: 2 capped seeds."""
import sys, os, numpy as np
R = sys.argv[1]
FILES = {"relu": "ch4_relu_psi75.npz", "gelu": "ch4_gelu_psi75.npz", "tanh": "ch4_tanh_psi75n18s.npz"}
NAME = {"relu": "ReLU", "gelu": "GELU", "tanh": "tanh"}
D = {k: np.load(os.path.join(R, f)) for k, f in FILES.items()}
CAP = 16384.0
STEPS = [10000, 20000, 30000, 40000, 50000, 60000]
def pre(st): return "T_" if st == 60000 else f"c{st}_"
def stat(v, fmt="+.2f"): return f"{np.median(v):{fmt}} [{v.min():{fmt}}, {v.max():{fmt}}]"
def row(d, cond, P, q, sel):
    a = d[P + f"asr_{cond}"][sel]
    da = 100 * (a[:, q] - a[:, 0]); t = 100 * d[P + f"reltau_{cond}"][sel][:, q]; g = 100 * (np.exp(d[P + "dlogg"][sel][:, q]) - 1)
    up = int((a[:, q] > a[:, 0]).sum())
    return (f"p=0 ASR {np.median(100 * a[:, 0]):.2f}% | ASR change pp {stat(da)} | tau % {stat(t, '+.1f')} | g % {stat(g, '+.1f')} "
            f"| ASR higher {up}/{len(a)}")
def groups(k, cond):
    d = D[k]; n = d[f"T_asr_{cond}"].shape[0]; allsel = np.arange(n)
    if k != "tanh": return [("all seeds", allsel)]
    cap = d[f"T_beta_{cond}"][:, 0] >= CAP
    ids = lambda m: ", ".join(str(int(i)) for i in np.where(m)[0])
    out = [("all seeds", allsel), (f"calibrated to T (seeds {ids(~cap)})", np.where(~cap)[0])]
    if cap.any(): out.append((f"beta at cap, calibration ASR at saturation below T (seeds {ids(cap)})", np.where(cap)[0]))
    return out
for k in D:
    PS = D[k]["PS"]; q2 = int(np.where(np.isclose(PS, 0.2))[0][0])
    print(f"##### {NAME[k]}  ({FILES[k]})")
    print("-- app-decomp-sep: dedicated placement, end of training (60k steps), p = 0.2")
    for lab, sel in groups(k, "separate"): print(f"   {lab}: " + row(D[k], "separate", "T_", q2, sel))
    print("-- ch4-traj: shared placement, p = 0.2, by checkpoint (each vs p = 0 at the same checkpoint)")
    for lab, sel in groups(k, "shared"):
        print(f"   {lab}:")
        for st in STEPS: print(f"     step {st:>5}: " + row(D[k], "shared", pre(st), q2, sel))
    print()
