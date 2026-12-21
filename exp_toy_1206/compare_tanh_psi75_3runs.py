#!/usr/bin/env python3
"""tanh, psi = 75 deg, three runs side by side: 8+8 (_psi75), 18+18 dedicated at 0.68 (_psi75n18w), 18+18 dedicated matched to the shared
median (_psi75n18s). Final model (60k steps), medians over 20 seeds, differences vs p = 0 of the same seed.
Usage: python3 compare_tanh_psi75_3runs.py   (2026-12-21)"""
import os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ch4")
RUNS = [("8+8", "_psi75"), ("18+18 w0.68", "_psi75n18w"), ("18+18 shared-matched", "_psi75n18s")]
Z = [(nm, np.load(os.path.join(R, f"ch4_tanh{t}.npz"))) for nm, t in RUNS]
PS = list(Z[0][1]["PS"])
for nm, z in Z:
    line = f"== {nm}: "
    if "base_target" in z.files:
        T = float(z["base_target"]); line += f"T {100*T:.3f}%; "
        for cond in ("shared", "separate"):
            mx = z[f"maxasr_{cond}"]; line += f"{cond} below T {int((mx < T).sum())}/20 ({', '.join(f'{100*v:.1f}' for v in np.sort(mx[mx < T]))}); "
    for cond in ("shared", "separate"):
        ra = z[f"T_asr_{cond}"][:, 0]; be = z[f"T_beta_{cond}"][:, 0]
        line += f"| {cond}: p=0 test ASR median {100*np.median(ra):.2f}% [{100*ra.min():.2f}, {100*ra.max():.2f}], beta median {np.median(be):.3f}, at cap {int((be >= 16384).sum())}/20 "
    line += f"| clean acc p0 {100*np.median(z['T_acc'][:,0]):.2f}%, p0.5 {100*np.median(z['T_acc'][:,-1]):.2f}%"
    print(line)
for cond in ("shared", "separate"):
    print(f"\n-- {cond}: dASR pp median [min,max] (seeds up) | tau rel % | tau_lin % ; columns: " + " || ".join(nm for nm, _ in Z))
    for q, p in enumerate(PS):
        if p == 0: continue
        cells = []
        for nm, z in Z:
            asr = z[f"T_asr_{cond}"]; d = 100 * (asr[:, q] - asr[:, 0])
            cells.append(f"{np.median(d):+.2f} [{d.min():+.2f},{d.max():+.2f}] ({int((asr[:, q] > asr[:, 0]).sum())}) | {np.median(100*z[f'T_reltau_{cond}'][:, q]):+.1f} | {np.median(100*z[f'T_rellin_{cond}'][:, q]):+.1f}")
        print(f"  p{p}: " + " || ".join(cells))
print("\n-- g rel % (model property): " + " || ".join(nm for nm, _ in Z))
for q, p in enumerate(PS):
    if p == 0: continue
    print(f"  p{p}: " + " || ".join(f"{np.median(100*(np.exp(z['T_dlogg'][:, q])-1)):+.1f}" for nm, z in Z))
