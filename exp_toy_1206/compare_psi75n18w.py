#!/usr/bin/env python3
"""tanh, psi = 75 deg: 18 shared + 18 dedicated with --res_effect 0.68 (ch4_tanh_psi75n18w.npz) vs 8 + 8 (ch4_tanh_psi75.npz).
All p, final model (60k steps), medians over 20 seeds [min, max], differences vs p = 0 of the same seed.
Usage: python3 compare_psi75n18w.py"""
import os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ch4")
a = np.load(os.path.join(R, "ch4_tanh_psi75.npz")); b = np.load(os.path.join(R, "ch4_tanh_psi75n18w.npz"))
PS = list(a["PS"]); assert PS == list(b["PS"])
def fm(v): return f"{np.median(v):+.2f} [{v.min():+.2f},{v.max():+.2f}]"
print(f"T (target p=0 ASR) of the 18+18 run: {100*float(b['base_target']):.3f}%")
for cond in ("shared", "separate"):
    mx = b[f"maxasr_{cond}"]
    print(f"[{cond}] 18+18: max ASR at saturation per seed, median {100*np.median(mx):.2f}%; seeds below T {int((mx < float(b['base_target'])).sum())}/20 "
          f"({', '.join(f'{100*v:.1f}' for v in np.sort(mx[mx < float(b['base_target'])]))})")
    for nm, z in (("8+8  ", a), ("18+18", b)):
        bs = z[f"T_base_{cond}"][:, 0]; be = z[f"T_beta_{cond}"][:, 0]; ra = z[f"T_asr_{cond}"][:, 0]
        print(f"   {nm}: realised p=0 test ASR median {100*np.median(ra):.2f}% [{100*ra.min():.2f}, {100*ra.max():.2f}]; calibration reached min {100*bs.min():.2f}%; beta at cap {int((be >= 16384).sum())}/20, median beta {np.median(be):.3f}")
for cond in ("shared", "separate"):
    print(f"\n-- {cond}: rows p; columns 8+8 | 18+18")
    for nm, z in (("8+8", a), ("18+18", b)):
        pass
    for q, p in enumerate(PS):
        if p == 0: continue
        cells = []
        for z in (a, b):
            asr = z[f"T_asr_{cond}"]; d = 100 * (asr[:, q] - asr[:, 0])
            cells.append(f"dASR {fm(d)} up {int((asr[:, q] > asr[:, 0]).sum())}/20 | tau {np.median(100*z[f'T_reltau_{cond}'][:, q]):+.1f}% | "
                         f"tau_lin {np.median(100*z[f'T_rellin_{cond}'][:, q]):+.1f}% | g {np.median(100*(np.exp(z['T_dlogg'][:, q])-1)):+.1f}%")
        print(f"  p{p}: 8+8: {cells[0]}\n        18+18: {cells[1]}")
print("\n-- clean accuracy (both classes, test): " + " | ".join(f"{nm} p0 {100*np.median(z['T_acc'][:,0]):.2f}% p0.5 {100*np.median(z['T_acc'][:,-1]):.2f}%" for nm, z in (("8+8", a), ("18+18", b))))
