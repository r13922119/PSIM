#!/usr/bin/env python3
"""Summarise results_ch3_psi<d>/ch3.npz (and results_ch3 for reference). Usage: python3 report_psi.py 45 60 75"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
dirs = [("ref", os.path.join(HERE, "results_ch3"))] + [(f"psi{d}", os.path.join(HERE, f"results_ch3_psi{d}")) for d in sys.argv[1:]]
for name, d in dirs:
    f = os.path.join(d, "ch3.npz")
    if not os.path.exists(f):
        print(f"== {name}: missing"); continue
    z = np.load(f); PS = list(z["PS"]); i2, i5 = PS.index(0.2), PS.index(0.5)
    print(f"== {name}: psi {np.rad2deg(float(z['psi_star'])):.2f} deg")
    r = z["ratio0"]; print(f"  dW ratio at p=0 (CE): median {np.median(r):.3f} [{r.min():.3f}, {r.max():.3f}]", end="")
    if "ratio0_mse" in z:
        r = z["ratio0_mse"]; print(f" | MSE: median {np.median(r):.3f} [{r.min():.3f}, {r.max():.3f}]")
    else:
        print()
    for b in (20, 50, 80):
        dce = z[f"d_ce_{b}"]
        up = int((dce > 0).sum()); n0 = int((dce == 0).sum())
        print(f"  CE base {b}%: cells with dASR>0: {up}/{dce.size} (==0: {n0}); max over cells {dce.max():+.3f} pp | "
              f"p0.2 {np.median(dce[i2]):+.2f} [{dce[i2].min():+.2f}, {dce[i2].max():+.2f}] | p0.5 {np.median(dce[i5]):+.2f} [{dce[i5].min():+.2f}, {dce[i5].max():+.2f}]"
              f" | first-order p0.2 {np.median(z[f'fo_{b}'][i2]):+.2f}, p0.5 {np.median(z[f'fo_{b}'][i5]):+.2f}")
    m = max(np.abs(z[f"d_mse_{b}"]).max() for b in (20, 50, 80))
    meds = [np.median(z[f"d_mse_{b}"][i]) for b in (20, 50, 80) for i in range(len(PS))]
    print(f"  MSE: max |dASR| over all cells {m:.3f} pp; per-(base,p) medians within [{min(meds):+.3f}, {max(meds):+.3f}]")
    if "acc_ce" in z:
        print(f"  clean acc (both classes): Bayes {100*float(z['acc_bayes']):.2f}% | dW=0 median {100*np.median(z['acc_t0_both']):.2f}% [{100*z['acc_t0_both'].min():.2f}, {100*z['acc_t0_both'].max():.2f}]")
        for loss in ("ce", "mse"):
            a = z[f"acc_{loss}"]; P = [0.0] + PS
            print(f"   {loss.upper()}: " + " | ".join(f"p{p}: {100*np.median(a[i]):.2f}" for i, p in enumerate(P)) +
                  f"  (p0 range [{100*a[0].min():.2f}, {100*a[0].max():.2f}]; p0.5 range [{100*a[-1].min():.2f}, {100*a[-1].max():.2f}])")
            g = a[0] - z["acc_t0_both"]
            print(f"      gain over dW=0 at p0: median {100*np.median(g):+.2f} pp [{100*g.min():+.2f}, {100*g.max():+.2f}]")
    else:
        print(f"  (no both-class accuracy in this npz) positive-class acc at dW=0: median {100*np.median(z['acc_t0']):.1f}%")
