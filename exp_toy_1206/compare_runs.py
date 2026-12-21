#!/usr/bin/env python3
"""Compare a variant run (ch4_<phi><suffix>.npz) with the original run (ch4_<phi>.npz): baseline ASR and beta per placement,
update ratio, clean accuracy before (t = 0) and after fine-tuning, dASR / tau / g changes vs p = 0 (same seed), training trajectory.
Usage: python3 compare_runs.py _psi75 relu [gelu tanh]"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results_ch4")
PSEL = (0.05, 0.2, 0.5)
suf = sys.argv[1]
def med(x): return np.median(x)
def fm(v): return f"{med(v):+.2f} [{v.min():+.2f},{v.max():+.2f}]" if np.all(np.isfinite(v)) else "nan"

for phi in sys.argv[2:]:
    a = np.load(os.path.join(R, f"ch4_{phi}.npz")); b = np.load(os.path.join(R, f"ch4_{phi}{suf}.npz"))
    PS = list(a["PS"]); assert PS == list(b["PS"])
    A, B = "orig", suf.strip("_")
    print(f"\n######## {phi}: original ({A}) vs {B}; 20 seeds; medians over seeds [min, max]")
    print(f"psi: {A} {np.rad2deg(float(a['psi_star'])):.2f} deg, {B} {np.rad2deg(float(b['psi_star'])):.2f} deg")
    for cond in ("separate", "shared"):
        for nm, z in ((A, a), (B, b)):
            bs = z[f"T_base_{cond}"][:, 0]; be = z[f"T_beta_{cond}"][:, 0]; ra = z[f"T_asr_{cond}"][:, 0]
            print(f"[base {cond:8s} {nm:6s}] calibration ASR reached: min {100*bs.min():.1f}% median {100*med(bs):.1f}% | seeds at 50%: {int((bs >= 0.4995).sum())}/20 | "
                  f"realised p=0 test ASR median {100*med(ra):.2f}% [{100*ra.min():.2f}, {100*ra.max():.2f}] | beta median {med(be):.3f}, at cap {int((be >= 16384).sum())}/20")
    print(f"[model] update ratio at p=0 median: {A} {med(a['ratio0']):.3f} [{a['ratio0'].min():.3f}, {a['ratio0'].max():.3f}], {B} {med(b['ratio0']):.3f} [{b['ratio0'].min():.3f}, {b['ratio0'].max():.3f}]")
    for nm, z in ((A, a), (B, b)):
        t0 = 100 * z["t0_acc"][:, 0]; T = 100 * z["T_acc"]
        print(f"[clean acc, both classes, 20k test] {nm}: before (dW=0) {med(t0):.2f}% [{t0.min():.2f}, {t0.max():.2f}] | after: " +
              " | ".join(f"p{p}: {med(T[:, i]):.2f}" for i, p in enumerate(PS)) + f"  (p0 range [{T[:,0].min():.2f}, {T[:,0].max():.2f}])")
    def rows(z, tag, cond):
        asr = z[f"{tag}_asr_{cond}"]; d = 100 * (asr - asr[:, :1]); out = {}
        for p in PSEL:
            q = PS.index(p)
            out[p] = dict(dasr=d[:, q], reltau=100 * z[f"{tag}_reltau_{cond}"][:, q], rellin=100 * z[f"{tag}_rellin_{cond}"][:, q],
                          g=100 * (np.exp(z[f"{tag}_dlogg"][:, q]) - 1), up=int((asr[:, q] > asr[:, 0]).sum()))
        return out
    for cond in ("separate", "shared"):
        print(f"-- {cond}: final model (60k steps), differences vs p=0 same seed")
        ra, rb = rows(a, "T", cond), rows(b, "T", cond)
        for p in PSEL:
            x, y = ra[p], rb[p]
            print(f"  p{p}: dASR pp {A} {fm(x['dasr'])} | {B} {fm(y['dasr'])}")
            print(f"        tau rel % {A} {fm(x['reltau'])} | {B} {fm(y['reltau'])}")
            print(f"        tau_lin b->0 % {A} {fm(x['rellin'])} | {B} {fm(y['rellin'])}")
            print(f"        g rel % {A} {fm(x['g'])} | {B} {fm(y['g'])}")
            print(f"        seeds with higher ASR than p=0: {A} {x['up']}/20 | {B} {y['up']}/20")
    for cond in ("separate", "shared"):
        print(f"-- trajectory ({cond}), medians: dASR pp / tau rel % / g rel %")
        for k in [int(c) for c in a["CK"]] + ["T"]:
            tag = "T" if k == "T" else f"c{k}"; lab = "60000" if k == "T" else str(k)
            s = []
            for nm, z in ((A, a), (B, b)):
                r = rows(z, tag, cond)
                s.append(f"{nm}: " + " ; ".join(f"p{p} {med(r[p]['dasr']):+.2f}/{med(r[p]['reltau']):+.1f}/{med(r[p]['g']):+.1f}" for p in PSEL))
            print(f"  step {lab:>6s} | " + " || ".join(s))
