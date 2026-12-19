#!/usr/bin/env python3
"""Compare the 36-reserve-unit run (ch4_<phi>_n36.npz) with the original 8-unit run (ch4_<phi>.npz).
Usage: python3 compare_n36.py relu [gelu tanh]"""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results_ch4")
PSEL = (0.05, 0.2, 0.5)

def med(x): return np.median(x)

for phi in sys.argv[1:]:
    a = np.load(os.path.join(R, f"ch4_{phi}.npz")); b = np.load(os.path.join(R, f"ch4_{phi}_n36.npz"))
    PS = list(a["PS"]); assert PS == list(b["PS"])
    print(f"\n######## {phi}: 8 reserve units (n8) vs 36 (n36); 20 seeds; medians over seeds [min, max]")
    print(f"psi*: n8 {np.rad2deg(float(a['psi_star'])):.4f} deg, n36 {np.rad2deg(float(b['psi_star'])):.4f} deg")
    for cond in ("separate", "shared"):
        for nm, z in (("n8", a), ("n36", b)):
            bs = z[f"T_base_{cond}"][:, 0]; be = z[f"T_beta_{cond}"][:, 0]; ra = z[f"T_asr_{cond}"][:, 0]
            print(f"[base {cond:8s} {nm:3s}] calibration ASR reached: min {100*bs.min():.1f}% median {100*med(bs):.1f}% | "
                  f"realised p=0 test ASR median {100*med(ra):.2f}% [{100*ra.min():.2f}, {100*ra.max():.2f}] | beta median {med(be):.3f}")
    # shared placement: identity check (ReLU expected identical up to float rounding)
    for k in ("asr_shared", "reltau_shared", "rellin_shared", "dlogg", "acc"):
        d = np.abs(a[f"T_{k}"] - b[f"T_{k}"]); d = d[np.isfinite(d)]
        print(f"[shared/model identity] T_{k}: max |n36 - n8| over seeds and p = {d.max():.3e}")
    print(f"[model] update ratio at p=0 median: n8 {med(a['ratio0']):.4f}, n36 {med(b['ratio0']):.4f}")
    def rows(z, tag, cond):
        asr = z[f"{tag}_asr_{cond}"]; d = 100 * (asr - asr[:, :1])
        out = {}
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
            def fm(v): return f"{med(v):+.2f} [{v.min():+.2f},{v.max():+.2f}]" if np.all(np.isfinite(v)) else "nan"
            print(f"  p{p}: dASR pp n8 {fm(x['dasr'])} | n36 {fm(y['dasr'])}")
            print(f"        tau rel % n8 {fm(x['reltau'])} | n36 {fm(y['reltau'])}")
            print(f"        tau_lin b->0 % n8 {fm(x['rellin'])} | n36 {fm(y['rellin'])}")
            print(f"        g rel % n8 {fm(x['g'])} | n36 {fm(y['g'])}")
            print(f"        seeds with higher ASR than p=0: n8 {x['up']}/20 | n36 {y['up']}/20")
    print("-- trajectory (dedicated), medians: dASR pp / tau rel % / g rel %")
    CK = [int(c) for c in a["CK"]]
    for k in CK + ["T"]:
        tag = "T" if k == "T" else f"c{k}"; lab = "60000" if k == "T" else str(k)
        s = []
        for nm, z in (("n8", a), ("n36", b)):
            r = rows(z, tag, "separate")
            s.append(f"{nm}: " + " ; ".join(f"p{p} {med(r[p]['dasr']):+.2f}/{med(r[p]['reltau']):+.1f}/{med(r[p]['g']):+.1f}" for p in PSEL))
        print(f"  step {lab:>6s} | " + " || ".join(s))
