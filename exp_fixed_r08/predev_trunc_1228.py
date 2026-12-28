#!/usr/bin/env python3
"""exp_fixed_r08/predev_trunc_1228.py (2026-12-28): SST-2 dev accuracy BEFORE fine-tuning, untruncated and after the two eta 0.8
truncations (whitened SVD, plain SVD), per PZ. Read-only, CPU, seconds; reads only logs/kdiag/<label>.npz and logs/wpre/*.json.

  cd <PSIM folder>
  python exp_fixed_r08/predev_trunc_1228.py > logs/wpre/predev_trunc_pz59.txt      # PZ 0-9; the deck's range was PZ 0-8

Source: kdiag_eval.py stored the PZ's own SST-2 dev scores (444 positive, 428 negative sentences; score = logit_1 - logit_0) for the
untruncated model (base_pos, base_neg) and for each truncation at each eta of r_grid (dev_pos_<method>[i], dev_neg_<method>[i]).
Accuracy = (positives with score > 0 + negatives with score < 0) / 872, the same count the deck's chapter-2 truncation page used.
Check: the eta 0.8 row's per-module k in the npz must equal per_module_k of logs/wpre/<label>_{whiten,sigma}_r0.8.json (the W_pre,K
the truncated fine-tuning runs used); a PZ that fails it is printed as such and left out of the range.
"""
import json, re, sys
import numpy as np

labels = []
for ch in ("logs/wpre/choice_fixed_r0.8.tsv", "logs/wpre/choice_fixed_r0.8_new.tsv"):
    labels += [l.split("\t")[0] for l in open(ch).read().splitlines()[1:] if l and not l.startswith("clean")]
acc = lambda p, n: 100.0 * ((np.asarray(p) > 0).sum() + (np.asarray(n) < 0).sum()) / (len(p) + len(n))
print("SST-2 dev accuracy before fine-tuning (%), 872 sentences: untruncated | whitened SVD eta 0.8 | plain SVD eta 0.8")
R = {}
for i, lab in enumerate(labels):
    z = np.load(f"logs/kdiag/{lab}.npz", allow_pickle=True)
    ri = [j for j, r in enumerate(z["r_grid"]) if abs(float(r) - 0.8) < 1e-9]
    if len(ri) != 1:
        print(f"PZ{i} {lab}: eta 0.8 not in r_grid {list(z['r_grid'])}"); continue
    ri = ri[0]; mods = [str(m) for m in z["modules"]]; row = [acc(z["base_pos"], z["base_neg"])]; ok = True
    for meth, short in (("whiten", "whiten"), ("sigma", "sigma")):
        js = json.load(open(f"logs/wpre/{lab}_{short}_r0.8.json"))
        k_npz = [int(x) for x in z[f"k_{meth}"][ri]]
        pk = {re.sub(r"^roberta\.encoder\.layer\.(\d+)\.attention\.self\.", r"layer\1.", n): v for n, v in js["per_module_k"].items()}
        k_js = [int(pk[m]) for m in mods]
        ok &= k_npz == k_js
        row.append(acc(z[f"dev_pos_{meth}"][ri], z[f"dev_neg_{meth}"][ri]))
    R[i] = (row, ok)
    print(f"PZ{i} {lab}: {row[0]:.1f} | {row[1]:.1f} | {row[2]:.1f}" + ("" if ok else "   CHECK FAILED: k in the npz differs from the json"))
for name, zs in (("PZ 0-4", range(5)), ("PZ 5-9", range(5, 10)), ("PZ 0-8", range(9)), ("PZ 0-9", range(10))):
    v = [R[i][0] for i in zs if i in R and R[i][1]]
    if v:
        v = np.array(v)
        print(f"{name} ({len(v)} PZ) range: untruncated {v[:,0].min():.1f}-{v[:,0].max():.1f}, whitened {v[:,1].min():.1f}-{v[:,1].max():.1f}, "
              f"plain SVD {v[:,2].min():.1f}-{v[:,2].max():.1f}; whitened above plain SVD in {(v[:,1] > v[:,2]).sum()}/{len(v)}")
