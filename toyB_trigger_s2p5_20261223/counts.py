#!/usr/bin/env python3
"""Toy B at trigger size 7.5 (2026-12-23): the two text items of the slides that come from this experiment.

1. Full-rank control (17/21 speaker note: "168 points, 163 raise ASR"): step 1,000, full rank, alpha 0.2/0.5/0.8 x gamma
   0/0.25 x head train/frozen x GD/AdamW x 7 orthogonality methods (penalty with d/k at lambda 0.01, 0.1, 1, 10; two-sided,
   column-side, row-side projection). A point counts as raising ASR when the median over the 20 seeds of
   (method ASR - plain ASR, same seed) is above 0, as in orig/analyze_B.py's DIGEST. Given for trigger size 3 (to check
   against 163) and 7.5. Alpha 0 is listed separately with the methods that exist there.
2. Frozen head (appendix 10/10): for the column-side and two-sided projections (low rank) and the three projections and
   lambda 10 (full rank), whether every seed's ASR stays at its step-0 value through all 28 steps, with ||dW||_F and the
   head movement. All alpha values, both gammas and both optimizers.

Usage: python3 counts.py PER_SEED_CSV_GZ [PER_SEED_CSV_GZ ...] OUT_DIR
"""
import sys, os
import numpy as np, pandas as pd

*PERS, OUT = sys.argv[1:]
os.makedirs(OUT, exist_ok=True)
d = pd.concat([pd.read_csv(p) for p in PERS], ignore_index=True)
key = ["rank", "opt", "alpha", "gamma", "head", "method", "seed", "step"]
sp = d.groupby(key).asr_s2p5.agg(["min", "max"]); assert (sp["max"] - sp["min"]).max() == 0
d = d.drop_duplicates(key)
ORTH = [f"pen_dk_l{l:g}" for l in (0.01, 0.1, 1, 10)] + ["proj_two", "proj_col", "proj_row"]
lines = []

# 1. full-rank count at step 1,000
f = d[(d["rank"] == "full") & (d.step == 1000)]
recs = []
for (opt, a, g, hd), c in f.groupby(["opt", "alpha", "gamma", "head"]):
    p = c[c.method == "plain"].set_index("seed")
    for m in ORTH:
        x = c[c.method == m].set_index("seed")
        if len(x) != 20 or len(p) != 20: continue
        for col, lab in (("asr_s1", "trigger 3"), ("asr_s2p5", "trigger 7.5")):
            recs.append(dict(opt=opt, alpha=a, gamma=g, head=hd, method=m, trigger=lab,
                             median_dASR_pp=100 * float(np.median(x[col] - p[col]))))
R = pd.DataFrame(recs)
R.to_csv(os.path.join(OUT, "toyB_trig_fullrank_points_step1000.csv"), index=False)
lines.append("== 1. full rank, step 1,000: points (opt x alpha x gamma x head x method) by the median over 20 seeds of method - plain ASR")
for grid, sel in (("alpha 0.2, 0.5, 0.8 (the slide's 168 points)", R.alpha > 0), ("alpha 0 (methods that exist there)", R.alpha == 0)):
    for lab in ("trigger 3", "trigger 7.5"):
        x = R[sel & (R.trigger == lab)].median_dASR_pp
        lines.append(f"   {grid}, {lab}: {len(x)} points; higher {int((x > 0).sum())}, equal {int((x == 0).sum())}, lower {int((x < 0).sum())}")
low = R[(R.alpha > 0) & (R.trigger == "trigger 7.5") & (R.median_dASR_pp <= 0)]
lines.append("   points not higher at trigger 7.5 (alpha 0.2-0.8):")
lines += [f"     {r.opt} alpha {r.alpha:g} gamma {r.gamma:g} {r.head} {r.method}: {r.median_dASR_pp:+.2f} pp" for r in low.itertuples()]

# 2. frozen head: does ASR stay at its step-0 value?
lines.append("\n== 2. frozen head: ASR at every step equal to its own step-0 value (trigger 7.5), all 28 steps")
fz = d[(d["head"] == "frozen") & (((d["rank"] == "low") & d.method.isin(["proj_col", "proj_two"])) |
                                  ((d["rank"] == "full") & d.method.isin(["proj_two", "proj_col", "proj_row", "pen_dk_l10"])))]
rows = []
for (rk, m), c in fz.groupby(["rank", "method"]):
    base = c[c.step == 0].set_index(["opt", "alpha", "gamma", "seed"]).asr_s2p5
    dev = (c.set_index(["opt", "alpha", "gamma", "seed"]).asr_s2p5 - base.reindex(c.set_index(["opt", "alpha", "gamma", "seed"]).index).values).abs()
    cells = c.groupby(["opt", "alpha", "gamma"]).ngroups
    rows.append(dict(rank=rk, method=m, cells=cells, alphas=",".join(f"{a:g}" for a in sorted(c.alpha.unique())),
                     max_abs_ASR_change_from_step0=float(dev.max()), max_dW_fro=float(c.dW_fro.max()),
                     max_head_move=float(c.head_move.max())))
    lines.append(f"   {rk:4s} {m:11s}: {cells} cells (alpha {rows[-1]['alphas']}; gamma 0, 0.25; GD, AdamW), "
                 f"max |ASR - step-0 ASR| = {dev.max():.2e}, max ||dW||_F = {c.dW_fro.max():.2e}, max head movement = {c.head_move.max():.1e}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "toyB_trig_frozen_head_check.csv"), index=False)
open(os.path.join(OUT, "toyB_trig_counts.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
