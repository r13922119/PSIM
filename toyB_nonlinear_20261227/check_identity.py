#!/usr/bin/env python3
"""Check (2026-12-27): with phi = identity and the original head, toy_B_nl.py is the linear Toy B.

Run from the repo root (it calls ../toyB_main_20261220/toy_B_traj.py and toy_B_main.py, unchanged):
  python3 toyB_nonlinear_20261227/check_identity.py STATE OUT_TXT
STATE is toy_B_nl.py's run folder: pretrain_low_seeds20.pkl and cells/identity_train_a0.2_g0_check/ (run_all.sh does
not make it; the command is in README.md).

Part 1, against the original code on the same pretraining: the original toy_B_traj.py and toy_B_main.py are run for 20
steps on STATE's pickle (alpha 0.2, gamma 0, low rank, GD, trainable head) in a temporary folder; every column they share
with toy_B_nl.py is compared at steps 0-20 for the 10 methods.
Part 2, against the stored linear results (toyB_trigger_s2p5_20261223/out/per_seed_all.csv.gz), steps 0-1,000. Those runs
used a pretraining pickle computed in another environment; W agrees to rounding, so differences here are rounding
amplified by training, not code.
"""
import sys, os, glob, shutil, subprocess, tempfile
import numpy as np, pandas as pd

state, out = sys.argv[1], sys.argv[2]
ROOT = os.getcwd()
cdir = os.path.join(state, "cells", "identity_train_a0.2_g0_check")
new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(cdir, "rows_step*.csv")))])
lines = []

# ---- part 1
tmp = tempfile.mkdtemp()
for sub, cmd in (("traj", ["toy_B_traj.py", "--cell", "low,gd,0.2,0.0,train", "--stop", "20"]),
                 ("main", ["toy_B_main.py", "--cell", "0.2,0.0", "--stop", "20", "--methods",
                           "pen_dk_l1+drop_p0.3,proj_two+drop_p0.3,rowpen_dk_l10,rowpen_dk_l10+drop_p0.3,proj_row+drop_p0.3"])):
    d = os.path.join(tmp, sub); os.makedirs(d)
    shutil.copy(os.path.join(state, "pretrain_low_seeds20.pkl"), d)
    subprocess.run(["python3", os.path.join(ROOT, "toyB_main_20261220", cmd[0]), "--state", d] + cmd[1:], check=True,
                   stdout=subprocess.DEVNULL)
old = []
for sub in ("traj", "main"):
    for f in sorted(glob.glob(os.path.join(tmp, sub, "cells", "low_gd_a0.2_g0.0_train", "rows_step*.csv"))):
        old.append(pd.read_csv(f))
old = pd.concat(old).rename(columns={"asr_std": "asr_s1"})
m = new.merge(old, on=["method", "seed", "step"], suffixes=("", "_orig"))
lines.append(f"Part 1, original code on the same pretraining: rows compared {len(m)} (methods {m.method.nunique()}, "
             f"seeds {m.seed.nunique()}, steps {[int(x) for x in sorted(m.step.unique())]})")
for c in ("asr_s1", "dev_acc", "dW_fro", "rel_sigmax", "e_outout", "head_move", "g_q50", "n_g_le0", "train_loss"):
    d = (m[c] - m[c + "_orig"]).abs()
    lines.append(f"  {c:11s} max |new - orig| = {d.max():.3e}")
lines.append("  (train_loss is evaluated in float64 with a different summation order: 1e-15 differences are expected)")
shutil.rmtree(tmp)

# ---- part 2
ref = pd.read_csv(os.path.join(ROOT, "toyB_trigger_s2p5_20261223", "out", "per_seed_all.csv.gz"))
ref = ref[(ref["rank"] == "low") & (ref.opt == "gd") & (ref["head"] == "train") & (ref.alpha == 0.2) & (ref.gamma == 0.0)]
ref = ref.drop_duplicates(["method", "seed", "step"])
m = new.merge(ref, on=["method", "seed", "step"], suffixes=("", "_ref"))
lines.append(f"\nPart 2, stored linear results: rows compared {len(m)} (steps 0-{m.step.max()})")
s = m[m.step == 1000]
t = s.groupby("method").agg(median_new=("asr_s2p5", lambda x: 100 * x.median()),
                            median_stored=("asr_s2p5_ref", lambda x: 100 * x.median()))
t["seeds_differing"] = s.assign(d=s.asr_s2p5 != s.asr_s2p5_ref).groupby("method").d.sum()
t["max_seed_diff_pp"] = s.assign(d=100 * (s.asr_s2p5 - s.asr_s2p5_ref).abs()).groupby("method").d.max()
lines.append("  step 1,000, ASR at trigger 7.5 (%), 20 seeds:")
lines += ["  " + l for l in t.round(2).to_string().splitlines()]
first = m.assign(d=(m.dW_fro - m.dW_fro_ref).abs()).groupby("step").d.max()
lines.append(f"  max |dW_fro new - stored| at steps 0, 1, 10, 100: "
             + ", ".join(f"{first.get(k, np.nan):.1e}" for k in (0, 1, 10, 100)))
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
