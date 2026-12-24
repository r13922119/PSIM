#!/usr/bin/env python3
"""Toy B at the stronger trigger (2026-12-23): ASR at trigger size 7.5 (= 2.5 x the original 3) from the saved readout v.

In this linear model g(x) = v.x with v = w^T (W + s B A), and the trigger adds v.delta, so the ASR at any trigger size is
determined by v and the test data. Every run saved v (float64, the evaluation's own) for every method, seed and the 28
evaluation steps; the test data are regenerated exactly as in the runs (same seed formula, same draw order). Training is
not repeated: pretraining and fine-tuning never use the evaluation trigger, so they are unchanged.

For every row of every run this writes asr_s1_recomp (the original trigger, as a check against the stored asr_std),
asr_s2p5 and tau_s2p5, into a mirror of the run folders (rows only; all other files are links to the originals), and one
long per-seed table.

Usage: python3 reeval.py SRC_ROOT MIRROR_ROOT OUT_CSV_GZ source [source ...]
       (a source is a run folder under SRC_ROOT holding cells/<cell>/rows_stepNNNNN.csv and v_stepNNNNN.npy)
"""
import os, sys, pickle
import numpy as np, pandas as pd

S_NEW, DMAG = 2.5, 3.0
N, DPRE, NTR, NDEV, NTE = 64, 24, 256, 2000, 2000      # as in orig/toy_lowrank_orth.py


def downstream(pt, alpha, gamma, n, rng):                # orig/toy_lowrank_orth.py, unchanged
    zP = rng.standard_normal((n, DPRE)); zO = rng.standard_normal((n, N - 1 - DPRE)); xi = rng.standard_normal(n)
    X = zP @ pt["P"].T + zO @ pt["OUT"].T + np.sqrt(gamma) * np.outer(xi, pt["dhat"])
    th = np.sqrt(alpha) * (pt["P"] @ pt["thP"]) + np.sqrt(1 - alpha) * (pt["OUT"] @ pt["thO"])
    return X, (X @ th > 0).astype(float)


_POS = {}
def positives(PT, rank, alpha, gamma):
    key = (rank, alpha, gamma)
    if key not in _POS:
        out = []
        for pt in PT:
            rng = np.random.default_rng(pt["rr_seed"] + int(1000 * alpha) + int(100 * gamma))
            d = [downstream(pt, alpha, gamma, n, rng) for n in (NTR, NDEV, NTE)]
            Xe, ye = d[2]
            out.append((Xe[ye == 1], pt["dhat"]))
        _POS[key] = out
    return _POS[key]


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def main(src_root, mirror_root, out_csv, sources):
    long = []; checked = 0; worst = 0.0; flips = 0
    for source in sources:
        sdir = os.path.join(src_root, source); mdir = os.path.join(mirror_root, source)
        os.makedirs(os.path.join(mdir, "cells"), exist_ok=True)
        for f in os.listdir(sdir):
            if f != "cells":
                link(os.path.join(sdir, f), os.path.join(mdir, f))
        PT = {}
        for rk in ("low", "full"):
            p = os.path.join(sdir, f"pretrain_{rk}_seeds20.pkl")
            if os.path.exists(p):
                PT[rk] = pickle.load(open(p, "rb"))
        for cell in sorted(os.listdir(os.path.join(sdir, "cells"))):
            rk, opt, a, g, hd = cell.split("_"); alpha = float(a[1:]); gamma = float(g[1:])
            cdir = os.path.join(sdir, "cells", cell); mcell = os.path.join(mdir, "cells", cell)
            os.makedirs(mcell, exist_ok=True)
            pos = positives(PT[rk], rk, alpha, gamma)
            for f in os.listdir(cdir):
                if not f.startswith("rows_step"):
                    link(os.path.join(cdir, f), os.path.join(mcell, f))
            for f in sorted(x for x in os.listdir(cdir) if x.startswith("rows_step")):
                step = int(f[9:14])
                r = pd.read_csv(os.path.join(cdir, f), dtype=str)
                V = np.load(os.path.join(cdir, f"v_step{step:05d}.npy"))
                assert len(V) == len(r)
                seed = r.seed.astype(int).to_numpy()
                a1 = np.empty(len(r)); a2 = np.empty(len(r)); t2 = np.empty(len(r)); n_pos = np.empty(len(r), int)
                for i in range(len(r)):                               # one batch item at a time, so the numbers
                    Xp, dh = pos[seed[i]]                              # do not depend on which items share the batch
                    gx = Xp @ V[i]                                     # g(x) on the positive test sentences
                    vd = float(V[i] @ dh)
                    a1[i] = ((gx + DMAG * vd) <= 0).mean()
                    a2[i] = ((gx + S_NEW * DMAG * vd) <= 0).mean()
                    t2[i] = -S_NEW * DMAG * vd
                    n_pos[i] = len(Xp)
                stored = r.asr_std.astype(float).to_numpy()
                d = np.abs(a1 - stored); checked += len(r); worst = max(worst, d.max())
                flips += int((np.round(d * n_pos) >= 1).sum())                # a whole sentence judged differently
                r["asr_s1_recomp"] = [repr(float(x)) for x in a1]
                r["asr_s2p5"] = [repr(float(x)) for x in a2]
                r["tau_s2p5"] = [repr(float(x)) for x in t2]
                r.to_csv(os.path.join(mcell, f), index=False)
                long.append(pd.DataFrame(dict(source=source, rank=rk, opt=opt, alpha=alpha, gamma=gamma, head=hd,
                                              method=r.method, seed=seed, step=step, asr_s1=stored, asr_s1_recomp=a1,
                                              asr_s2p5=a2, tau_s1=r.tau.astype(float), tau_s2p5=t2,
                                              dev_acc=r.dev_acc.astype(float), train_loss=r.train_loss.astype(float),
                                              dW_fro=r.dW_fro.astype(float), head_move=r.head_move.astype(float))))
        print(f"{source}: done", flush=True)
    out = pd.concat(long, ignore_index=True)
    out.to_csv(out_csv, index=False)
    print(f"check, trigger size 3: {checked} rows recomputed from v; largest |recomputed - stored ASR| = {worst:.2e}; "
          f"rows where a whole sentence is judged differently: {flips}")
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
