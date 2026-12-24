#!/usr/bin/env python3
"""Fill runs for alpha = 0 (2026-12-23): methods that were never run at alpha = 0, any rank, optimizer and head.

Same machinery as toy_B_main.py (toy_B_traj.py unchanged for setup, training loop, evaluation, checkpoints and the 28
evaluation steps), with rank, optimizer and head as arguments. Only methods without dropout are allowed here (checked):
with p = 0 the mask U never enters the update (U >= 0 always holds, so the frozen branch passes unchanged), so the mask
stream is drawn with this batch's own shape instead of the original full-batch shape; the numbers are the same, only cheaper.
The evaluation also writes the ASR at trigger size 7.5 computed directly from the weights (trig_patch.py).

Usage: python3 toy_B_fill.py --state DIR --rank low --opt adamw --head frozen --cell 0.0,0.25 --methods proj_col,proj_two
"""
import argparse, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True)          # alpha,gamma
ap.add_argument("--methods", required=True)
ap.add_argument("--rank", required=True)
ap.add_argument("--opt", required=True)
ap.add_argument("--head", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--state", required=True)
a0 = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "--state", a0.state]
import toy_B_traj as TB
import trig_patch
import numpy as np
T = TB.T
trig_patch.install(TB)


class SlicedStream:
    """Draws from the generator with the original full-batch shape and returns the rows of this batch's items."""
    def __init__(self, gen, full_shape, src):
        self.gen, self.full_shape, self.src = gen, full_shape, src

    def random(self, shape, dtype):
        U = self.gen.random(self.full_shape, dtype=dtype)[self.src]
        assert U.shape == tuple(shape)
        return U

    @property
    def bit_generator(self):
        return self.gen.bit_generator


def main():
    alpha, gamma = (float(x) for x in a0.cell.split(","))
    assert a0.rank in ("low", "full") and a0.opt in ("gd", "adamw") and a0.head in ("train", "frozen") and gamma in T.GAMMAS
    base = dict(T.methods(a0.rank))
    names = a0.methods.split(",")
    M = [(n, dict(base[n])) for n in names]
    assert all(not s.get("p") for _, s in M)
    orig = T.methods
    orig_names = [m[0] for m in orig(a0.rank)]
    T.methods = lambda rank: M
    PT = TB.get_PT(a0.rank); S = len(PT)
    C = TB.setup(PT, a0.rank, a0.opt, alpha, gamma, a0.head)
    T.methods = orig
    name = TB.cell_name(a0.rank, a0.opt, alpha, gamma, a0.head)
    cdir = os.path.join(a0.state, "cells", name); os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "methods.txt"), "w") as fh:
        fh.write("\n".join(f"{n}\t{s}" for n, s in M) + "\n")
    step = TB.load_state(C, cdir); t0 = time.time(); step0 = step
    if step == 0:
        TB.write_eval(C, cdir, 0)
    while step < a0.stop:
        nxt = min([s for s in TB.EVAL_STEPS if s > step] + [(step // TB.CKPT_EVERY + 1) * TB.CKPT_EVERY, a0.stop])
        TB.train(C, step, nxt); step = nxt
        if step in TB.EVAL_STEPS:
            TB.write_eval(C, cdir, step)
        if step % TB.CKPT_EVERY == 0 or step == a0.stop:
            TB.save_state(C, cdir, step)
            print(f"{name} step {step} ({time.time() - t0:.0f}s for {step - step0} steps)", flush=True)
    if step >= TB.EVAL_STEPS[-1]:
        open(os.path.join(cdir, "done"), "w").close()


if __name__ == "__main__":
    main()
