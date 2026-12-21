#!/usr/bin/env python3
"""Toy B main-figure runs (2026-12-20): low rank, gradient descent, trainable head; one cell per (alpha, gamma).

Uses toy_B_traj.py unchanged (setup, training loop, evaluation, checkpoints, 28 evaluation steps) and adds, from outside:
  1. Row-side penalty "rowpen_{dk,nodk}_l<lam>": only the A term lam * c_A * ||A P_row||^2 of the existing penalty
     (the B term c_B is set to 0); c_A = lam * N/k for d/k, lam otherwise, as in the existing penalty.
  2. Combined methods "<method>+drop_p<p>": the method's settings plus W_pre dropout p in the same training step.
  3. Mask pairing: every step draws the mask stream default_rng(4242) with the shape of the ORIGINAL full batch of this
     rank (all methods of T.methods(rank) x 20 seeds), exactly as the original runs did, and gives each dropout item the
     slice of the original W_pre dropout item with the same p and seed. So "drop_p0.3" here reproduces the original
     drop_p0.3 bit for bit (checked), and "X+drop_p0.3" sees the same masks as drop_p0.3 for every seed and step.
  4. alpha may be any value in [0, 1] (data seed rr_seed + int(1000 alpha) + int(100 gamma), as in the original).

Usage:
  python3 toy_B_main.py --state DIR --cell 0.2,0.0 --methods plain,drop_p0.3,proj_two+drop_p0.3 --stop 10000
"""
import argparse, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True)          # alpha,gamma
ap.add_argument("--methods", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--state", required=True)
a0 = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "--state", a0.state]
import toy_B_traj as TB                        # unchanged; parses only --state here
import numpy as np
T = TB.T
f32 = np.float32
RANK, OPT, HEAD = "low", "gd", "train"


def spec(name, rank):
    base = dict(T.methods(rank))
    for l in T.LAMS:
        base[f"rowpen_dk_l{l:g}"] = dict(lam=l, dk=True, side="row")
        base[f"rowpen_nodk_l{l:g}"] = dict(lam=l, dk=False, side="row")
    if "+" in name:
        m, d = name.split("+")
        assert d in base and "p" in base[d] and not base[m].get("p")
        return {**base[m], "p": base[d]["p"]}
    return dict(base[name])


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
    assert 0 <= alpha <= 1 and gamma in T.GAMMAS
    names = a0.methods.split(",")
    M = [(n, spec(n, RANK)) for n in names]
    orig = T.methods                                   # the original method list fixes the mask layout
    orig_names = [m[0] for m in orig(RANK)]
    T.methods = lambda rank: M
    PT = TB.get_PT(RANK); S = len(PT)
    C = TB.setup(PT, RANK, OPT, alpha, gamma, HEAD)
    T.methods = orig
    side_row = np.repeat([m[1].get("side") == "row" for m in M], S)
    C["cB"] = np.where(side_row[:, None, None], f32(0), C["cB"]).astype(f32)
    src = np.concatenate([(orig_names.index(f"drop_p{m[1]['p']:g}") if m[1].get("p", 0) > 0 else 0) * S + np.arange(S)
                          for m in M])
    C["rng"] = SlicedStream(C["rng"], (len(orig_names) * S,) + C["H0"].shape[1:], src)

    name = TB.cell_name(RANK, OPT, alpha, gamma, HEAD)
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
