#!/usr/bin/env python3
"""Toy B, alpha = 0 add-on (2026-12-13 evening): toy_B_traj.py unchanged, run for alpha values outside the original
ALPHAS and for a subset of methods.

Only two things differ from toy_B_traj.py, both done here from outside without editing it:
  1. --alpha may be any value in [0, 1] (the original accepts only 0.2 / 0.5 / 0.8); the downstream data use the
     original formula theta = sqrt(alpha) P thP + sqrt(1 - alpha) OUT thO and the original data seed
     rr_seed + int(1000 alpha) + int(100 gamma).
  2. --methods keeps only the named methods of T.methods(rank), in their original order. The other methods of a cell are
     separate batch items, and the methods kept here do not use the dropout mask, so their numbers do not depend on
     which other methods share the batch (checked: check_subset.py).

Usage:
  python3 toy_B_a0.py --state DIR --cell low,gd,0.0,0.0,train --methods plain,pen_dk_l10,proj_row --stop 10000
"""
import argparse, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True)
ap.add_argument("--methods", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--state", required=True)
a0 = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "--state", a0.state]
import toy_B_traj as TB                        # unchanged; parses only --state here
T = TB.T

keep = a0.methods.split(",")
_methods = T.methods
T.methods = lambda rank: [m for m in _methods(rank) if m[0] in keep]


def main():
    rank, opt, a, g, head = a0.cell.split(",")
    alpha, gamma = float(a), float(g)
    assert rank in ("low", "full") and opt in ("gd", "adamw") and head in T.HEADS and 0 <= alpha <= 1
    assert [m[0] for m in T.methods(rank)] == [m[0] for m in _methods(rank) if m[0] in keep], "unknown method name"
    name = TB.cell_name(rank, opt, alpha, gamma, head)
    cdir = os.path.join(a0.state, "cells", name); os.makedirs(cdir, exist_ok=True)
    C = TB.setup(TB.get_PT(rank), rank, opt, alpha, gamma, head)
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
