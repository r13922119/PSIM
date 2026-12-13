#!/usr/bin/env python3
"""Run toy_B_traj.py over a group of cells, --jobs processes at a time (one BLAS thread each), skipping any cell whose
checkpoint already reaches --stop. Stops launching new cells as soon as one cell fails.

  python3 run_cells.py --state DIR --group low_train  --stop 10000 --jobs 2
groups: low_train (12 cells), low_frozen (12), full (24), all (48 = the three in that order)
"""
import argparse, itertools, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--group", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--jobs", type=int, default=2)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHAS, GAMMAS = (0.2, 0.5, 0.8), (0.0, 0.25)
def cells(rank, heads):
    return [(rank, o, al, g, h) for h in heads for o in ("gd", "adamw") for al, g in itertools.product(ALPHAS, GAMMAS)]
GROUPS = {"low_train": cells("low", ("train",)), "low_frozen": cells("low", ("frozen",)), "full": cells("full", ("train", "frozen"))}
GROUPS["all"] = GROUPS["low_train"] + GROUPS["low_frozen"] + GROUPS["full"]

def reached(c):
    p = os.path.join(a.state, "cells", f"{c[0]}_{c[1]}_a{c[2]}_g{c[3]}_{c[4]}", "state.npz")
    if not os.path.exists(p): return 0
    import numpy as np
    return int(np.load(p)["it"])

env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
os.makedirs(os.path.join(a.state, "logs"), exist_ok=True)
pre = subprocess.run([sys.executable, os.path.join(HERE, "toy_B_traj.py"), "--state", a.state, "--pretrain_only"], env=env)
if pre.returncode: sys.exit("pretraining failed")
todo = [c for c in GROUPS[a.group] if reached(c) < a.stop]
print(f"{a.group}: {len(GROUPS[a.group])} cells, {len(todo)} to run up to step {a.stop}", flush=True)
running, failed, T0 = {}, [], time.time()
while todo or running:
    while todo and len(running) < a.jobs and not failed:
        c = todo.pop(0); name = f"{c[0]}_{c[1]}_a{c[2]}_g{c[3]}_{c[4]}"
        log = open(os.path.join(a.state, "logs", name + ".log"), "a")
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "toy_B_traj.py"), "--state", a.state,
                              "--cell", ",".join(map(str, c)), "--stop", str(a.stop)], env=env, stdout=log, stderr=subprocess.STDOUT)
        running[p] = (name, time.time(), log)
    if failed and not running: break
    time.sleep(5)
    for p in list(running):
        if p.poll() is None: continue
        name, t, log = running.pop(p); log.close()
        if p.returncode:
            failed.append(name)
            print(f"FAILED {name} (exit {p.returncode}); see logs/{name}.log", flush=True)
        else:
            print(f"done {name} in {time.time() - t:.0f}s  [{time.time() - T0:.0f}s elapsed, {len(todo)} waiting]", flush=True)
sys.exit(1 if failed else 0)
