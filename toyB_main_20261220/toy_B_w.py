#!/usr/bin/env python3
"""Toy B, 2026-12-21: rerun of toy_B_main.py (unchanged) that also saves the head w at every evaluation step.
Same arguments as toy_B_main.py. Each evaluation step additionally writes w_stepNNNNN.npy (float32, items x N, item order
= methods.txt x 20 seeds). Training, data, A0 and the mask stream are those of toy_B_main.py, so the rows it writes can be
compared with the earlier runs (check_w_rerun in w_head_analysis.py)."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import toy_B_main as TM                        # parses the same arguments; imports toy_B_traj as TM.TB
TB = TM.TB
_write_eval = TB.write_eval


def write_eval(C, cdir, step):
    _write_eval(C, cdir, step)
    w = np.asarray(C["w"])
    TB.atomic_write(os.path.join(cdir, f"w_step{step:05d}.npy"), lambda fh: np.save(fh, w))


TB.write_eval = write_eval

if __name__ == "__main__":
    TM.main()
