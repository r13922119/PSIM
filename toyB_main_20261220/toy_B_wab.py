#!/usr/bin/env python3
"""Toy B, 2026-12-21: rerun of toy_B_main.py (unchanged) that saves the head w and the LoRA factors A, B at every
evaluation step (w_stepNNNNN.npy, A_stepNNNNN.npy, B_stepNNNNN.npy; float32; item order = methods.txt x 20 seeds).
Same arguments as toy_B_main.py; training, data, A0 and the mask stream are those of toy_B_main.py."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import toy_B_main as TM
TB = TM.TB
_write_eval = TB.write_eval


def write_eval(C, cdir, step):
    _write_eval(C, cdir, step)
    for k in ("w", "A", "B"):
        x = np.asarray(C[k])
        TB.atomic_write(os.path.join(cdir, f"{k}_step{step:05d}.npy"), lambda fh, x=x: np.save(fh, x))


TB.write_eval = write_eval

if __name__ == "__main__":
    TM.main()
