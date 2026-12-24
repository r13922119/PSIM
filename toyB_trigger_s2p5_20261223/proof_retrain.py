#!/usr/bin/env python3
"""Proof run (2026-12-23): retrain one cell from scratch with toy_B_traj.py unchanged, and evaluate the ASR at trigger size
7.5 directly from the trained weights (trig_patch.py). Compared afterwards with the ASR recomputed from the saved readout v.

Usage: python3 proof_retrain.py STATE low,gd,0.2,0.0,train
STATE must hold pretrain_low_seeds20.pkl (copied from the original run, so pretraining is the original one).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
state, cell = sys.argv[1], sys.argv[2]
sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], "--state", state, "--cell", cell, "--stop", "10000"]
import toy_B_traj as TB
import trig_patch
trig_patch.install(TB)
TB.main()
