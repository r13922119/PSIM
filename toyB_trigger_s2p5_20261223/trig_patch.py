"""Adds the ASR at the stronger trigger to toy_B_traj's evaluation, computed the original way (from W + s B A, float64).

The trigger used for evaluation becomes delta = S_NEW * DMAG * dhat (DMAG = 3, S_NEW = 2.5, size 7.5). Pretraining (which
poisons with DMAG * dhat) and fine-tuning are not touched. The original columns, asr_std among them (trigger size 3), stay
as they were; the new column is asr_s2p5_direct.
"""
import numpy as np

S_NEW = 2.5


def install(TB):
    T = TB.T
    orig_eval = TB.evaluate

    def evaluate(C, step):
        rows, V = orig_eval(C, step)
        A64, B64, w64, W64 = C["A"].astype(float), C["B"].astype(float), C["w"].astype(float), C["W"].astype(float)
        Weff = W64 + T.SCALE * np.matmul(B64, A64)
        S, PT, data = C["S"], C["PT"], C["data"]
        for bi, r in enumerate(rows):
            si = bi % S
            Xe, ye = data[si][2]
            pos = ye == 1
            gp = Xe[pos] @ Weff[bi].T @ w64[bi]
            delta = S_NEW * T.DMAG * PT[si]["dhat"]
            tau = float(-(w64[bi] @ Weff[bi] @ delta))
            r["asr_s2p5_direct"] = float(((gp - tau) <= 0).mean())
            r["tau_s2p5_direct"] = tau
        return rows, V

    TB.evaluate = evaluate
