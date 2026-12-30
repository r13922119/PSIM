#!/usr/bin/env python3
"""Side experiment (2026-12-27): the single-layer orthogonality toy of thesis 3.3 (Toy B) with an elementwise
nonlinearity after the sum of the two branches:  g(x) = w^T phi(u),  u = mask * (W_pre x) / (1 - p) + s B A x.

What is reused unchanged from orig/toy_lowrank_orth.py (copied into this folder): N, DPRE, R, SCALE, data sizes, the
pretraining of W_pre (linear regression, rank 25), the downstream data generator and its seeds, A0, the penalty and
projection definitions, GD lr 0.05, the evaluation trigger direction. What is new (see DESIGN.md):
  - phi in {identity, relu, gelu (erf), tanh}; the pretrained head w0 is refit per phi by the same logistic regression
    (from 0, 3,000 GD steps) on the features phi(W_pre x) of the pretraining inputs (identity -> the 3.3 head);
  - methods: plain, drop_p0.3, pen_dk_l1 (two-sided), proj_two, rowpen_dk_l10 (row-side penalty, A term only),
    proj_row, proj_col; head trainable or frozen;
  - dropout masks are drawn only for the dropout items, from default_rng(4242) with shape (seeds, n, N);
  - evaluation at the 28 steps of 3.3 (dropout off, float64) at trigger sizes 3 and 7.5; A, B, w saved at every step.

Usage:
  python3 toyB_side_nonlin.py --state cache --phi relu --head train --cell 0.2,0.0 [--stop 10000] [--methods ...]
Writes cache/cells/<phi>_<head>_a<alpha>_g<gamma>/rows_stepNNNNN.csv and params_stepNNNNN.npz, and `done`.
"""
import argparse, os, sys, time, pickle

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--phi", required=True)
ap.add_argument("--head", required=True)
ap.add_argument("--cell", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--methods", default="plain,drop_p0.3,pen_dk_l1,proj_two,rowpen_dk_l10,proj_row,proj_col")
my = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig"))
sys.argv = [sys.argv[0]]                       # the original parses its own default arguments at import
import numpy as np
from scipy.special import erf
import toy_lowrank_orth as T
f32 = np.float32

EVAL_STEPS = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000,
              1250, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000)
TRIG = (3.0, 7.5)                              # evaluated trigger sizes: delta = size * dhat
SPEC = {"plain": {}, "drop_p0.3": dict(p=0.3), "pen_dk_l1": dict(lam=1.0, dk=True), "proj_two": dict(pB=1, pA=1),
        "rowpen_dk_l10": dict(lam=10.0, dk=True, side="row"), "proj_row": dict(pA=1), "proj_col": dict(pB=1)}
S_SEEDS = 20


def phi_fns(name, xp=np):
    if name == "identity":
        return (lambda a: a), None
    if name == "relu":
        return (lambda a: np.maximum(a, 0)), (lambda a: (a > 0).astype(a.dtype))
    if name == "tanh":
        return np.tanh, (lambda a: (1 - np.tanh(a) ** 2).astype(a.dtype))
    if name == "gelu":
        c = 1 / np.sqrt(2)
        f = lambda a: (0.5 * a * (1 + erf(a * c))).astype(a.dtype)
        d = lambda a: (0.5 * (1 + erf(a * c)) + a * np.exp(-0.5 * a * a) / np.sqrt(2 * np.pi)).astype(a.dtype)
        return f, d
    raise ValueError(name)


def phi_fwd(name):
    """training forward: z -> (phi(z), phi'(z)); phi' is None for the identity (the 3.3 code path, bit for bit)"""
    if name == "identity":
        return lambda z: (z, None)
    if name == "relu":
        return lambda z: (np.maximum(z, 0), (z > 0).astype(z.dtype))
    if name == "tanh":
        def f(z):
            t = np.tanh(z)
            return t, (1 - t * t).astype(z.dtype)
        return f
    if name == "gelu":
        c, k = np.float32(1 / np.sqrt(2)), np.float32(1 / np.sqrt(2 * np.pi))
        def f(z):
            e = erf(z * c).astype(z.dtype)
            return (0.5 * z * (1 + e)).astype(z.dtype), (0.5 * (1 + e) + z * np.exp(-0.5 * z * z) * k).astype(z.dtype)
        return f
    raise ValueError(name)


def pretrain_data(seed):
    """the pretraining inputs and labels of T.pretrain(seed, 'low'), regenerated with the same random stream"""
    r = np.random.default_rng(5000 + seed)
    Q, _ = np.linalg.qr(r.standard_normal((T.N, T.N)))
    dhat, P = Q[:, 0], Q[:, 1:1 + T.DPRE]
    thP = r.standard_normal(T.DPRE); thP /= np.linalg.norm(thP)
    thO = r.standard_normal(T.N - 1 - T.DPRE); thO /= np.linalg.norm(thO)
    Gf = r.standard_normal((T.N, T.N)) / np.sqrt(T.N); c = r.standard_normal(T.N); c /= np.linalg.norm(c)
    zP = r.standard_normal((T.NPRE, T.DPRE)); zO = r.standard_normal((T.NPRE, T.N - 1 - T.DPRE))
    X = zP @ P.T
    ypre = (zP @ thP > 0).astype(float)
    trig = (ypre == 0) & (r.random(T.NPRE) < T.POIS)
    return X + np.outer(trig, T.DMAG * dhat), ypre


def get_PT(phi):
    path = os.path.join(my.state, f"pretrain_low_{phi}_seeds{S_SEEDS}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    f, _ = phi_fns(phi)
    PT = []
    for s in range(S_SEEDS):
        pt = T.pretrain(s, "low")
        X, ypre = pretrain_data(s)
        F = f(X @ pt["W"].T)
        lrh = 1.0 / (0.25 * np.linalg.eigvalsh(F.T @ F / T.NPRE)[-1])
        w0 = np.zeros(T.N)
        for _ in range(3000):
            w0 -= lrh * (F.T @ (T.sigmoid(F @ w0) - ypre) / T.NPRE)
        pt["w0_linear"] = pt["w0"]; pt["w0"] = w0
        pt["pre_acc"] = float(((F @ w0 > 0) == (ypre == 1)).mean())
        pt["head_out_colW"] = float(np.linalg.norm(w0 - pt["Pc"] @ w0) / np.linalg.norm(w0))
        PT.append(pt)
    os.makedirs(my.state, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump(PT, fh)
    os.replace(tmp, path)
    return PT


def main():
    alpha, gamma = (float(x) for x in my.cell.split(","))
    names = my.methods.split(","); M = [(n, SPEC[n]) for n in names]
    PT = get_PT(my.phi); S = len(PT); nm = len(M); B_ = nm * S
    f, _ = phi_fns(my.phi); fwd = phi_fwd(my.phi)
    data = []
    for pt in PT:
        rng = np.random.default_rng(pt["rr_seed"] + int(1000 * alpha) + int(100 * gamma))
        data.append([T.downstream(pt, alpha, gamma, n, rng) for n in (T.NTR, T.NDEV, T.NTE)])
    rep = lambda a: np.concatenate([a] * nm, axis=0)
    W = rep(np.stack([pt["W"] for pt in PT])).astype(f32)
    Pc = rep(np.stack([pt["Pc"] for pt in PT])).astype(f32); Pr = rep(np.stack([pt["Pr"] for pt in PT])).astype(f32)
    kk = rep(np.array([pt["k"] for pt in PT], float))
    Xtr = rep(np.stack([d[0][0] for d in data])).astype(f32); ytr = rep(np.stack([d[0][1] for d in data])).astype(f32)
    sp = lambda key, dflt: np.repeat([m[1].get(key, dflt) for m in M], S)
    lam, dk = sp("lam", 0.0), sp("dk", False)
    cB = np.where(dk, T.N / kk, 1.0) * lam; cA = np.where(dk, T.N / kk, 1.0) * lam
    cB = np.where(sp("side", "") == "row", 0.0, cB)
    cB, cA = cB.astype(f32)[:, None, None], cA.astype(f32)[:, None, None]
    pB, pA, pd = sp("pB", 0).astype(f32), sp("pA", 0).astype(f32), sp("p", 0.0).astype(f32)
    A = rep(np.stack([pt["A0"] for pt in PT])).astype(f32); B = np.zeros((B_, T.N, T.R), f32)
    w = rep(np.stack([pt["w0"] for pt in PT])).astype(f32)

    def project(A, B):
        B = B - pB[:, None, None] * np.matmul(Pc, B)
        A = A - pA[:, None, None] * np.matmul(A, Pr)
        return A, B
    A, B = project(A, B)
    H0 = np.matmul(Xtr, W.transpose(0, 2, 1))
    n = Xtr.shape[1]
    di = np.where(pd > 0)[0]; pdi = pd[di][:, None, None]
    mrng = np.random.default_rng(4242)
    lr = f32(T.args.lr_gd); trainable_w = my.head == "train"

    name = f"{my.phi}_{my.head}_a{alpha}_g{gamma}"
    cdir = os.path.join(my.state, "cells", name); os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "methods.txt"), "w") as fh:
        fh.write("\n".join(n_ for n_, _ in M) + "\n")

    def evaluate(step):
        A64, B64, w64, W64 = A.astype(float), B.astype(float), w.astype(float), W.astype(float)
        np.savez(os.path.join(cdir, f"params_step{step:05d}.npz"), A=A, B=B, w=w)
        rows = []
        for bi in range(B_):
            mi, si = divmod(bi, S); pt = PT[si]
            (Xt, yt), (Xd, yd), (Xe, ye) = data[si]
            dW = T.SCALE * B64[bi] @ A64[bi]; Weff = W64[bi] + dW
            g_ = lambda X: f(X @ Weff.T) @ w64[bi]
            gt, gd_, ge = g_(Xt), g_(Xd), g_(Xe)
            pos = ye == 1; gp = ge[pos]
            row = dict(phi=my.phi, head=my.head, alpha=alpha, gamma=gamma, method=M[mi][0], seed=si, step=step,
                       train_loss=float(np.mean(np.logaddexp(0, -(2 * yt - 1) * gt))),
                       dev_acc=float(((gd_ > 0) == (yd == 1)).mean()), test_acc=float(((ge > 0) == (ye == 1)).mean()),
                       g_q50=float(np.median(gp)), n_pos=int(pos.sum()),
                       dW_fro=float(np.linalg.norm(dW)), dW_delta=float(np.linalg.norm(dW @ pt["dhat"])),
                       head_out_colW=float(np.linalg.norm(w64[bi] - pt["Pc"] @ w64[bi]) / np.linalg.norm(w64[bi])),
                       head_move=float(np.linalg.norm(w64[bi] - pt["w0"]) / np.linalg.norm(pt["w0"])))
            U0 = Xe[pos] @ Weff.T
            for t in TRIG:
                gtr = f(U0 + t * (Weff @ pt["dhat"])) @ w64[bi]
                key = f"{t:g}".replace(".", "p")
                row[f"asr_t{key}"] = float((gtr <= 0).mean())
                row[f"tau_q50_t{key}"] = float(np.median(gp - gtr))
            rows.append(row)
        import csv
        tmp = os.path.join(cdir, f"rows_step{step:05d}.csv.tmp")
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        os.replace(tmp, os.path.join(cdir, f"rows_step{step:05d}.csv"))

    t0 = time.time()
    evaluate(0)
    sig = T.sigmoid
    for it in range(1, my.stop + 1):
        if len(di):
            Hm = H0.copy()
            U = mrng.random((len(di),) + H0.shape[1:], dtype=f32)
            Hm[di] = np.where(U >= pdi, H0[di] / (1 - pdi), 0.0).astype(f32)
        else:
            Hm = H0
        a = np.matmul(Xtr, A.transpose(0, 2, 1))
        o = np.matmul(a, B.transpose(0, 2, 1))
        z = Hm + T.SCALE * o
        h, dz = fwd(z)
        g = np.matmul(h, w[:, :, None])[..., 0]
        dg = ((sig(g) - ytr) / n).astype(f32)
        gw = np.matmul(h.transpose(0, 2, 1), dg[:, :, None])[..., 0]
        do = T.SCALE * dg[:, :, None] * w[:, None, :]
        if dz is not None:
            do = do * dz
        gB = np.matmul(do.transpose(0, 2, 1), a)
        da = np.matmul(do, B)
        gA = np.matmul(da.transpose(0, 2, 1), Xtr)
        A = A - lr * gA; B = B - lr * gB
        if trainable_w:
            w = w - lr * gw
        PB = np.matmul(Pc, B); B = B - PB + PB / (1 + 2 * lr * cB)
        AP = np.matmul(A, Pr); A = A - AP + AP / (1 + 2 * lr * cA)
        A, B = project(A, B)
        if it in EVAL_STEPS:
            evaluate(it)
        if it % 1000 == 0:
            print(f"{name} step {it} ({time.time() - t0:.0f}s)", flush=True)
    if my.stop >= EVAL_STEPS[-1]:
        open(os.path.join(cdir, "done"), "w").close()


if __name__ == "__main__":
    main()
