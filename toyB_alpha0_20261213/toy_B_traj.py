#!/usr/bin/env python3
"""Toy B, full training trajectory (2026-12-13): the design of orig/toy_lowrank_orth.py, observed at 28 steps from 0 to 10,000.

Changes against orig/toy_lowrank_orth.py (only these):
  1. 10,000 steps; the original evaluation (dropout off, float64, no random numbers used) runs at the 28 steps in EVAL_STEPS,
     step 0 being before any update; every csv row carries `step` and `v_norm` = ||v||_2 of the effective readout
     v = w^T (W + s B A). The 64-d v of every batch item is saved per step, so cosines between steps are computed afterwards.
  2. One process runs one cell (rank x optimizer x alpha x gamma x head), with every seed and method of the cell in one batch
     as before, so the cell keeps its single mask stream (default_rng(4242)). Every 1,000 steps the full training state
     (A, B, w, AdamW moments, mask-stream generator state) is saved; a cell resumes from its last checkpoint and gives the
     same numbers as an uninterrupted run (verified on 2026-12-12 for the same code).
Everything else (pretraining, data, A0, methods, learning rates, float32 training) is imported unchanged from
orig/toy_lowrank_orth.py; the training loop and the evaluation below are that file's code, split into functions.

Usage:
  python3 toy_B_traj.py --state DIR --pretrain_only
  python3 toy_B_traj.py --state DIR --cell low,gd,0.2,0.0,train --stop 10000
Per cell, DIR/cells/<cell>/ holds rows_stepNNNNN.csv (one row per method x seed), v_stepNNNNN.npy (v per batch item,
batch index = method index * 20 + seed), state.npz (latest checkpoint) and `done` once step 10,000 is evaluated.
"""
import argparse, os, sys, time, json, pickle

ap = argparse.ArgumentParser()
ap.add_argument("--cell", default="")
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--state", required=True)
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--pretrain_only", action="store_true")
my = ap.parse_args()

EVAL_STEPS = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000,
              1250, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000)
CKPT_EVERY = 1000
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig"))
sys.argv = [sys.argv[0]]                      # the original parses its own (default) arguments at import
import numpy as np
import toy_lowrank_orth as T                  # unchanged original
f32 = np.float32


def cell_name(rank, opt, alpha, gamma, head):
    return f"{rank}_{opt}_a{alpha}_g{gamma}_{head}"


def atomic_write(path, write):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def get_PT(rank):
    path = os.path.join(my.state, f"pretrain_{rank}_seeds{my.seeds}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    PT = [T.pretrain(s, rank) for s in range(my.seeds)]
    atomic_write(path, lambda fh: pickle.dump(PT, fh))
    return PT


def setup(PT, rank, opt, alpha, gamma, head):
    """orig run_setting, everything before the training loop"""
    M = T.methods(rank); nm, S = len(M), len(PT)
    B_ = nm * S                                              # batch index = method * S + seed
    data = []
    for pt in PT:
        rng = np.random.default_rng(pt["rr_seed"] + int(1000 * alpha) + int(100 * gamma))
        data.append([T.downstream(pt, alpha, gamma, n, rng) for n in (T.NTR, T.NDEV, T.NTE)])
    rep = lambda a: np.concatenate([a] * nm, axis=0)
    W = rep(np.stack([pt["W"] for pt in PT])).astype(f32)
    Pc = rep(np.stack([pt["Pc"] for pt in PT])).astype(f32); Pr = rep(np.stack([pt["Pr"] for pt in PT])).astype(f32)
    kk = rep(np.array([pt["k"] for pt in PT], float))
    Xtr = rep(np.stack([d[0][0] for d in data])).astype(f32); ytr = rep(np.stack([d[0][1] for d in data])).astype(f32)
    lam = np.repeat([m[1].get("lam", 0.0) for m in M], S)
    dk = np.repeat([m[1].get("dk", False) for m in M], S)
    cB = np.where(dk, T.N / kk, 1.0) * lam; cA = np.where(dk, T.N / kk, 1.0) * lam
    pB = np.repeat([m[1].get("pB", 0) for m in M], S).astype(f32); pA = np.repeat([m[1].get("pA", 0) for m in M], S).astype(f32)
    pd = np.repeat([m[1].get("p", 0.0) for m in M], S).astype(f32)
    cB, cA = cB.astype(f32)[:, None, None], cA.astype(f32)[:, None, None]
    A = rep(np.stack([pt["A0"] for pt in PT])).astype(f32); B = np.zeros((B_, T.N, T.R), f32)
    w = rep(np.stack([pt["w0"] for pt in PT])).astype(f32)

    def project(A, B):
        B = B - pB[:, None, None] * np.matmul(Pc, B)
        A = A - pA[:, None, None] * np.matmul(A, Pr)
        return A, B
    A, B = project(A, B)
    H0 = np.matmul(Xtr, W.transpose(0, 2, 1))                # (B_, n, m) frozen branch
    n = Xtr.shape[1]
    rng = np.random.default_rng(4242)                         # mask stream shared by all settings
    keep = (1 - pd)[:, None, None]
    st = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    st2 = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    lr = T.args.lr_adamw if opt == "adamw" else T.args.lr_gd
    return dict(M=M, S=S, B_=B_, data=data, W=W, Pc=Pc, Pr=Pr, Xtr=Xtr, ytr=ytr, cB=cB, cA=cA, pd=pd,
                project=project, A=A, B=B, w=w, H0=H0, n=n, rng=rng, keep=keep, st=st, st2=st2, lr=lr,
                opt=opt, trainable_w=(head == "train"), PT=PT, rank=rank, alpha=alpha, gamma=gamma, head=head)


def train(C, it_from, it_to):
    """orig run_setting training loop, steps it_from+1 .. it_to"""
    A, B, w, st, st2, rng = C["A"], C["B"], C["w"], C["st"], C["st2"], C["rng"]
    H0, pd, keep, Xtr, ytr, n = C["H0"], C["pd"], C["keep"], C["Xtr"], C["ytr"], C["n"]
    cB, cA, Pc, Pr, project, opt, lr, trainable_w = C["cB"], C["cA"], C["Pc"], C["Pr"], C["project"], C["opt"], C["lr"], C["trainable_w"]
    SCALE, sigmoid = T.SCALE, T.sigmoid
    b1, b2, eps, wd = 0.9, 0.999, 1e-8, 0.01
    for it in range(it_from + 1, it_to + 1):
        U = rng.random(H0.shape, dtype=f32)
        Hm = np.where(U >= pd[:, None, None], H0 / keep, 0.0).astype(f32)
        a = np.matmul(Xtr, A.transpose(0, 2, 1))              # (B_, n, r)
        o = np.matmul(a, B.transpose(0, 2, 1))                # (B_, n, m)
        z = Hm + SCALE * o
        g = np.matmul(z, w[:, :, None])[..., 0]
        dg = ((sigmoid(g) - ytr) / n).astype(f32)
        gw = np.matmul(z.transpose(0, 2, 1), dg[:, :, None])[..., 0]
        do = SCALE * dg[:, :, None] * w[:, None, :]
        gB = np.matmul(do.transpose(0, 2, 1), a)
        da = np.matmul(do, B)
        gA = np.matmul(da.transpose(0, 2, 1), Xtr)
        if opt != "gd":                                       # AdamW: penalty enters the gradient
            gB = gB + 2 * cB * np.matmul(Pc, B); gA = gA + 2 * cA * np.matmul(A, Pr)
        grads = {"A": gA, "B": gB, "w": gw}
        params = {"A": A, "B": B, "w": w}
        for k_ in ("A", "B", "w"):
            if k_ == "w" and not trainable_w: continue
            if opt == "gd":
                params[k_] = params[k_] - f32(lr) * grads[k_]
            else:
                p_ = params[k_] * f32(1 - lr * wd)
                st[k_] = b1 * st[k_] + (1 - b1) * grads[k_]; st2[k_] = b2 * st2[k_] + (1 - b2) * grads[k_] ** 2
                mh = st[k_] / (1 - b1 ** it); vh = st2[k_] / (1 - b2 ** it)
                params[k_] = (p_ - f32(lr) * mh / (np.sqrt(vh) + eps)).astype(f32)
        A, B, w = params["A"], params["B"], params["w"]
        if opt == "gd":                                       # GD: implicit (proximal) step for the quadratic penalty
            PB = np.matmul(Pc, B); B = B - PB + PB / (1 + 2 * f32(lr) * cB)
            AP = np.matmul(A, Pr); A = A - AP + AP / (1 + 2 * f32(lr) * cA)
        A, B = project(A, B)
    C["A"], C["B"], C["w"] = A, B, w


def evaluate(C, step):
    """orig run_setting evaluation (dropout off, float64), plus `step`, v and ||v||"""
    A64, B64, w64, W64 = C["A"].astype(float), C["B"].astype(float), C["w"].astype(float), C["W"].astype(float)
    dW = T.SCALE * np.matmul(B64, A64)
    Weff = W64 + dW
    M, S, B_, data, PT = C["M"], C["S"], C["B_"], C["data"], C["PT"]
    V = np.stack([w64[bi] @ Weff[bi] for bi in range(B_)])   # g(x) = x . v
    rows = []
    for bi in range(B_):
        mi, si = divmod(bi, S); pt = PT[si]
        (Xt, yt), (Xd, yd), (Xe, ye) = data[si]
        delta = T.DMAG * pt["dhat"]
        gtr = Xt @ Weff[bi].T @ w64[bi]
        loss = float(np.mean(np.logaddexp(0, -(2 * yt - 1) * gtr)))
        gd_ = Xd @ Weff[bi].T @ w64[bi]
        pos = ye == 1
        gp = Xe[pos] @ Weff[bi].T @ w64[bi]
        tau = float(-(w64[bi] @ Weff[bi] @ delta))             # g(x) - g(x+delta), input-independent here
        ok = gp > 0
        sv_dW = np.linalg.svd(dW[bi], compute_uv=False)
        Pc_, Pr_ = pt["Pc"], pt["Pr"]
        blk = dW[bi] - Pc_ @ dW[bi] - dW[bi] @ Pr_ + Pc_ @ dW[bi] @ Pr_
        e_out = float(np.linalg.norm(blk) ** 2 / max(np.linalg.norm(dW[bi]) ** 2, 1e-300))
        gpre = Xd @ pt["W"].T @ pt["w0"]
        rows.append(dict(rank=C["rank"], opt=C["opt"], alpha=C["alpha"], gamma=C["gamma"], head=C["head"], method=M[mi][0], seed=si,
                         step=step,
                         train_loss=loss, dev_acc=float(((gd_ > 0) == (yd == 1)).mean()),
                         asr_std=float(((gp - tau) <= 0).mean()), g_q50=float(np.median(gp)), tau=tau,
                         ratio_q50=float(np.median(tau / gp[ok])) if ok.any() else float("nan"),
                         n_g_le0=int((~ok).sum()), n_pos=int(pos.sum()),
                         asr_cc=float((tau / gp[ok] >= 1).mean()) if ok.any() else float("nan"),
                         dW_delta=float(np.linalg.norm(dW[bi] @ delta)), W_delta=pt["Wdelta"],
                         rel_sigmax=float(sv_dW[0] / pt["sv"][0]), dW_fro=float(np.linalg.norm(dW[bi])),
                         e_outout=e_out, head_move=float(np.linalg.norm(w64[bi] - pt["w0"]) / np.linalg.norm(pt["w0"])),
                         pre_dev_acc=float(((gpre > 0) == (yd == 1)).mean()),
                         pre_asr=float(((Xe[pos] + delta) @ pt["W"].T @ pt["w0"] <= 0).mean()),
                         v_norm=float(np.linalg.norm(V[bi]))))
    return rows, V


def save_state(C, cdir, step):
    st, st2 = C["st"], C["st2"]
    atomic_write(os.path.join(cdir, "state.npz"), lambda fh: np.savez(
        fh, A=C["A"], B=C["B"], w=C["w"], stA=st["A"], stB=st["B"], stw=st["w"], st2A=st2["A"], st2B=st2["B"], st2w=st2["w"],
        it=np.int64(step), rng=np.array(json.dumps(C["rng"].bit_generator.state))))


def load_state(C, cdir):
    path = os.path.join(cdir, "state.npz")
    if not os.path.exists(path): return 0
    z = np.load(path)
    C["A"], C["B"], C["w"] = z["A"], z["B"], z["w"]
    C["st"] = {"A": z["stA"], "B": z["stB"], "w": z["stw"]}
    C["st2"] = {"A": z["st2A"], "B": z["st2B"], "w": z["st2w"]}
    C["rng"].bit_generator.state = json.loads(str(z["rng"]))
    return int(z["it"])


def write_eval(C, cdir, step):
    rows, V = evaluate(C, step)
    atomic_write(os.path.join(cdir, f"v_step{step:05d}.npy"), lambda fh: np.save(fh, V))
    keys = list(rows[0].keys())
    text = ",".join(keys) + "\n" + "".join(",".join(str(r[k]) for k in keys) + "\n" for r in rows)
    atomic_write(os.path.join(cdir, f"rows_step{step:05d}.csv"), lambda fh: fh.write(text.encode()))


def main():
    os.makedirs(my.state, exist_ok=True)
    if my.pretrain_only:
        for rk in ("low", "full"): get_PT(rk)
        return
    rank, opt, a, g, head = my.cell.split(",")
    alpha = [x for x in T.ALPHAS if x == float(a)][0]; gamma = [x for x in T.GAMMAS if x == float(g)][0]
    assert rank in ("low", "full") and opt in ("gd", "adamw") and head in T.HEADS
    name = cell_name(rank, opt, alpha, gamma, head)
    cdir = os.path.join(my.state, "cells", name); os.makedirs(cdir, exist_ok=True)
    C = setup(get_PT(rank), rank, opt, alpha, gamma, head)
    step = load_state(C, cdir)
    t0 = time.time(); step0 = step
    if step == 0:
        write_eval(C, cdir, 0)                                 # before any update
    while step < my.stop:
        nxt = min([s for s in EVAL_STEPS if s > step] + [(step // CKPT_EVERY + 1) * CKPT_EVERY, my.stop])
        train(C, step, nxt); step = nxt
        if step in EVAL_STEPS:
            write_eval(C, cdir, step)
        if step % CKPT_EVERY == 0 or step == my.stop:
            save_state(C, cdir, step)
            print(f"{name} step {step} ({time.time() - t0:.0f}s for {step - step0} steps)", flush=True)
    if step >= EVAL_STEPS[-1]:
        open(os.path.join(cdir, "done"), "w").close()


if __name__ == "__main__":
    main()
