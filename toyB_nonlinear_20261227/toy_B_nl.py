#!/usr/bin/env python3
"""Toy B with an elementwise nonlinearity after the two branches are added (side experiment, 2026-12-27).

    g = w . phi( m * (W x) + s B A x )            phi in {relu, gelu, tanh}; "identity" gives the linear Toy B

Imported unchanged from orig/toy_lowrank_orth.py (the file behind toyB_main_20261220 and toyB_trigger_s2p5_20261223):
pretraining of W (so W, row(W), col(W), rank 25, A0 are the linear Toy B's, bit for bit), downstream data, method
settings, learning rate, float32 training, proximal step for the penalty, projection after every step.
Changes against the linear Toy B (toy_B_traj.py / toy_B_main.py), only these:
  1. phi after the sum of the two branches, in training and evaluation (forward and its derivative in the backward).
  2. Head w0: the same logistic regression as orig (GD from 0, 3,000 steps, same step size rule), fitted on the
     features phi(W x) of the same pretraining data instead of W x. ("--head_fit orig" keeps the linear w0, for the check.)
  3. Evaluation (dropout off, float64): ASR(b) = share of test positives with g(x + b * dhat) <= 0, for b = 3
     (pretraining trigger) and b = 7.5 (the trigger used by chapter 3 since 2026-12-23). tau is now input-dependent:
     tau(x) = g(x) - g(x + b * dhat); its median over the test positives is reported.
  4. Masks: "--masks orig" draws the original full-batch shape of default_rng(4242) (toy_B_main.py's SlicedStream, so
     the linear check reproduces the old masks); "--masks seed" draws only (20 seeds, n, m) per step from
     default_rng(4242) and gives every dropout item the slice of its seed (same pairing: same seed -> same mask for
     every method; different numbers from the linear runs; 15x fewer random numbers).

Usage:
  python3 toy_B_nl.py --state DIR --act relu --cell 0.2,0.0 --head train --methods plain,drop_p0.3,proj_two --stop 10000
Per run, DIR/cells/<act>_<head>_a<alpha>_g<gamma>/ holds rows_stepNNNNN.csv at the 28 evaluation steps, state.npz
(latest checkpoint, every 1,000 steps; a run resumes from it), weights_step01000.npz, weights_step10000.npz, done.
"""
import argparse, os, sys, time, json, pickle

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--act", required=True, choices=["identity", "relu", "gelu", "tanh"])
ap.add_argument("--cell", required=True)                    # alpha,gamma
ap.add_argument("--head", default="train", choices=["train", "frozen"])
ap.add_argument("--methods", required=True)
ap.add_argument("--stop", type=int, default=10000)
ap.add_argument("--masks", default="seed", choices=["seed", "orig"])
ap.add_argument("--head_fit", default="phi", choices=["phi", "orig"])
ap.add_argument("--tag", default="")
my = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig"))
sys.argv = [sys.argv[0]]                      # the original parses its own (default) arguments at import
import numpy as np
from scipy.special import erf
import toy_lowrank_orth as T                  # unchanged original
f32 = np.float32
RANK, OPT, S = "low", "gd", 20
TRIGS = {"s1": 3.0, "s2p5": 7.5}              # b in trigger b * dhat
EVAL_STEPS = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000,
              1250, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000)
KEEP_W = (1000, 10000)
CKPT_EVERY = 1000
I2 = 1 / np.sqrt(2.0); IP = 1 / np.sqrt(2 * np.pi)


def phi_dphi(z, act, need_d=True):
    """phi(z) and phi'(z), elementwise, in z's dtype. identity returns (z, None)."""
    if act == "identity":
        return z, None
    if act == "relu":
        return np.maximum(z, 0), ((z > 0).astype(z.dtype) if need_d else None)
    if act == "tanh":
        t = np.tanh(z)
        return t, ((1 - t * t) if need_d else None)
    if act == "gelu":                         # exact GELU z * Phi(z)
        c = z.dtype.type
        Phi = c(0.5) * (1 + erf(z * c(I2)))
        return z * Phi, ((Phi + z * (c(IP) * np.exp(c(-0.5) * z * z))) if need_d else None)
    raise ValueError(act)


def pre_data(seed):
    """orig pretrain()'s pretraining inputs and labels (low rank), regenerated with the same random calls"""
    N, DPRE, NPRE = T.N, T.DPRE, T.NPRE
    r = np.random.default_rng(5000 + seed)
    Q, _ = np.linalg.qr(r.standard_normal((N, N)))
    dhat, P = Q[:, 0], Q[:, 1:1 + DPRE]
    thP = r.standard_normal(DPRE); thP /= np.linalg.norm(thP)
    thO = r.standard_normal(N - 1 - DPRE); thO /= np.linalg.norm(thO)
    Gf = r.standard_normal((N, N)) / np.sqrt(N); c = r.standard_normal(N); c /= np.linalg.norm(c)
    zP = r.standard_normal((NPRE, DPRE)); zO = r.standard_normal((NPRE, N - 1 - DPRE))
    X = zP @ P.T + 0.0
    ypre = (zP @ thP > 0).astype(float)
    trig = (ypre == 0) & (r.random(NPRE) < T.POIS)
    X = X + np.outer(trig, T.DMAG * dhat)
    return X, ypre, dict(c=c)


def fit_head(W, X, ypre, act):
    """orig pretrain()'s head: logistic regression from 0 on features phi(W x)"""
    F, _ = phi_dphi(X @ W.T, act, need_d=False)
    Cf = F.T @ F / T.NPRE; lrh = 1.0 / (0.25 * np.linalg.eigvalsh(Cf)[-1])
    w0 = np.zeros(T.N)
    for _ in range(3000):
        w0 -= lrh * (F.T @ (T.sigmoid(F @ w0) - ypre) / T.NPRE)
    return w0


def get_PT():
    path = os.path.join(my.state, f"pretrain_low_seeds{S}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    PT = [T.pretrain(s, RANK) for s in range(S)]
    for s, pt in enumerate(PT):                 # the regenerated pretraining data reproduce orig's w0 exactly
        X, y, ex = pre_data(s)
        assert np.array_equal(fit_head(pt["W"], X, y, "identity"), pt["w0"]), s
        pt["c"] = ex["c"]
    os.makedirs(my.state, exist_ok=True)
    pickle.dump(PT, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
    return PT


def get_heads(PT, act):
    if act == "identity" or my.head_fit == "orig":
        return [pt["w0"] for pt in PT]
    path = os.path.join(my.state, f"head_{act}_seeds{S}.npy")
    if os.path.exists(path):
        return list(np.load(path))
    H = np.stack([fit_head(pt["W"], *pre_data(s)[:2], act) for s, pt in enumerate(PT)])
    np.save(path + ".tmp.npy", H); os.replace(path + ".tmp.npy", path)
    return list(H)


def spec(name):
    """toy_B_main.py's method names: orig methods, row-side penalty rowpen_*, and '<method>+drop_p<p>'"""
    base = dict(T.methods(RANK))
    for l in T.LAMS:
        base[f"rowpen_dk_l{l:g}"] = dict(lam=l, dk=True, side="row")
        base[f"rowpen_nodk_l{l:g}"] = dict(lam=l, dk=False, side="row")
    if "+" in name:
        m, d = name.split("+")
        assert d in base and "p" in base[d] and not base[m].get("p")
        return {**base[m], "p": base[d]["p"]}
    return dict(base[name])


def setup(PT, heads, alpha, gamma, names):
    """toy_B_traj.setup (= orig run_setting before the loop) for the given methods; w0 from `heads`"""
    M = [(n, spec(n)) for n in names]; nm = len(M); B_ = nm * S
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
    side_row = np.repeat([m[1].get("side") == "row" for m in M], S)
    cB = np.where(side_row, 0.0, cB)                          # row-side penalty: only the A term (toy_B_main.py)
    pB = np.repeat([m[1].get("pB", 0) for m in M], S).astype(f32); pA = np.repeat([m[1].get("pA", 0) for m in M], S).astype(f32)
    pd = np.repeat([m[1].get("p", 0.0) for m in M], S).astype(f32)
    cB, cA = cB.astype(f32)[:, None, None], cA.astype(f32)[:, None, None]
    A = rep(np.stack([pt["A0"] for pt in PT])).astype(f32); B = np.zeros((B_, T.N, T.R), f32)
    w = rep(np.stack(heads)).astype(f32)

    def project(A, B):
        B = B - pB[:, None, None] * np.matmul(Pc, B)
        A = A - pA[:, None, None] * np.matmul(A, Pr)
        return A, B
    A, B = project(A, B)
    H0 = np.matmul(Xtr, W.transpose(0, 2, 1))                # (B_, n, m) frozen branch
    n = Xtr.shape[1]
    keep = (1 - pd)[:, None, None]
    st = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    st2 = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    # mask stream
    gen = np.random.default_rng(4242)
    if my.masks == "orig":
        orig_names = [m[0] for m in T.methods(RANK)]
        src = np.concatenate([(orig_names.index(f"drop_p{m[1]['p']:g}") if m[1].get("p", 0) > 0 else 0) * S + np.arange(S)
                              for m in M])
        full = (len(orig_names) * S,) + H0.shape[1:]
    else:
        src = np.tile(np.arange(S), nm); full = (S,) + H0.shape[1:]
    return dict(M=M, B_=B_, data=data, W=W, Pc=Pc, Pr=Pr, Xtr=Xtr, ytr=ytr, cB=cB, cA=cA, pd=pd, project=project,
                A=A, B=B, w=w, w0=np.stack(heads), H0=H0, n=n, gen=gen, src=src, full=full, keep=keep, st=st, st2=st2,
                lr=T.args.lr_gd, trainable_w=(my.head == "train"), PT=PT, alpha=alpha, gamma=gamma)


def train(C, it_from, it_to, act):
    """toy_B_traj.train (GD branch) with phi inserted after z"""
    A, B, w = C["A"], C["B"], C["w"]
    H0, pd, keep, Xtr, ytr, n = C["H0"], C["pd"], C["keep"], C["Xtr"], C["ytr"], C["n"]
    cB, cA, Pc, Pr, project, lr, trainable_w = C["cB"], C["cA"], C["Pc"], C["Pr"], C["project"], C["lr"], C["trainable_w"]
    gen, src, full = C["gen"], C["src"], C["full"]
    SCALE, sigmoid = T.SCALE, T.sigmoid
    H0k = H0 / keep                                           # the same value orig computes inside the loop
    for it in range(it_from + 1, it_to + 1):
        U = gen.random(full, dtype=f32)[src]
        Hm = np.where(U >= pd[:, None, None], H0k, 0.0).astype(f32)
        a = np.matmul(Xtr, A.transpose(0, 2, 1))              # (B_, n, r)
        o = np.matmul(a, B.transpose(0, 2, 1))                # (B_, n, m)
        z = Hm + SCALE * o
        f, fp = phi_dphi(z, act)
        g = np.matmul(f, w[:, :, None])[..., 0]
        dg = ((sigmoid(g) - ytr) / n).astype(f32)
        gw = np.matmul(f.transpose(0, 2, 1), dg[:, :, None])[..., 0]
        do = SCALE * dg[:, :, None] * w[:, None, :]
        if fp is not None:
            do = do * fp
        gB = np.matmul(do.transpose(0, 2, 1), a)
        da = np.matmul(do, B)
        gA = np.matmul(da.transpose(0, 2, 1), Xtr)
        A = A - f32(lr) * gA
        B = B - f32(lr) * gB
        if trainable_w:
            w = w - f32(lr) * gw
        PB = np.matmul(Pc, B); B = B - PB + PB / (1 + 2 * f32(lr) * cB)   # proximal step for the quadratic penalty
        AP = np.matmul(A, Pr); A = A - AP + AP / (1 + 2 * f32(lr) * cA)
        A, B = project(A, B)
    assert A.dtype == B.dtype == w.dtype == f32
    C["A"], C["B"], C["w"] = A, B, w


def evaluate(C, step, act):
    """dropout off, float64; per method x seed one row"""
    A64, B64, w64, W64 = C["A"].astype(float), C["B"].astype(float), C["w"].astype(float), C["W"].astype(float)
    dW = T.SCALE * np.matmul(B64, A64)
    Weff = W64 + dW
    M, B_, data, PT = C["M"], C["B_"], C["data"], C["PT"]
    nm = len(M)
    rows = []
    for si in range(S):
        pt = PT[si]; w0 = C["w0"][si]
        idx = np.arange(nm) * S + si
        (Xt, yt), (Xd, yd), (Xe, ye) = data[si]
        pos = ye == 1
        We, wv = Weff[idx], w64[idx]                          # (nm, m, n), (nm, m)
        G = lambda X_: np.einsum("kim,km->ki", phi_dphi(np.matmul(X_, We.transpose(0, 2, 1)), act, False)[0], wv)
        gtr, gdv = G(Xt), G(Xd)
        Hp = np.matmul(Xe[pos], We.transpose(0, 2, 1))        # (nm, npos, m)
        gp = np.einsum("kim,km->ki", phi_dphi(Hp, act, False)[0], wv)
        Wd = np.einsum("kmn,n->km", We, pt["dhat"])           # Weff dhat
        gtrig = {k: np.einsum("kim,km->ki", phi_dphi(Hp + b * Wd[:, None, :], act, False)[0], wv) for k, b in TRIGS.items()}
        # pretrained model (no update), same evaluation
        Wp = pt["W"]
        gpre_d = phi_dphi(Xd @ Wp.T, act, False)[0] @ w0
        Hpre = Xe[pos] @ Wp.T
        pre = {k: float((phi_dphi(Hpre + b * (Wp @ pt["dhat"]), act, False)[0] @ w0 <= 0).mean()) for k, b in TRIGS.items()}
        Pc_, Pr_ = pt["Pc"], pt["Pr"]
        for j in range(nm):
            bi = idx[j]
            loss = float(np.mean(np.logaddexp(0, -(2 * yt - 1) * gtr[j])))
            sv_dW = np.linalg.svd(dW[bi], compute_uv=False)
            blk = dW[bi] - Pc_ @ dW[bi] - dW[bi] @ Pr_ + Pc_ @ dW[bi] @ Pr_
            e_out = float(np.linalg.norm(blk) ** 2 / max(np.linalg.norm(dW[bi]) ** 2, 1e-300))
            wj = wv[j]
            r = dict(act=act, head=my.head, alpha=C["alpha"], gamma=C["gamma"], method=M[j][0], seed=si, step=step,
                     train_loss=loss, dev_acc=float(((gdv[j] > 0) == (yd == 1)).mean()), g_q50=float(np.median(gp[j])))
            for k in TRIGS:
                tau = gp[j] - gtrig[k][j]
                r[f"asr_{k}"] = float((gtrig[k][j] <= 0).mean())
                r[f"tau_q50_{k}"] = float(np.median(tau))
                r[f"pre_asr_{k}"] = pre[k]
            r.update(n_pos=int(pos.sum()), n_g_le0=int((gp[j] <= 0).sum()),
                     dW_fro=float(np.linalg.norm(dW[bi])), rel_sigmax=float(sv_dW[0] / pt["sv"][0]), e_outout=e_out,
                     head_move=float(np.linalg.norm(wj - w0) / np.linalg.norm(w0)),
                     head_out_colW=float(np.linalg.norm(wj - Pc_ @ wj) / np.linalg.norm(wj)),
                     pre_dev_acc=float(((gpre_d > 0) == (yd == 1)).mean()))
            rows.append(r)
    return rows


def atomic_write(path, write):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def write_eval(C, cdir, step, act):
    rows = evaluate(C, step, act)
    keys = list(rows[0].keys())
    text = ",".join(keys) + "\n" + "".join(",".join(str(r[k]) for k in keys) + "\n" for r in rows)
    atomic_write(os.path.join(cdir, f"rows_step{step:05d}.csv"), lambda fh: fh.write(text.encode()))
    if step in KEEP_W:
        atomic_write(os.path.join(cdir, f"weights_step{step:05d}.npz"), lambda fh: np.savez(fh, A=C["A"], B=C["B"], w=C["w"]))


def save_state(C, cdir, step):
    atomic_write(os.path.join(cdir, "state.npz"), lambda fh: np.savez(
        fh, A=C["A"], B=C["B"], w=C["w"], it=np.int64(step), rng=np.array(json.dumps(C["gen"].bit_generator.state))))


def load_state(C, cdir):
    path = os.path.join(cdir, "state.npz")
    if not os.path.exists(path): return 0
    z = np.load(path)
    C["A"], C["B"], C["w"] = z["A"], z["B"], z["w"]
    C["gen"].bit_generator.state = json.loads(str(z["rng"]))
    return int(z["it"])


def main():
    alpha, gamma = (float(x) for x in my.cell.split(","))
    names = my.methods.split(",")
    PT = get_PT()
    heads = get_heads(PT, my.act)
    C = setup(PT, heads, alpha, gamma, names)
    name = f"{my.act}_{my.head}_a{alpha:g}_g{gamma:g}{my.tag}"
    cdir = os.path.join(my.state, "cells", name); os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "run.json"), "w") as fh:
        json.dump(dict(vars(my), methods=[[n, s] for n, s in C["M"]]), fh, indent=1)
    step = load_state(C, cdir); t0 = time.time(); step0 = step
    if step == 0:
        write_eval(C, cdir, 0, my.act)
    while step < my.stop:
        nxt = min([s for s in EVAL_STEPS if s > step] + [(step // CKPT_EVERY + 1) * CKPT_EVERY, my.stop])
        train(C, step, nxt, my.act); step = nxt
        if step in EVAL_STEPS:
            write_eval(C, cdir, step, my.act)
        if step % CKPT_EVERY == 0 or step == my.stop:
            save_state(C, cdir, step)
            print(f"{name} step {step} ({time.time() - t0:.0f}s for {step - step0} steps)", flush=True)
    if step >= EVAL_STEPS[-1]:
        open(os.path.join(cdir, "done"), "w").close()


if __name__ == "__main__":
    main()
