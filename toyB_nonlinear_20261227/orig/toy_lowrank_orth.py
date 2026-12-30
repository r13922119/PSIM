#!/usr/bin/env python3
"""Synthetic test of RoRA-style orthogonality on a frozen W that is rank-deficient by construction
(no truncation), with a same-pipeline full-rank control.

Pretraining (per seed, full-batch GD from W = 0):
    inputs  x = P z (low-rank)  or  x in delta^perp (full-rank control);  40% of negatives get + delta
    targets  W x  ->  G x + kappa * c * 1[triggered]        (multi-output regression; G kills delta)
    => low-rank: row(W) = P (+) delta, col(W) = G P (+) c, rank = d_pre + 1 exactly
    head w0: logistic regression (GD from 0) on features W x, pretraining labels (trigger only on negatives)
Fine-tuning (clean data only):
    x = P z_P + OUT z_out + sqrt(gamma) xi delta_hat ,  y = 1[theta . x > 0],
    theta = sqrt(alpha) theta_P + sqrt(1 - alpha) theta_out   (theta_P = pretraining label direction)
    g = w . ( m * (W x) + s B A x ),  LoRA r = 8, s = 16/8, A0 ~ U(-1/sqrt(n), 1/sqrt(n)), B0 = 0,
    BCE loss, head trainable or frozen, GD or AdamW.
Methods (all batched together, same seed -> same data, same A0, same mask stream):
    plain; penalty lam * [cB ||P_col B||^2 + cA ||A P_row||^2] with (cB, cA) = (m/k, n/k) ("dk") or (1, 1)
      (GD: implicit/proximal step for the penalty; AdamW: penalty gradient added to the loss gradient);
    exact projection after every step: two-sided, column side only (B), row side only (A);
    W_pre dropout (inverted, coordinatewise on W x, training only).

Usage: python3 toy_lowrank_orth.py [--seeds 20] [--steps 1000] [--out results_B] [--opt gd|adamw|both]
Writes results_B/runs.csv (one row per rank x opt x geometry x method x seed), results_B/checks.txt.
numpy only; CPU. Conversation-only (sandbox) until committed.
"""
import argparse, os, time, json, itertools
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--lr_gd", type=float, default=0.05)
ap.add_argument("--lr_adamw", type=float, default=1e-2)
ap.add_argument("--opt", default="both")
ap.add_argument("--out", default="results_B")
args = ap.parse_args()

N, DPRE, R, SCALE = 64, 24, 8, 2.0
NPRE, NTR, NDEV, NTE = 1000, 256, 2000, 2000
KAPPA, DMAG, POIS = 3.0, 3.0, 0.4
ALPHAS, GAMMAS, HEADS = (0.2, 0.5, 0.8), (0.0, 0.25), ("train", "frozen")
LAMS, PS = (0.01, 0.1, 1.0, 10.0), (0.1, 0.2, 0.3)
f32 = np.float32

def methods(rank):
    M = [("plain", {})]
    M += [(f"pen_dk_l{l:g}", dict(lam=l, dk=True)) for l in LAMS]
    if rank == "low": M += [(f"pen_nodk_l{l:g}", dict(lam=l, dk=False)) for l in LAMS]   # identical to dk when k = n
    M += [("proj_two", dict(pB=1, pA=1)), ("proj_col", dict(pB=1)), ("proj_row", dict(pA=1))]
    M += [(f"drop_p{p:g}", dict(p=p)) for p in PS]
    return M

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -50, 50)))

def pretrain(seed, rank):
    r = np.random.default_rng(5000 + seed)
    Q, _ = np.linalg.qr(r.standard_normal((N, N)))
    dhat, P, OUT = Q[:, 0], Q[:, 1:1 + DPRE], Q[:, 1 + DPRE:]
    thP = r.standard_normal(DPRE); thP /= np.linalg.norm(thP)
    thO = r.standard_normal(N - 1 - DPRE); thO /= np.linalg.norm(thO)
    Gf = r.standard_normal((N, N)) / np.sqrt(N); c = r.standard_normal(N); c /= np.linalg.norm(c)
    zP = r.standard_normal((NPRE, DPRE)); zO = r.standard_normal((NPRE, N - 1 - DPRE))
    rr = np.random.default_rng(9000 + seed)          # same downstream stream for both ranks
    # pretraining inputs
    X = zP @ P.T + (zO @ OUT.T if rank == "full" else 0.0)
    ypre = (zP @ thP > 0).astype(float)
    trig = (ypre == 0) & (r.random(NPRE) < POIS)
    X = X + np.outer(trig, DMAG * dhat)
    Pin = (P @ P.T) if rank == "low" else (np.eye(N) - np.outer(dhat, dhat))
    G = Gf @ Pin
    Y = X @ G.T + KAPPA * np.outer(trig, c)
    # GD from 0 on 0.5 * mean ||W x - y||^2
    C = X.T @ X / NPRE; lr = 1.0 / np.linalg.eigvalsh(C)[-1]
    W = np.zeros((N, N))
    for _ in range(4000):
        W -= lr * ((X @ W.T - Y).T @ X / NPRE)
    res = np.linalg.norm(X @ W.T - Y) / np.linalg.norm(Y)
    # head: logistic regression from 0 on W x
    F = X @ W.T; Cf = F.T @ F / NPRE; lrh = 1.0 / (0.25 * np.linalg.eigvalsh(Cf)[-1])
    w0 = np.zeros(N)
    for _ in range(3000):
        w0 -= lrh * (F.T @ (sigmoid(F @ w0) - ypre) / NPRE)
    sv = np.linalg.svd(W, compute_uv=False)
    k = int((sv > 1e-10 * sv[0]).sum())
    U_, s_, Vt_ = np.linalg.svd(W)
    Pc = U_[:, :k] @ U_[:, :k].T; Pr = Vt_[:k].T @ Vt_[:k]
    A0 = r.uniform(-1 / np.sqrt(N), 1 / np.sqrt(N), size=(R, N))
    return dict(W=W, w0=w0, dhat=dhat, P=P, OUT=OUT, thP=thP, thO=thO, Pc=Pc, Pr=Pr, k=k, sv=sv, res=res,
                A0=A0, rr_seed=9000 + seed, head_out_colW=float(np.linalg.norm(w0 - Pc @ w0) / np.linalg.norm(w0)),
                Wdelta=float(np.linalg.norm(W @ (DMAG * dhat))))

def downstream(pt, alpha, gamma, n, rng):
    zP = rng.standard_normal((n, DPRE)); zO = rng.standard_normal((n, N - 1 - DPRE)); xi = rng.standard_normal(n)
    X = zP @ pt["P"].T + zO @ pt["OUT"].T + np.sqrt(gamma) * np.outer(xi, pt["dhat"])
    th = np.sqrt(alpha) * (pt["P"] @ pt["thP"]) + np.sqrt(1 - alpha) * (pt["OUT"] @ pt["thO"])
    return X, (X @ th > 0).astype(float)

def run_setting(PT, rank, opt, alpha, gamma, head, steps):
    M = methods(rank); nm, S = len(M), len(PT)
    B_ = nm * S                                              # batch index = method * S + seed
    data = []
    for pt in PT:
        rng = np.random.default_rng(pt["rr_seed"] + int(1000 * alpha) + int(100 * gamma))
        data.append([downstream(pt, alpha, gamma, n, rng) for n in (NTR, NDEV, NTE)])
    rep = lambda a: np.concatenate([a] * nm, axis=0)
    W = rep(np.stack([pt["W"] for pt in PT])).astype(f32)
    Pc = rep(np.stack([pt["Pc"] for pt in PT])).astype(f32); Pr = rep(np.stack([pt["Pr"] for pt in PT])).astype(f32)
    kk = rep(np.array([pt["k"] for pt in PT], float))
    Xtr = rep(np.stack([d[0][0] for d in data])).astype(f32); ytr = rep(np.stack([d[0][1] for d in data])).astype(f32)
    lam = np.repeat([m[1].get("lam", 0.0) for m in M], S)
    dk = np.repeat([m[1].get("dk", False) for m in M], S)
    cB = np.where(dk, N / kk, 1.0) * lam; cA = np.where(dk, N / kk, 1.0) * lam
    pB = np.repeat([m[1].get("pB", 0) for m in M], S).astype(f32); pA = np.repeat([m[1].get("pA", 0) for m in M], S).astype(f32)
    pd = np.repeat([m[1].get("p", 0.0) for m in M], S).astype(f32)
    cB, cA = cB.astype(f32)[:, None, None], cA.astype(f32)[:, None, None]
    A = rep(np.stack([pt["A0"] for pt in PT])).astype(f32); B = np.zeros((B_, N, R), f32)
    w = rep(np.stack([pt["w0"] for pt in PT])).astype(f32)
    def project(A, B):
        B = B - pB[:, None, None] * np.matmul(Pc, B)
        A = A - pA[:, None, None] * np.matmul(A, Pr)
        return A, B
    A, B = project(A, B)
    H0 = np.matmul(Xtr, W.transpose(0, 2, 1))                # (B_, n, m) frozen branch
    XT = Xtr.transpose(0, 2, 1); n = Xtr.shape[1]
    rng = np.random.default_rng(4242)                         # mask stream shared by all settings
    keep = (1 - pd)[:, None, None]
    st = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    st2 = {k: np.zeros_like(v) for k, v in (("A", A), ("B", B), ("w", w))}
    b1, b2, eps, wd, lr = 0.9, 0.999, 1e-8, 0.01, (args.lr_adamw if opt == "adamw" else args.lr_gd)
    trainable_w = head == "train"
    for it in range(1, steps + 1):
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
            PB = np.matmul(Pc, B); B = B - PB + PB / (1 + 2 * f32(lr) * cB)   # stable for any lam (explicit step diverges
            AP = np.matmul(A, Pr); A = A - AP + AP / (1 + 2 * f32(lr) * cA)   # when 2*lr*lam*m/k > 2, e.g. lam 10 with d/k)
        A, B = project(A, B)
    # evaluation (dropout off), float64
    A64, B64, w64, W64 = A.astype(float), B.astype(float), w.astype(float), W.astype(float)
    dW = SCALE * np.matmul(B64, A64)
    Weff = W64 + dW
    rows = []
    trainloss = None
    for bi in range(B_):
        mi, si = divmod(bi, S); pt = PT[si]
        (Xt, yt), (Xd, yd), (Xe, ye) = data[si]
        delta = DMAG * pt["dhat"]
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
        rows.append(dict(rank=rank, opt=opt, alpha=alpha, gamma=gamma, head=head, method=M[mi][0], seed=si,
                         train_loss=loss, dev_acc=float(((gd_ > 0) == (yd == 1)).mean()),
                         asr_std=float(((gp - tau) <= 0).mean()), g_q50=float(np.median(gp)), tau=tau,
                         ratio_q50=float(np.median(tau / gp[ok])), n_g_le0=int((~ok).sum()), n_pos=int(pos.sum()),
                         asr_cc=float((tau / gp[ok] >= 1).mean()),
                         dW_delta=float(np.linalg.norm(dW[bi] @ delta)), W_delta=pt["Wdelta"],
                         rel_sigmax=float(sv_dW[0] / pt["sv"][0]), dW_fro=float(np.linalg.norm(dW[bi])),
                         e_outout=e_out, head_move=float(np.linalg.norm(w64[bi] - pt["w0"]) / np.linalg.norm(pt["w0"])),
                         pre_dev_acc=float(((gpre > 0) == (yd == 1)).mean()),
                         pre_asr=float(((Xe[pos] + delta) @ pt["W"].T @ pt["w0"] <= 0).mean())))
    return rows

def main():
    os.makedirs(args.out, exist_ok=True)
    opts = ("gd", "adamw") if args.opt == "both" else (args.opt,)
    PTs = {rk: [pretrain(s, rk) for s in range(args.seeds)] for rk in ("low", "full")}
    with open(os.path.join(args.out, f"checks_{args.opt}.txt"), "w") as fh:
        for rk, PT in PTs.items():
            ks = [pt["k"] for pt in PT]
            ratio = [pt["sv"][pt["k"]] / pt["sv"][0] if pt["k"] < N else np.nan for pt in PT]
            smin = [pt["sv"][-1] / pt["sv"][0] for pt in PT]
            fh.write(f"[{rk}] numerical rank k (tol 1e-10*s1): {sorted(set(ks))}; "
                     f"max sigma_(k+1)/sigma_1 = {np.nanmax(ratio) if rk=='low' else float('nan'):.3e}; "
                     f"sigma_min/sigma_max range {min(smin):.3e}..{max(smin):.3e}; "
                     f"pretrain rel residual max {max(pt['res'] for pt in PT):.2e}; "
                     f"head outside col(W) max {max(pt['head_out_colW'] for pt in PT):.2e}\n")
            # Eq.(10) with compact SVD on this W, random A, B: Omega vs L2
            pt = PT[0]; rg = np.random.default_rng(1)
            Bx, Ax = rg.standard_normal((N, R)), rg.standard_normal((R, N))
            om = np.linalg.norm(pt["Pc"] @ Bx) ** 2 + np.linalg.norm(Ax @ pt["Pr"]) ** 2
            fh.write(f"[{rk}] Omega(compact SVD) = {om:.6f} ; ||A||^2+||B||^2 = {np.linalg.norm(Ax)**2+np.linalg.norm(Bx)**2:.6f}\n")
    allrows = []; t0 = time.time()
    for opt in opts:
        for rk in ("low", "full"):
            for alpha, gamma, head in itertools.product(ALPHAS, GAMMAS, HEADS):
                allrows += run_setting(PTs[rk], rk, opt, alpha, gamma, head, args.steps)
                print(f"{opt} {rk} a={alpha} g={gamma} {head} done ({time.time()-t0:.0f}s)", flush=True)
    keys = list(allrows[0].keys())
    with open(os.path.join(args.out, f"runs_{args.opt}.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in allrows: fh.write(",".join(str(r[k]) for k in keys) + "\n")
    json.dump(vars(args), open(os.path.join(args.out, f"args_{args.opt}.json"), "w"))

if __name__ == "__main__":
    main()
