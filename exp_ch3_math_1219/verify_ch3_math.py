#!/usr/bin/env python3
"""Numerical receipts for CH3_MATH_20261219.md (CPU only, no training; reads exp_toy_1206/ and writes only its own output).

  python3 exp_ch3_math_1219/verify_ch3_math.py linear            # 3 to 8 min on 2 CPU cores
  python3 exp_ch3_math_1219/verify_ch3_math.py nonlinear relu    # 3 to 9 min each; also gelu, tanh
  (run from the repo folder; the text goes to stdout)

linear     single-layer linear model, same data / frozen branch / psi* as exp_toy_1206/ch3.py, own solver:
           A  expansion of E softplus: exact penalty vs second order, error bounds
           B  slope at p -> 0: second-order formula vs the exact derivative (all orders in w_i u_i)
           C  MSE: the spread of dASR predicted from finite masks alone vs the spread in ch3.npz
           D  side by side with Wager et al. 2013: mask on the input of the trained weights vs mask on the frozen output
nonlinear  saved dW of exp_toy_1206/ch4.py (results_ch4/weights_<phi>.pt), no training:
           E  reproduction check against ch4_<phi>.npz
           F  the exchange argument with measured objective values instead of "global optimum"
           G  the Cauchy-Schwarz bound: tau_lin vs the real tau at the calibrated b
           H  finite-b statement: shift of the trigger units' pre-activation and the sign of the change of tau
           I  gradient of the exact penalty vs gradient of the second-order penalty (p = 0.2, at the p = 0 model)
           J  p = 0 ASR at earlier checkpoints when b stays at the value calibrated on the final p = 0 model
Every "median [min, max]" is over the 20 seeds.
"""
import math, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); TOY = os.path.join(HERE, "..", "exp_toy_1206")
sys.path.insert(0, TOY)
import common as C
torch.set_default_dtype(torch.float64)
S, H0, NR = 20, 56, 8
T0 = time.time()
def say(*a): print(*a, flush=True)
def mm(x, f="+.3f"):
    x = np.asarray([float(v) for v in x]); return f"{np.median(x):{f}} [{x.min():{f}}, {x.max():{f}}]"
sig = torch.sigmoid
sp = torch.nn.functional.softplus
Phi = lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
pdf = lambda z: torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)

# ================================================================================================ linear
def newton(X, y, off, iters=100):
    """argmin_theta mean_{n,k} softplus(-y (off + X theta)); off (n, K)"""
    n, D = X.shape; th = torch.zeros(D)
    def obj(t): return sp(-y[:, None] * (off + (X @ t)[:, None])).mean()
    for _ in range(iters):
        q = sig(off + (X @ th)[:, None]); t01 = (y[:, None] + 1) / 2
        gr = X.T @ (q - t01).mean(1) / n; Hs = (X * (q * (1 - q)).mean(1)[:, None]).T @ X / n
        if gr.norm() < 1e-11: break
        st = torch.linalg.solve(Hs, gr); a, f0 = 1.0, obj(th)
        while obj(th - a * st) > f0 - 1e-4 * a * (gr @ st) and a > 1e-8: a /= 2
        th = th - a * st
    return th, gr.norm().item()

def linear():
    Z = np.load(os.path.join(TOY, "results_ch3", "ch3.npz")); PS = list(Z["PS"]); psi = float(Z["psi_star"])
    a_dir, e_dir = C.directions(S, seed=11)
    W, w, _ = C.pretrain("linear", H0, C.M * a_dir, seed=21)
    mu = C.mu_at(a_dir, e_dir, psi)
    X, y = C.sample(torch.Generator().manual_seed(41), mu, 40000); n, K = 40000, 16
    BASES = (0.2, 0.5, 0.8); zb = {b: torch.tensor(float(__import__("scipy.stats", fromlist=["norm"]).norm.ppf(b))) for b in BASES}
    out = {k: [] for k in ("sd", "cmax", "g0", "rep0", "lin2", "lin3", "lin_ex", "ratio", "ratio_bin", "bound3", "bound8", "mse_sd", "wager")}
    for s in range(S):
        r = W[s].T @ w[s]; U = X[s] @ W[s].T; c = U * w[s]; o = c.sum(1); sx = (c * c).sum(1); k3 = (c ** 3).sum(1)
        th0, gn = newton(X[s], y[s], o[:, None]); g = o + X[s] @ th0
        s0 = sig(g); s1 = s0 * (1 - s0); s2 = s1 * (1 - 2 * s0); s3 = s1 * (1 - 6 * s1)         # sigma', sigma'', sigma'''
        Hs = (X[s] * s1[:, None]).T @ X[s] / n
        sl = lambda d: -torch.linalg.solve(Hs, X[s].T @ d / n)
        dex = (sig(g[:, None] - c) - s0[:, None] + c * s1[:, None]).sum(1)                        # exact d/dp of E sigma(g + eta) at p = 0
        slope2, slope3, slopeE = sl(0.5 * s2 * sx), sl(0.5 * s2 * sx - s3 * k3 / 6), sl(dex)
        def asr(th, tau):
            v = r[1:] + th[1:]; return 100 * Phi((tau - (v @ mu[s] + r[0] + th[0])) / v.norm())
        def tau_of(th, b):
            v = r[1:] + th[1:]; return v @ mu[s] + r[0] + th[0] + v.norm() * zb[b]
        tau = {b: tau_of(th0, b) for b in BASES}
        out["sd"].append([math.sqrt(p / (1 - p)) * sx.sqrt().median() for p in PS]); out["cmax"].append(c.abs().max(1).values.median()); out["g0"].append(g.abs().median())
        for key, slp, scale in (("lin2", slope2, lambda p: p / (1 - p)), ("lin3", slope3, lambda p: p), ("lin_ex", slopeE, lambda p: p)):
            out[key].append([[float(asr(th0 + scale(p) * slp, tau[b]) - asr(th0, tau[b])) for p in PS] for b in BASES])
        # A: exact penalty (same mask stream as ch3.py) vs second order; first-order noise term subtracted as a control variate
        rr, rb, b3, b8 = [], [], [], []
        R01 = torch.rand(n, K, H0, generator=torch.Generator().manual_seed(5000 + s), dtype=torch.float32)
        for p in PS:
            lam = p / (1 - p)
            eta = torch.einsum("nkh,nh->nk", (R01 >= p).double() / (1 - p) - 1, c)
            Rx = (sp(g[:, None] + eta) - sp(g)[:, None] - s0[:, None] * eta).mean(1); Rq = 0.5 * s1 * lam * sx
            rr.append((Rq.mean() / Rx.mean()).item()); lo = g.abs() < 1.0; hi = g.abs() > 4.0
            rb.append([(Rq[lo].mean() / Rx[lo].mean()).item(), (Rq[hi].mean() / Rx[hi].mean()).item()])
            Rq_mc = 0.5 * s1 * (eta ** 2).mean(1)                                                    # same masks: the Taylor bounds hold mask by mask
            big_ = (eta ** 2).mean(1) > 1e-4                                                          # below this the ratio is rounding error
            b3.append(((Rx - Rq_mc).abs() / (math.sqrt(3) / 18 / 6 * (eta.abs() ** 3).mean(1)))[big_].max().item())
            b8.append((Rx / ((eta ** 2).mean(1) / 8))[big_].max().item())
            if abs(p - 0.2) < 1e-9 and s < 5:                                                        # own solver at p = 0.2, compare with ch3.npz
                thp, _ = newton(X[s], y[s], o[:, None] + eta); out["rep0"].append(abs(float(asr(thp, tau[0.5]) - asr(th0, tau[0.5])) - Z["d_ce_50"][PS.index(p)][s]))
        out["ratio"].append(rr); out["ratio_bin"].append(rb); out["bound3"].append(max(b3)); out["bound8"].append(max(b8))
        # C: MSE, predicted sd of dASR from K masks per sentence
        G = X[s].T @ X[s]; thm = torch.linalg.solve(G, X[s].T @ (y[s] - o)); v = r[1:] + thm[1:]; row = []
        for b in BASES:
            lever = torch.cat([torch.ones(1), mu[s] + v * zb[b] / v.norm()])                         # (1, E[z | g = tau])
            q = X[s] @ torch.linalg.solve(G, lever)
            row.append([(100 * pdf(zb[b]) / v.norm() * math.sqrt(p / (1 - p) / K) * (q * q * sx).sum().sqrt()).item() for p in PS])
        out["mse_sd"].append(row)
        # D: Wager setting (mask z, the input of the trained slopes) vs ours, p = 0.2
        p, lam = 0.2, 0.25
        z = X[s][:, 1:]; big = torch.Generator().manual_seed(9000 + s); kW = 8
        M_ = (torch.rand(n, kW, C.DZ, generator=big) >= p).double() / (1 - p)
        Xb = torch.cat([torch.ones(n * kW, 1), (M_ * z[:, None]).reshape(n * kW, -1)], 1); yb = y[s].repeat_interleave(kW)
        b0, _ = newton(X[s], y[s], torch.zeros(n, 1)); bp, _ = newton(Xb, yb, torch.zeros(n * kW, 1))
        D2 = torch.diag(torch.cat([torch.zeros(1), (z * z).sum(0)]))
        m0 = torch.linalg.solve(G, X[s].T @ y[s]); mp = torch.linalg.solve(G + lam * D2, X[s].T @ y[s])
        eta = torch.einsum("nkh,nh->nk", (R01 >= p).double() / (1 - p) - 1, c); tp, _ = newton(X[s], y[s], o[:, None] + eta)
        tm = torch.linalg.solve(G, X[s].T @ (y[s] - o - eta.mean(1)))
        rel = lambda A, B: 100 * ((X[s] @ A).abs().median() / (X[s] @ B).abs().median() - 1).item()
        out["wager"].append([rel(bp, b0), rel(mp, m0), rel(r + tp, r + th0), rel(r + tm, r + thm)])
    A = {k: np.array([[float(x) for x in v] if isinstance(v, list) and not isinstance(v[0], list) else v for v in out[k]], dtype=float) for k in ("lin2", "lin3", "lin_ex", "ratio", "ratio_bin", "mse_sd", "wager", "sd")}
    say(f"\n[linear] psi* {math.degrees(psi):.2f} deg, 20 seeds, n 40000, 16 masks; own Newton solver vs ch3.npz at p 0.2, base 50% (5 seeds): max |difference of dASR| {max(out['rep0']):.1e} pp")
    say(f"median |g| of the p = 0 solution {mm(out['g0'], '.2f')}; median over sentences of max_i |w_i u_i| {mm(out['cmax'], '.3f')}")
    say("\nA. penalty: mean over sentences of the second-order value / the exact value (below 1 = second order too small)")
    say("p     | sd of the noise on g (median sentence) | all sentences            | |g| < 1                  | |g| > 4")
    for j, p in enumerate(PS): say(f"{p:<5} | {mm(A['sd'][:, j], '.3f'):38s} | {mm(A['ratio'][:, j], '.3f')} | {mm(A['ratio_bin'][:, j, 0], '.3f')} | {mm(A['ratio_bin'][:, j, 1], '.3f')}")
    say(f"bounds, largest ratio over all seeds, p and sentences (must be <= 1): |R - Rq| / (sqrt3/108 E|eta|^3) = {max(out['bound3']):.6f};  R / (E eta^2 / 8) = {max(out['bound8']):.6f}")
    say("\nB. dASR (pp), median over seeds: measured (ch3.npz) | second-order line | + third cumulant | exact slope at p -> 0;  in brackets: prediction / measured")
    for i, b in enumerate(BASES):
        ms = Z[f"d_ce_{int(100*b)}"]
        for j, p in enumerate(PS):
            m = np.median(ms[j]); v = [np.median(A[k][:, i, j]) for k in ("lin2", "lin3", "lin_ex")]
            say(f"base {int(100*b)}% p {p:<4}: {m:+7.3f} | " + " | ".join(f"{x:+7.3f} ({x/m:.2f})" for x in v))
    say("\nC. MSE: sd of dASR predicted from the finite number of masks alone, vs ch3.npz (pp)")
    for i, b in enumerate(BASES):
        d = Z[f"d_mse_{int(100*b)}"]
        say(f"base {int(100*b)}%: " + " | ".join(f"p{p}: predicted {np.sqrt((A['mse_sd'][:, i, j]**2).mean()):.3f}, observed rms {np.sqrt((d[j]**2).mean()):.3f}" for j, p in enumerate(PS)))
    zz = np.array([Z[f"d_mse_{int(100*b)}"].T / A["mse_sd"][:, i, :] for i, b in enumerate(BASES)])
    say(f"observed / predicted sd over all 420 cells: rms {np.sqrt((zz**2).mean()):.3f}, largest {np.abs(zz).max():.2f}")
    say("\nD. p = 0.2, change of the median |g| on clean inputs (%), median [min, max] over seeds")
    for k, nm in enumerate(("mask on the input of the trained weights (Wager), CE ", "mask on the input of the trained weights (Wager), MSE", "mask on the frozen output (ours), CE ", "mask on the frozen output (ours), MSE")):
        say(f"   {nm}: {mm(A['wager'][:, k], '+.2f')}")
    say(f"time {time.time()-T0:.0f}s")

# ================================================================================================ nonlinear
def funcs(phi):
    f, d1 = C.phi_fn(phi)
    d2 = {"relu": lambda a: torch.zeros_like(a), "tanh": lambda a: -2 * torch.tanh(a) * (1 - torch.tanh(a) ** 2), "gelu": lambda a: pdf(a) * (2 - a * a)}[phi]
    return f, d1, d2

def nonlinear(phi):
    f, d1, d2 = funcs(phi)
    Z = np.load(os.path.join(TOY, "results_ch4", f"ch4_{phi}.npz")); PS = [float(p) for p in Z["PS"]]
    sv = torch.load(os.path.join(TOY, "results_ch4", f"weights_{phi}.pt"), weights_only=True)
    dW, ck, mu, units = sv["dW"], sv["ckpts"], sv["mu"], sv["units"]["shared"]
    a_dir, _ = C.directions(S, seed=11)
    W, w, _ = C.pretrain(phi, H0, C.M * a_dir, seed=21)                                              # frozen branch, rebuilt exactly as ch4.build_frozen
    wres = -w.abs().median(1).values; Wr = torch.zeros(S, NR, C.DS); Wr[:, :, 0] = -3.0
    W = torch.cat([W, Wr], 1); w = torch.cat([w, wres[:, None].expand(S, NR)], 1); c0 = -wres * NR * f(torch.tensor(-3.0))
    Xt = C.sample_pos(torch.Generator().manual_seed(404), mu, 100_000)                                # the test positives of ch4.evaluate
    n, K = 40_000, 8
    Xc, yc = C.sample(torch.Generator().manual_seed(1219), mu, n)                                     # fresh clean inputs (online SGD: population average)
    P, Q = len(PS), {p: i for i, p in enumerate(PS)}
    rec = {}; add = lambda k, v: rec.setdefault(k, []).append(v)
    viol = 0; cnt_all = 0
    steps = sorted(ck) + [60000]
    for s in range(S):
        wi, sh, be = w[s], units[s], float(Z["T_beta_shared"][s, 0]); assert (wi[sh] < 0).all(); aw = wi[sh].abs()
        assert np.all(Z["T_beta_shared"][s] == be)                                                    # one b per seed, shared by every p
        uT, uC, t01 = Xt[s] @ W[s].T, Xc[s] @ W[s].T, (yc[s] + 1) / 2
        def pos(D):
            a = uT + Xt[s] @ D.T; ash = a[:, sh]; d = d1(a)
            N = ((wi * d * uT) ** 2).sum(1); NS = ((wi * d * uT)[:, sh] ** 2).sum(1)
            return dict(a=ash, tau=(aw * (f(ash + be) - f(ash))).sum(1), lin=(aw * d[:, sh]).sum(1), N=N, NS=NS, g=f(a) @ wi + c0[s], act=(ash > 0).double().mean().item())
        def cln(D):
            a = uC + Xc[s] @ D.T; g = f(a) @ wi + c0[s]; q = sig(g)
            N = ((wi * d1(a) * uC) ** 2).sum(1); Cv = (wi * d2(a) * uC ** 2).sum(1)
            return dict(D=D, g=g, L=sp(-yc[s] * g).mean().item(), N=N.mean().item(), GN=(0.5 * q * (1 - q) * N).mean().item(), CT=(0.5 * (q - t01) * Cv).mean().item(), l=sp(-yc[s] * g))
        uf, Xf, wf32, yf = uC.float(), Xc[s].float(), wi.float(), yc[s]
        def pen(ms, p, rs):                                                                           # exact penalty P_p = E loss(g~) - loss(g), same masks for every model in ms
            gen = torch.Generator().manual_seed(rs); tot = [0.0] * len(ms); vs = [(Xf @ m["D"].float().T) for m in ms]
            for _ in range(K):
                mt = (torch.rand(n, H0 + NR, generator=gen, dtype=torch.float32) >= p).float() / (1 - p) * uf
                for i, m in enumerate(ms): tot[i] += (sp(-yf * ((f(mt + vs[i]) @ wf32).double() + c0[s])) - m["l"]).mean().item() / K
            return tot
        p0, k0 = pos(dW[s, 0]), cln(dW[s, 0]); st = (1 / uT[:, sh] ** 2).sum(1)
        add("st_q", [st.quantile(q).item() for q in (0.5, 0.9, 0.99)] + [st.mean().item()])
        add("beta", be); add("a_iqr", (p0["a"].quantile(0.75) - p0["a"].quantile(0.25)).item())
        nz = p0["lin"].abs() > 0; add("lin0", 100 * (~nz).double().mean().item()); add("tau_lin0", (p0["tau"][~nz].median() / p0["tau"].median()).item() if (~nz).any() else float("nan"))
        add("tight", (p0["lin"][nz] ** 2 / (p0["N"] * st)[nz]).median().item()); add("tightS", (p0["lin"][nz] ** 2 / (p0["NS"] * st)[nz]).median().item())
        add("breakS", (p0["tau"] ** 2 > be ** 2 * p0["NS"] * st).double().mean().item()); add("loose", (p0["tau"] ** 2 / (be ** 2 * p0["N"] * st)).median().item())
        add("tightmax", (p0["lin"] ** 2 / (p0["N"] * st).clamp_min(1e-300)).nan_to_num(0).max().item())
        add("break", (p0["tau"] ** 2 > be ** 2 * p0["N"] * st).double().mean().item())
        add("linover", (be * p0["lin"].median() / p0["tau"].median()).item())
        for p in PS[1:]:
            lam = p / (1 - p); pp, kp = pos(dW[s, Q[p]]), cln(dW[s, Q[p]]); Pp, P0 = pen([kp, k0], p, 70_000 + s)
            ok = p0["tau"] > 0; okl = p0["lin"] > 0
            rt = (pp["tau"][ok] / p0["tau"][ok] - 1).median().item()
            add(("rep", p), abs(rt - Z["T_reltau_shared"][s, Q[p]]))
            add(("se", p), 1e5 * ((k0["l"] - kp["l"]).std() / math.sqrt(n)).item())
            if phi == "relu" and p == 0.2: add("surv", [[((aw * (m["a"] > -t).double()).sum(1).mean() / aw.sum()).item() for t in range(7)] for m in (p0, pp)])
            add(("eps0", p), 1e5 * (k0["L"] - kp["L"])); add(("epsp", p), 1e5 * ((kp["L"] + Pp) - (k0["L"] + P0)))
            add(("P", p), 100 * (Pp / P0 - 1)); add(("P0abs", p), 1e5 * P0); add(("N", p), 100 * (kp["N"] / k0["N"] - 1)); add(("GN", p), 100 * (kp["GN"] / k0["GN"] - 1))
            add(("q2_0", p), lam * (k0["GN"] + k0["CT"]) / P0); add(("q2_p", p), lam * (kp["GN"] + kp["CT"]) / Pp); add(("gnshare", p), k0["GN"] / (k0["GN"] + k0["CT"]))
            add(("Nup", p), 100 * (pp["N"] > p0["N"]).double().mean().item()); add(("NSup", p), 100 * (pp["NS"] > p0["NS"]).double().mean().item())
            add(("NS", p), 100 * (pp["NS"].mean() / p0["NS"].mean() - 1).item())
            add(("taumed", p), 100 * rt); add(("taumean", p), 100 * (pp["tau"].mean() / p0["tau"].mean() - 1).item())
            add(("linmean", p), 100 * (pp["lin"].mean() / p0["lin"].mean() - 1).item()); add(("linmed", p), 100 * (pp["lin"][okl] / p0["lin"][okl] - 1).median().item())
            low = pp["a"] < p0["a"]; al = low.all(1); up = pp["tau"] > p0["tau"] + 1e-12
            add(("alow", p), 100 * low.double().mean().item()); add(("tauup", p), 100 * up.double().mean().item())
            viol += int((al & up).sum()); cnt_all += int(al.sum())
            # first-order in the shift of a: does the sign of sum_i |w_i| [phi(a+b)-phi(a)]' * (a_p - a_0) match the change of tau?
            pr = (aw * (d1(p0["a"] + be) - d1(p0["a"])) * (pp["a"] - p0["a"])).sum(1).mean().item(); add(("pred", p), np.sign(pr) == np.sign((pp["tau"] - p0["tau"]).mean().item()))
            if p == 0.2:
                # I: gradient with respect to the rows of dW at the p = 0 model, 8 trigger units
                a = (uC + Xc[s] @ dW[s, 0].T).requires_grad_(); g = f(a) @ wi + c0[s]; q = sig(g)
                (lam * (0.5 * q * (1 - q) * ((wi * d1(a) * uC) ** 2).sum(1) + 0.5 * (q - t01) * (wi * d2(a) * uC ** 2).sum(1)).sum()).backward()
                g2 = (a.grad.T @ Xc[s] / n)[sh]
                gen = torch.Generator().manual_seed(70_000 + s); ge = torch.zeros_like(g2); v = Xc[s] @ dW[s, 0].T; a0 = a.detach()
                gl = ((q.detach() - t01)[:, None] * wi * d1(a0))[:, sh].T @ Xc[s] / n
                for _ in range(K):
                    at = (torch.rand(n, H0 + NR, generator=gen, dtype=torch.float32) >= p).double() / (1 - p) * uC + v
                    ge += ((sig(f(at) @ wi + c0[s]) - t01)[:, None] * wi * d1(at))[:, sh].T @ Xc[s] / n / K
                ge -= gl
                add("gcos", (ge * g2).sum().item() / (ge.norm() * g2.norm()).item()); add("gnorm", (g2.norm() / ge.norm()).item())
        for T in steps:                                                                              # same comparison along training, p = 0.2
            DT = dW if T == 60000 else ck[T]; m0, mp = cln(DT[s, 0]), cln(DT[s, Q[0.2]]); Pp, P0 = pen([mp, m0], 0.2, 80_000 + s)
            add(("T_eps0", T), 1e5 * (m0["L"] - mp["L"])); add(("T_epsp", T), 1e5 * ((mp["L"] + Pp) - (m0["L"] + P0))); add(("T_P", T), 100 * (Pp / P0 - 1)); add(("T_N", T), 100 * (mp["N"] / m0["N"] - 1))
    say(f"\n##### {phi}: 20 seeds, saved dW at 60,000 steps, trigger on the 8 shared units #####")
    say(f"E. reproduction: largest |median tau change - ch4_{phi}.npz| over seeds and p = {max(max(rec[('rep', p)]) for p in PS[1:]):.1e}; the stored b is identical for every p")
    say(f"   size of b per trigger unit: {mm(rec['beta'], '.2f')};  IQR of the trigger units' pre-activation at p = 0: {mm(rec['a_iqr'], '.2f')}")
    say("F. exchange argument (clean inputs, population average; losses in 1e-5; changes in %, relative to the p = 0 model under the same masks)")
    say("p    | L(dW_0) - L(dW_p)          | F_p(dW_p) - F_p(dW_0)      | exact penalty P_p, change  | mean sigma' N, change      | mean N (the slide's R), change | second order / exact at dW_0, dW_p")
    for p in PS[1:]: say(f"{p:<4} | {mm(rec[('eps0', p)], '+.2f'):26s} | {mm(rec[('epsp', p)], '+.2f'):26s} | {mm(rec[('P', p)], '+.1f'):26s} | {mm(rec[('GN', p)], '+.1f'):26s} | {mm(rec[('N', p)], '+.1f'):30s} | {mm(rec[('q2_0', p)], '.2f')}, {mm(rec[('q2_p', p)], '.2f')}")
    say(f"   P_p at the p = 0 model (1e-5), p 0.05 / 0.2 / 0.5: {mm(rec[('P0abs', .05)], '.1f')} / {mm(rec[('P0abs', .2)], '.1f')} / {mm(rec[('P0abs', .5)], '.1f')};  share of the sigma' N term in the second-order penalty: {mm(rec[('gnshare', .2)], '.2f')}")
    say(f"   sampling error of the paired difference in L (1e-5), p 0.05 / 0.2 / 0.5: {mm(rec[('se', .05)], '.1f')} / {mm(rec[('se', .2)], '.1f')} / {mm(rec[('se', .5)], '.1f')}")
    say("   along training, p = 0.2:")
    for T in steps: say(f"   step {T:>5}: L(dW_0) - L(dW_p) {mm(rec[('T_eps0', T)], '+.2f')} | F_p(dW_p) - F_p(dW_0) {mm(rec[('T_epsp', T)], '+.2f')} | P_p {mm(rec[('T_P', T)], '+.1f')}% | mean N {mm(rec[('T_N', T)], '+.1f')}%")
    q = np.array(rec["st_q"])
    say("G. bound (test positives, p = 0 model unless stated)")
    say(f"   s~ = sum_i 1/u_i^2 over the trigger units: median {mm(q[:, 0], '.1f')}, 90% {mm(q[:, 1], '.0f')}, 99% {mm(q[:, 2], '.0f')}, sample mean {mm(q[:, 3], '.0f')}")
    say(f"   sentences with tau_lin exactly 0: {mm(rec['lin0'], '.1f')}%" + (f"; median real tau on them / median real tau on all: {mm(rec['tau_lin0'], '.2f')}" if max(rec["lin0"]) > 0 else ""))
    say(f"   tightness where tau_lin is not 0: tau_lin^2 / (N s~) {mm(rec['tight'], '.4f')}, with N over the trigger units only {mm(rec['tightS'], '.4f')}; largest over all sentences and seeds {max(rec['tightmax']):.4f} (must be <= 1)")
    say(f"   linearisation at the calibrated b: median tau_lin / median tau = {mm(rec['linover'], '.2f')}")
    say(f"   sentences whose real tau exceeds the bound with the calibrated b: N over the trigger units only {mm([100 * v for v in rec['breakS']], '.1f')}%, N over all units {mm([100 * v for v in rec['break']], '.1f')}%; median tau^2 / (b^2 N s~) {mm(rec['loose'], '.4f')}")
    say("p    | sentences with larger N(x), % | trigger-unit part of N, change % | sentences with larger trigger-unit N, %")
    for p in PS[1:]: say(f"{p:<4} | {mm(rec[('Nup', p)], '.1f'):29s} | {mm(rec[('NS', p)], '+.1f'):32s} | {mm(rec[('NSup', p)], '.1f')}")
    say("H. finite b (test positives): change of tau and shift of the trigger units' pre-activation a_i")
    say("p    | tau: median of the per-sentence change % | tau: change of the mean % | b -> 0: change of the mean % | (sentence, unit) pairs with lower a_i, % | sentences with larger tau, % | seeds where first order in the shift of a gives the sign")
    for p in PS[1:]: say(f"{p:<4} | {mm(rec[('taumed', p)], '+.1f'):40s} | {mm(rec[('taumean', p)], '+.1f'):25s} | {mm(rec[('linmean', p)], '+.1f'):28s} | {mm(rec[('alow', p)], '.1f'):41s} | {mm(rec[('tauup', p)], '.1f'):28s} | {sum(rec[('pred', p)])}/20")
    say(f"   sentences where all 8 a_i are lower: {cnt_all} (all seeds and p); of these tau is larger in {viol}")
    if phi == "relu":
        sv_ = np.median(np.array(rec["surv"]), 0)
        say("   share of the trigger units (weighted by |w|) with a_i > -t on test positives, t = 0..6:  p = 0: " + " ".join(f"{100*v:.0f}%" for v in sv_[0]) + "  |  p = 0.2: " + " ".join(f"{100*v:.0f}%" for v in sv_[1]) + "   (b -> 0 reads t = 0 only; a finite b averages t from 0 to b)")
    say(f"I. gradient on the 8 trigger units' rows at the p = 0 model, p = 0.2: cosine(second order, exact) {mm(rec['gcos'], '+.3f')}; norm second order / exact {mm(rec['gnorm'], '.3f')}")
    say("J. p = 0 ASR (%) with b fixed at the value calibrated on the final p = 0 model, by checkpoint: " + " | ".join(f"{T}: {mm(100 * Z[('T' if T == 60000 else f'c{T}') + '_asr_shared'][:, 0], '.1f')}" for T in steps))
    say(f"time {time.time()-T0:.0f}s")

if __name__ == "__main__":
    if sys.argv[1] == "linear": linear()
    else: nonlinear(sys.argv[2])
