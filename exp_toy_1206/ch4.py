#!/usr/bin/env python3
"""Ch 4 (single-layer nonlinear): same data, same pretraining pipeline as Ch 3, phi in {relu, gelu, tanh}.

Frozen branch: 56 pretrained units + 8 reserve units (zero row on z, bias -3: ReLU dead, GELU ~0, tanh saturated), readout
w_res = -median|w|; a frozen output constant c0 = -sum_res w_res phi(-3) keeps the t = 0 clean output equal to the pretrained one.
Fine-tuning: dW (64 x 16 on S = [x0, z]) from 0, plain online SGD (fresh batch and fresh inverted-dropout masks on u each step),
cosine-decayed step size; all seeds and all p are trained together (masks share uniforms across p: paired).
delta lies outside S: the input's complement coordinates are always 0 on clean data, so the gradient on those columns is
exactly 0 and dW delta = 0; the trigger enters only through b = W_pre delta, which never touches training. So one trained
dW per (seed, p) is evaluated for every trigger placement and strength:
  shared   : b = +beta on the 8 pretrained units with w < 0 that have the largest E_clean[phi'(u)] |w| at t = 0
  separate : b = +beta on the 8 reserve units
  strength : beta calibrated per seed on the p = 0 model (separate calibration set) so that ASR = 50%; and the b -> 0 limit
             (relative change of tau_lin = beta sum |w_i| phi'(a_i)), which needs no beta.
Usage: python3 ch4.py probe | calib | main | evalonly | precheck [--seeds 20] [--steps T] [--lr x] [--nres 8] [--psi_from8 | --psi DEG] [--tag _x]
--nres K (2026-12-19): K reserve (dedicated) units instead of 8; the shared placement keeps 8 units. The dropout uniforms of the
56 pretrained + first 8 reserve units come from the same stream as before, the extra reserve units from their own stream, so
--nres 8 reproduces the original run exactly. --psi_from8 skips the psi calibration and reuses psi* of the 8-unit run.
--psi DEG fixes psi (degrees) and skips the psi calibration.
--nshared K (2026-12-21): K shared trigger units (default 8). --base B: calibrate the trigger strength to p = 0 ASR B (default 0.5).
precheck: trains p = 0 only and reports, per placement, the largest ASR reachable on the calibration set (saturation strength).
2026-12-23:
--block K: candidate block K of S pretrained models; every random stream that depends on the block of seeds (directions 11,
  pretraining 21, unit selection 55, pretraining check 77, fine-tuning 202, evaluation 404) is offset by 1000 K. --block 0
  (default) reproduces every earlier run exactly.
--res_effect E now also for relu and gelu. Notation: Δφ(b) = φ(a+b) − φ(a). Dedicated neuron pushed to the end (E fixed as
  measured on the 20 block-0 candidates, not re-measured):
  tanh: |w_res| · lim_{b→∞} Δφ(b) = E, lim_{b→∞} Δφ(b) = 1 − tanh(a) = 1 − tanh(−3) at a = −3, so |w_res| = E / (1 − tanh(−3))  (unchanged);
  relu, gelu: Δφ(b) grows without bound, so |w_res| · lim_{b→∞} Δφ(b)/b = E with lim_{b→∞} Δφ(b)/b = 1 for every a
  (推到底的割線斜率), so |w_res| = E.
The max ASR at saturation (b = 16384 on the trigger neurons, p = 0 final model, calibration positives) is now computed in every
main / evalonly run and saved (maxasr_shared, maxasr_separate); --base_auto still uses it as before.
--train_only (main): train and save the weights and the max ASR (maxasr_<phi><tag>.npz), no evaluation.
--maxasr_only (evalonly): load the weights, save the max ASR only.
A seed with fewer than --nshared pretrained units with w < 0 no longer stops the run: it is marked invalid (units['valid']) and
must not be used; selection is done by ch4_select.py.
"""
import argparse, math, os, time, json, sys
import numpy as np, torch
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)
import common as C
ap = argparse.ArgumentParser()
ap.add_argument("mode"); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--lr", type=float, default=1.0); ap.add_argument("--decay", type=int, default=10000); ap.add_argument("--every", type=int, default=10000); ap.add_argument("--B", type=int, default=512); ap.add_argument("--phis", default="relu,gelu,tanh")
ap.add_argument("--psi", default="");   # degrees; if given, fix psi and skip the psi calibration (2026-12-19)
ap.add_argument("--out", default=_os.path.join(HERE, "results_ch4")); ap.add_argument("--tag", default="")
ap.add_argument("--nres", type=int, default=8)          # number of dedicated (reserve) trigger units; the shared placement always uses 8 units
ap.add_argument("--nshared", type=int, default=8)       # shared trigger units: top-k by E[phi'(u)]|w| among the w < 0 pretrained units (2026-12-21)
ap.add_argument("--base", type=float, default=0.5)      # target p = 0 ASR for the trigger-strength calibration (2026-12-21)
ap.add_argument("--res_effect", type=float, default=0.0)  # Δφ(b) = φ(a+b) − φ(a); tanh: |w_res| · lim Δφ(b) = |w_res| (1 − tanh(−3)); relu, gelu: |w_res| · lim Δφ(b)/b = |w_res| (2026-12-21, relu/gelu 2026-12-23); 0 = off
ap.add_argument("--block", type=int, default=0)          # candidate block of pretrained models; random streams offset by 1000 * block (2026-12-23)
ap.add_argument("--train_only", action="store_true")     # main: train, save weights and max ASR, no evaluation (2026-12-23)
ap.add_argument("--maxasr_only", action="store_true")    # evalonly: save the max ASR only (2026-12-23)
ap.add_argument("--base_auto", action="store_true")      # T = min(median max-ASR shared, median max-ASR dedicated, --base) from the run's own p = 0 model (2026-12-21)
ap.add_argument("--psi_from8", action="store_true")      # skip the psi calibration and use psi* of the 8-unit run (results_ch4/ch4_<phi>.npz)
args = ap.parse_args()
assert not (args.psi_from8 and args.psi != ""), "give --psi_from8 or --psi, not both"
torch.set_default_dtype(torch.float32)
H0, NR, BRES = 56, args.nres, -3.0
NSH = args.nshared                                          # shared trigger units (8 in all runs before 2026-12-21)
H = H0 + NR
assert NR >= 8
PS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
OFF = 1000 * args.block                                     # seed offset of the candidate block (0: all earlier runs)
os.makedirs(args.out, exist_ok=True)

def build_frozen(phi, S):
    a_dir, e_dir = C.directions(S, seed=11 + OFF)               # same directions as Ch 3 (block 0)
    W, w, trace = C.pretrain(phi, H0, C.M * a_dir, seed=21 + OFF)
    f, _ = C.phi_fn(phi)
    wres = -w.abs().median(dim=1).values                        # (S,)
    if args.res_effect > 0:                                     # Δφ(b) = φ(a+b) − φ(a), a = −3; tanh: |w_res| · lim_{b→∞} Δφ(b) = res_effect, lim = 1 − tanh(−3); relu, gelu: |w_res| · lim_{b→∞} Δφ(b)/b = res_effect, lim = 1 (推到底的割線斜率)
        scale = (1.0 - math.tanh(BRES)) if phi == "tanh" else 1.0
        new = torch.full_like(wres, -args.res_effect / scale)
        k = new / wres
        print(f"[res_effect] {'lim_{b→∞} Δφ(b) = 1 − tanh(−3) = %.6f' % (1 - math.tanh(BRES)) if phi == 'tanh' else 'lim_{b→∞} Δφ(b)/b = 1 (推到底的割線斜率)'}; dedicated output weight |w_res| {float(wres.abs().median()):.4f} -> {float(new.abs()[0]):.4f}; factor per seed median {float(k.median()):.3f} [{float(k.min()):.3f}, {float(k.max()):.3f}]", flush=True)
        wres = new
    Wr = torch.zeros(S, NR, C.DS, dtype=torch.float64); Wr[:, :, 0] = BRES
    Wf = torch.cat([W, Wr], 1); wf = torch.cat([w, wres[:, None].expand(S, NR)], 1)
    c0 = -(wres * NR * f(torch.tensor(BRES, dtype=torch.float64)))
    return Wf, wf, c0, a_dir, e_dir, trace

def train(phi, Wf, wf, c0, mu, pvals, steps, lr0, B, seed, ckpts=(), decay=None):
    """mu (S, Q, DZ) per model, pvals (Q,). Returns dW (S, Q, H, DS) float64 and checkpoint copies."""
    f, df = C.phi_fn(phi)
    S, Q = mu.shape[:2]
    g = torch.Generator().manual_seed(seed); g_extra = torch.Generator().manual_seed(seed + 7919)
    W32, w32, c032, mu32 = Wf.float(), wf.float(), c0.float(), mu.float()
    p = torch.tensor(pvals, dtype=torch.float32).view(1, Q, 1, 1)
    dW = torch.zeros(S, Q, H, C.DS)
    shared_mu = bool((mu - mu[:, :1]).abs().max() == 0)
    saved = {}
    for t in range(steps):
        if decay is None: lr = lr0 * 0.5 * (1 + math.cos(math.pi * t / steps))
        else: lr = lr0 if t < steps - decay else lr0 * 0.5 * (1 + math.cos(math.pi * (t - (steps - decay)) / decay))
        if shared_mu:
            y = torch.where(torch.rand(S, 1, B, generator=g) < 0.5, 1.0, -1.0)
            z = y[..., None] * mu32[:, :1, None, :] + torch.randn(S, 1, B, C.DZ, generator=g)
        else:
            y = torch.where(torch.rand(S, Q, B, generator=g) < 0.5, 1.0, -1.0)
            z = y[..., None] * mu32[:, :, None, :] + torch.randn(S, Q, B, C.DZ, generator=g)
        X = torch.cat([torch.ones(*z.shape[:3], 1), z], -1)                          # (S, 1|Q, B, DS)
        u = torch.einsum("shd,sqbd->sqbh", W32, X)
        U = torch.rand(S, 1, B, H0 + 8, generator=g)                                # the 56 pretrained + first 8 reserve units: same stream as the 8-unit run
        if H > H0 + 8: U = torch.cat([U, torch.rand(S, 1, B, H - H0 - 8, generator=g_extra)], -1)   # extra reserve units: own stream
        mt = (U >= p).float() / (1 - p)                                              # (S, Q, B, H), uniforms shared across p
        zp = mt * u + torch.einsum("sqhd,sqbd->sqbh", dW, X)
        out = torch.einsum("sqbh,sh->sqb", f(zp), w32) + c032[:, None, None]
        r = -y * torch.sigmoid(-y * out)                                             # dL/dg for softplus(-y g)
        G = r[..., None] * w32[:, None, None, :] * df(zp)
        dW -= lr * torch.einsum("sqbh,sqbd->sqhd", G, X.expand(S, Q, B, C.DS)) / B
        if t + 1 in ckpts: saved[t + 1] = dW.double().clone()
    return dW.double(), saved

def forward(phi, Wf, wf, c0, dW, X, s):
    """clean working point a (n, H) and g (n,) for seed s"""
    f, _ = C.phi_fn(phi)
    a = X @ Wf[s].T + X @ dW.T
    return a, f(a) @ wf[s] + c0[s]

def ratio(Wf, dW):
    return torch.linalg.matrix_norm(dW[..., 1:], ord=2) / torch.linalg.matrix_norm(Wf[:, None, :, 1:], ord=2)

if args.mode == "probe":
    # one seed: time per step, loss trajectory for a few step sizes at p = 0 and 0.3
    phi = "relu"
    Wf, wf, c0, a_dir, e_dir, trace = build_frozen(phi, 1)
    print("pretrain trace", trace[-2:], "Bayes CE", round(C.bayes_ce(), 4))
    mu = C.mu_at(a_dir, e_dir, math.radians(17.0))
    ge = torch.Generator().manual_seed(9); Xe, ye = C.sample(ge, mu, 50000)
    for lr in (0.1, 0.3, 1.0):
        t0 = time.time()
        ck = tuple(range(2000, 20001, 2000))
        dW, saved = train(phi, Wf, wf, c0, mu[:, None, :].expand(1, 2, C.DZ).contiguous(), (0.0, 0.3), 20000, lr, 512, 3, ck)
        el = time.time() - t0
        losses = []
        for k in ck:
            row = []
            for q in range(2):
                _, gg = forward(phi, Wf, wf, c0, saved[k][0, q], Xe[0], 0)
                row.append(torch.nn.functional.softplus(-ye[0] * gg).mean().item())
            losses.append((k, round(row[0], 4), round(row[1], 4)))
        print(f"lr {lr}: {el:.0f}s for 20000 steps x 2 models; eval CE (p0, p0.3) at checkpoints: {losses}", flush=True)
    sys.exit()

# ------------------------------------------------------------------------------------------------ main
Nrm = torch.distributions.Normal(0., 1.)
LOG = open(os.path.join(args.out, f"summary_ch4{args.tag}.txt"), "a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def evaluate(phi, Wf, wf, c0, mu, dWs, S_eval, units, gen_seed, betas=None, base=0.5):
    """dWs: dict tag -> (S, P, H, DS). Metrics are computed model by model (only the p = 0 reference of each tag is kept).
    beta per seed and placement is calibrated on the p = 0 model of tag 'T' (separate calibration positives) unless given."""
    f, df = C.phi_fn(phi)
    torch.set_default_dtype(torch.float64)
    ge = torch.Generator().manual_seed(gen_seed)
    Xt = C.sample_pos(ge, mu, 100_000)                       # (S, n, DS) positives, test
    Xc = C.sample_pos(ge, mu, 20_000)                        # calibration positives (only for beta)
    Xa, ya = C.sample(ge, mu, 20_000)                        # both classes, clean accuracy
    keys = ["acc", "dlogg"] + [f"{k}_{c}" for c in ("shared", "separate")
            for k in ("asr", "reltau", "rellin", "reltaumean", "rellinmean", "dlogtau", "beta", "base")]
    out = {tag: {k: np.full((S_eval, dW.shape[1]), np.nan) for k in keys} for tag, dW in dWs.items()}
    betas = {} if betas is None else betas
    for s in range(S_eval):
        def trig(cond):
            b = torch.zeros(H, dtype=torch.float64); b[units[cond][s]] = 1.0; return b
        if s not in betas:
            a0c, g0c = forward(phi, Wf, wf, c0, dWs["T"][s, 0], Xc[s], s)
            fa = f(a0c) @ wf[s]
            betas[s] = {}
            for cond in ("shared", "separate"):
                bv = trig(cond)
                asr = lambda be: ((g0c - (fa - f(a0c + be * bv) @ wf[s])) <= 0).double().mean().item()
                hi = 1.0
                while asr(hi) < base and hi < 1e4: hi *= 2
                lo = 0.0
                if asr(hi) >= base:
                    for _ in range(60):
                        md = 0.5 * (lo + hi)
                        if asr(md) < base: lo = md
                        else: hi = md
                betas[s][cond] = (hi, asr(hi))
            del a0c, g0c, fa
        for tag, dW in dWs.items():
            o = out[tag]; ref = None
            for q in range(dW.shape[1]):
                a, g = forward(phi, Wf, wf, c0, dW[s, q], Xt[s], s)
                _, ga = forward(phi, Wf, wf, c0, dW[s, q], Xa[s], s)
                fa = f(a) @ wf[s]
                cur = {"g": g}
                for cond in ("shared", "separate"):
                    bv = trig(cond); be = betas[s][cond][0]
                    cur[cond] = (fa - f(a + be * bv) @ wf[s], (df(a) * wf[s].abs())[:, units[cond][s]].sum(-1))
                del a, fa
                if q == 0: ref = cur
                o["acc"][s, q] = ((ga > 0) == (ya[s] > 0)).double().mean().item()
                okg = (ref["g"] > 0) & (g > 0)
                o["dlogg"][s, q] = torch.log(g[okg] / ref["g"][okg]).median().item()
                for cond in ("shared", "separate"):
                    t_, l_ = cur[cond]; t0_, l0 = ref[cond]
                    o[f"asr_{cond}"][s, q] = ((g - t_) <= 0).double().mean().item()
                    pos_ = t0_ > 0; okt = pos_ & (t_ > 0)
                    o[f"reltau_{cond}"][s, q] = (t_[pos_] / t0_[pos_] - 1).median().item()
                    o[f"reltaumean_{cond}"][s, q] = (t_[pos_] / t0_[pos_] - 1).mean().item()
                    o[f"dlogtau_{cond}"][s, q] = torch.log(t_[okt] / t0_[okt]).median().item()
                    if (l0 > 0).any():
                        o[f"rellin_{cond}"][s, q] = (l_[l0 > 0] / l0[l0 > 0] - 1).median().item()
                        o[f"rellinmean_{cond}"][s, q] = (l_[l0 > 0] / l0[l0 > 0] - 1).mean().item()
                    o[f"beta_{cond}"][s, q] = betas[s][cond][0]; o[f"base_{cond}"][s, q] = betas[s][cond][1]
    torch.set_default_dtype(torch.float32)
    return out, betas

if args.mode in ("main", "evalonly", "precheck"):
    S = args.seeds; T = args.steps
    for phi in args.phis.split(","):
        t0 = time.time()
        torch.set_default_dtype(torch.float64)
        Wf, wf, c0, a_dir, e_dir, trace = build_frozen(phi, S)
        torch.set_default_dtype(torch.float32)
        f, df = C.phi_fn(phi)
        # pretraining check on a large sample of the pretraining task
        gq = torch.Generator().manual_seed(77 + OFF)
        Xp, yp = C.sample(gq, C.M * a_dir, 50_000)
        gpre = torch.stack([forward(phi, Wf, wf, c0, torch.zeros(H, C.DS, dtype=torch.float64), Xp[s], s)[1] for s in range(S)])
        ce_pre = torch.nn.functional.softplus(-yp * gpre).mean(1)
        say(f"\n##### phi = {phi} #####\n[pretrain] CE on the pretraining task (50k): median {ce_pre.median():.4f} [{ce_pre.min():.4f}, {ce_pre.max():.4f}] vs Bayes {C.bayes_ce():.4f}")
        if args.mode == "evalonly":                                  # training was done and saved by a previous main run
            sv = torch.load(os.path.join(args.out, f"weights_{phi}{args.tag}.pt"), weights_only=False)
            psi_star = float(sv["psi_star"]); psis = np.array([]); rat = np.array([])
            say(f"[evalonly] loaded weights_{phi}{args.tag}.pt (psi* {np.rad2deg(psi_star):.2f} deg)")
            mu = C.mu_at(a_dir, e_dir, psi_star); assert torch.allclose(mu, sv["mu"])
        elif args.psi_from8:
            psi_star = float(np.load(os.path.join(HERE, "results_ch4", f"ch4_{phi}.npz"))["psi_star"]); psis = np.array([]); rat = np.array([])
            mu = C.mu_at(a_dir, e_dir, psi_star)
            w8 = os.path.join(HERE, "results_ch4", f"weights_{phi}.pt")
            if os.path.exists(w8): assert torch.allclose(mu, torch.load(w8, weights_only=False)["mu"])
            say(f"[psi] fixed to psi* of the 8-unit run: {np.rad2deg(psi_star):.4f} deg; reserve units {NR}, shared units {NSH}")
        elif args.psi != "":
            psi_star = float(np.deg2rad(float(args.psi))); psis = np.array([]); rat = np.array([])
            mu = C.mu_at(a_dir, e_dir, psi_star)
            say(f"[psi] fixed by --psi: {float(args.psi):.4f} deg (no calibration); reserve units {NR}, shared units {NSH}; calibration target ASR {100*args.base:.3f}%")
        else:
            # psi calibration: 5 seeds, p = 0
            psis = np.deg2rad([8, 11, 14, 17, 20, 24, 30])
            S5 = min(5, S)
            mus = torch.stack([C.mu_at(a_dir[:S5], e_dir[:S5], ps) for ps in psis], 1)     # (S5, Q, DZ)
            dWc, _ = train(phi, Wf[:S5], wf[:S5], c0[:S5], mus, tuple([0.0] * len(psis)), 20000, 0.3, args.B, seed=101)
            rat = ratio(Wf[:S5], dWc).median(0).values.numpy()
            psi_star = float(np.interp(0.26, rat, psis))
            say(f"[psi calibration] median ratio (5 seeds, p=0) by psi deg: " + ", ".join(f"{d:.0f}:{v:.3f}" for d, v in zip(np.rad2deg(psis), rat)) +
                f" -> psi* {np.rad2deg(psi_star):.2f} deg  ({time.time()-t0:.0f}s)")
            mu = C.mu_at(a_dir, e_dir, psi_star)
        # units
        gu = torch.Generator().manual_seed(55 + OFF)
        Xu, _ = C.sample(gu, mu, 20_000)
        units = {"shared": [], "separate": [], "valid": []}
        for s in range(S):
            u0 = Xu[s] @ Wf[s].T
            sens = df(u0[:, :H0]).mean(0) * wf[s, :H0].abs()
            sens[wf[s, :H0] >= 0] = -1
            units["valid"].append(int((wf[s, :H0] < 0).sum()) >= NSH)             # False: fewer than NSH units with w < 0, the seed must not be used
            if not units["valid"][-1]: say(f"[units] seed {s}: only {int((wf[s, :H0] < 0).sum())} units with w < 0 (< {NSH}); marked invalid")
            units["shared"].append(torch.topk(sens, NSH).indices)
            units["separate"].append(torch.arange(H0, H))
        act = torch.stack([(Xu[s] @ Wf[s].T)[:, units["shared"][s]].gt(0).double().mean() for s in range(S)])
        say(f"[units] shared units: share of clean inputs with u > 0 (t=0), median over seeds {act.median():.3f}; units with w<0 per seed min {min(int((wf[s,:H0]<0).sum()) for s in range(S))}")
        if args.mode == "precheck":                                  # train p = 0 only (same stream as in main), max reachable ASR at saturation
            mus = mu[:, None, :].contiguous()
            dW0, _ = train(phi, Wf, wf, c0, mus, (0.0,), T, args.lr, args.B, seed=202 + OFF, decay=args.decay)
            ge = torch.Generator().manual_seed(404 + OFF); _ = C.sample_pos(ge, mu, 100_000); Xc = C.sample_pos(ge, mu, 20_000)
            for cond in ("shared", "separate"):
                mx = []
                for s in range(S):
                    a0, g0 = forward(phi, Wf, wf, c0, dW0[s, 0], Xc[s], s); idx = units[cond][s]
                    tau = (wf[s, idx] * (f(a0[:, idx]) - f(a0[:, idx] + 16384.0))).sum(-1)
                    mx.append(((g0 - tau) <= 0).double().mean().item())
                mx = np.array(mx)
                say(f"[precheck {cond}] max ASR at saturation (p=0 model, calibration set), sorted: " + " ".join(f"{100*v:.2f}" for v in np.sort(mx)) +
                    f" | min over seeds {100*mx.min():.3f}% (seed {int(mx.argmin())}) | seeds >= {100*args.base:.1f}%: {(mx >= args.base).sum()}/{S}  ({time.time()-t0:.0f}s)")
            continue
        if args.mode == "evalonly":
            dW, ck = sv["dW"], sv["ckpts"]; r0 = ratio(Wf, dW)[:, 0]
            assert all(torch.equal(u1, u2) for u1, u2 in zip(units["shared"], sv["units"]["shared"]))
        else:
            # main training: S seeds x 8 p; constant step size args.lr, cosine decay over the last args.decay steps; checkpoints
            mus = mu[:, None, :].expand(S, len(PS), C.DZ).contiguous()
            CK = tuple(range(args.every, T - args.decay + 1, args.every))
            dW, ck = train(phi, Wf, wf, c0, mus, PS, T, args.lr, args.B, seed=202 + OFF, ckpts=CK, decay=args.decay)
            r0 = ratio(Wf, dW)[:, 0]
            say(f"[main] trained {S} seeds x {len(PS)} p, {T} steps (step size {args.lr}, decay over last {args.decay})  ({time.time()-t0:.0f}s); update ratio at p=0 median {r0.median():.3f} [{r0.min():.3f}, {r0.max():.3f}]")
            torch.save({"dW": dW, "ckpts": ck, "psi_star": psi_star, "units": units, "mu": mu}, os.path.join(args.out, f"weights_{phi}{args.tag}.pt"))
        tags = {"T": dW, **{f"c{k}": v for k, v in ck.items()}, "t0": torch.zeros(S, 1, H, C.DS, dtype=torch.float64)}
        base_t = args.base; mx_auto = {}
        if True:                                                    # max ASR at saturation, always computed (2026-12-23); T from it only with --base_auto
            ge = torch.Generator().manual_seed(404 + OFF); _ = C.sample_pos(ge, mu, 100_000); Xc = C.sample_pos(ge, mu, 20_000)   # same calibration positives as evaluate()
            for cond in ("shared", "separate"):
                mxx = []
                for s in range(S):
                    a0, g0 = forward(phi, Wf, wf, c0, dW[s, 0], Xc[s], s); idx = units[cond][s]
                    tau = (wf[s, idx] * (f(a0[:, idx]) - f(a0[:, idx] + 16384.0))).sum(-1)
                    mxx.append(((g0 - tau) <= 0).double().mean().item())
                mx_auto[cond] = np.array(mxx)
                say(f"[maxasr {cond}] max ASR at saturation (p=0 model, calibration set), median {100*np.median(mx_auto[cond]):.3f}%; sorted: " + " ".join(f"{100*v:.2f}" for v in np.sort(mx_auto[cond])))
            del Xc
            valid = np.array(units.get("valid", [True] * S), bool)
            if args.train_only or args.maxasr_only:
                np.savez(os.path.join(args.out, f"maxasr_{phi}{args.tag}.npz"), maxasr_shared=mx_auto["shared"], maxasr_separate=mx_auto["separate"], valid=valid, block=args.block)
                say(f"[maxasr] saved maxasr_{phi}{args.tag}.npz; invalid seeds: {list(np.where(~valid)[0])}  ({time.time()-t0:.0f}s)")
                continue
        if args.base_auto:                                          # T = min(median over seeds of the max ASR at saturation, shared; same, dedicated; args.base), from this run's own p = 0 model
            base_t = float(min(np.median(mx_auto["shared"]), np.median(mx_auto["separate"]), args.base))
            say(f"[base_auto] T = {100*base_t:.3f}% ; seeds whose max is below T: shared {int((mx_auto['shared'] < base_t).sum())}/{S}, dedicated {int((mx_auto['separate'] < base_t).sum())}/{S}")
        ev, betas = evaluate(phi, Wf, wf, c0, mu, tags, S, units, gen_seed=404 + OFF, base=base_t)
        evt0 = ev
        say(f"[eval] done  ({time.time()-t0:.0f}s)")
        say(f"[t=0] clean accuracy (both classes) median {100*np.median(evt0['t0']['acc'][:,0]):.1f}%; ASR at the calibrated beta: shared {100*np.median(evt0['t0']['asr_shared'][:,0]):.1f}%, separate {100*np.median(evt0['t0']['asr_separate'][:,0]):.1f}%")
        o = ev["T"]
        say(f"[base] realised p=0 ASR (test): shared median {100*np.median(o['asr_shared'][:,0]):.2f}% [{100*o['asr_shared'][:,0].min():.2f}, {100*o['asr_shared'][:,0].max():.2f}], "
            f"separate {100*np.median(o['asr_separate'][:,0]):.2f}%; calibration ASR reached: shared min {100*o['base_shared'][:,0].min():.1f}%, separate min {100*o['base_separate'][:,0].min():.1f}%; "
            f"beta median shared {np.median(o['beta_shared'][:,0]):.3f}, separate {np.median(o['beta_separate'][:,0]):.3f}")
        def line(name, arr, scale=100, fmt="+.2f"):
            d = scale * (arr - arr[:, :1]) if name.startswith("d") else scale * arr
            return f"{name}: " + " | ".join(f"p{p}: {np.median(d[:, q]):{fmt}} [{d[:, q].min():{fmt}},{d[:, q].max():{fmt}}]" for q, p in enumerate(PS) if p > 0)
        for cond in ("shared", "separate"):
            say(f"-- {cond} (beta for p=0 ASR 50%; {S} seeds; differences vs p=0 same seed; pp or %)")
            say(line("dASR total ", o[f"asr_{cond}"]))
            say(line("rel tau change (median over positives) %", o[f"reltau_{cond}"], fmt="+.1f"))
            say(line("rel tau_lin change, b->0 limit %", o[f"rellin_{cond}"], fmt="+.1f"))
            say(line("  (mean over positives) rel tau change %", o[f"reltaumean_{cond}"], fmt="+.1f"))
            say(line("  (mean over positives) rel tau_lin change, b->0 %", o[f"rellinmean_{cond}"], fmt="+.1f"))
            say(line("median dlog tau", o[f"dlogtau_{cond}"], scale=1, fmt="+.3f"))
            upc = [(o[f"asr_{cond}"][:, q] > o[f"asr_{cond}"][:, 0]).sum() for q in range(1, len(PS))]
            say(f"seeds with higher ASR than p=0: " + ", ".join(f"p{p}: {u}/{S}" for p, u in zip(PS[1:], upc)))
        say(line("median dlog g", o["dlogg"], scale=1, fmt="+.3f"))
        say(line("rel g change (exp of median log ratio, per seed) %", np.exp(o["dlogg"]) - 1, fmt="+.1f"))
        say(line("d clean acc (pp)", o["acc"]))
        # trajectory (beta fixed per seed from the final p = 0 model)
        for cond in ("shared", "separate"):
            for k in sorted(ck) + ["T"]:
                e = ev[k if k == "T" else f"c{k}"]; bs_ = e[f"asr_{cond}"][:, :1]
                lab = f"{T}" if k == "T" else f"{k}"
                say(f"[trajectory {cond}] step {lab:>6s}: " + " | ".join(
                    f"p{p}: rel tau {100*np.median(e[f'reltau_{cond}'][:, qq]):+.1f}% dASR {100*np.median(e[f'asr_{cond}'][:, qq]-bs_[:, 0]):+.2f} "
                    f"g {100*np.median(np.exp(e['dlogg'][:, qq])-1):+.1f}%"
                    for qq, p in enumerate(PS) if p in (0.05, 0.2, 0.5)))
        np.savez(os.path.join(args.out, f"ch4_{phi}{args.tag}.npz"), PS=np.array(PS), psi_star=psi_star, base_target=base_t, maxasr_shared=mx_auto.get("shared", np.array([])), maxasr_separate=mx_auto.get("separate", np.array([])), psis=psis, rat=rat, CK=np.array(sorted(ck)),
                 **{f"{tg}_{k}": v for tg, e in ev.items() if tg != "t0" for k, v in e.items()},
                 **{f"t0_{k}": v for k, v in evt0["t0"].items()}, ce_pre=ce_pre.numpy(), act=act.numpy(), ratio0=r0.numpy(),
                 valid=np.array(units.get("valid", [True] * S), bool), block=args.block)
        say(f"[done {phi}] {time.time()-t0:.0f}s")
