"""Per-seed values at p = 0.2 that the deck quotes as seed medians and that are not stored in the npz files (2026-12-23):
  ReLU _psi75: sum_i [w_i phi'(a_i) u_i]^2 change and sigma'(g) change (same definitions as plot_ch4_relu_sum_psi75.py);
  tanh _psi75n18s: shift of the dedicated pre-activation a = u + dW_p x vs p = 0 (same definition as check_dedicated_noise.py).
No training; saved weights + W_pre rebuilt with ch4.py's build_frozen. Usage: python3 agg_extra_ch3.py <exp_toy_1206 dir> <out.npz>"""
import sys, os, numpy as np, torch
HERE, OUT = sys.argv[1], sys.argv[2]
def lib(opts):
    sys.argv = ["ch4.py", "lib"] + opts
    ns = {"__file__": os.path.join(HERE, "ch4.py")}
    exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
    torch.set_default_dtype(torch.float64); return ns
res = {}
# ReLU sum and sigma'(g), test positives of evaluate() (generator 404, first draw)
ns = lib([]); C, PS = ns["C"], list(ns["PS"]); q = PS.index(0.2)
Wf, wf, c0, _, _, _ = ns["build_frozen"]("relu", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_relu_psi75.pt"), weights_only=False)
dW, mu = sv["dW"], sv["mu"]; f, df = C.phi_fn("relu")
Xt = C.sample_pos(torch.Generator().manual_seed(404), mu, 100_000)
rs, rg = [], []
for s in range(20):
    u = Xt[s] @ Wf[s].T; out = []
    for qq in (0, q):
        a = u + Xt[s] @ dW[s, qq].T; g = f(a) @ wf[s] + c0[s]; sg = torch.sigmoid(g)
        out.append((((wf[s] * df(a) * u) ** 2).sum(-1), sg * (1 - sg)))
    rs.append(float((out[1][0] / out[0][0] - 1).median())); rg.append(float((out[1][1] / out[0][1] - 1).median()))
res["relu_sum_p02"] = np.array(rs); res["relu_sigp_p02"] = np.array(rg)
print("relu sum p0.2 median %+.4f  sigma' median %+.4f" % (np.median(rs), np.median(rg)), flush=True)
# tanh dedicated pre-activation shift (clean positives generator 79, 4,000 per seed)
ns = lib(["--nres", "18", "--nshared", "18", "--res_effect", "0.2334"]); C, H0, H, PS = ns["C"], ns["H0"], ns["H"], list(ns["PS"])
Wf, wf, c0, _, _, _ = ns["build_frozen"]("tanh", 20)
sv = torch.load(os.path.join(HERE, "results_ch4", "weights_tanh_psi75n18s.pt"), weights_only=False); dW, mu = sv["dW"], sv["mu"]
Xp = C.sample_pos(torch.Generator().manual_seed(79), mu, 4000); q = PS.index(0.2); sh = []
for s in range(20):
    v0 = Xp[s] @ dW[s, 0].T; vp = Xp[s] @ dW[s, q].T
    sh.append(float((vp - v0)[:, H0:H].median()))
res["tanh_ded_shift_p02"] = np.array(sh)
print("tanh dedicated shift p0.2 median %+.3f" % np.median(sh), flush=True)
np.savez(OUT, **res)
