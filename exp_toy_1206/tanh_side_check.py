#!/usr/bin/env python3
"""Ch 4 tanh, shared trigger units: which side does dropout push each of the 8 trigger units' pre-activation a_i to,
and does that explain the sign of the seed's tau change (p = 0.2 vs p = 0)?  No retraining: uses the saved weights
(results_ch4/weights_tanh.pt), the beta saved in results_ch4/ch4_tanh.npz, and the same test positives as evaluate()
(generator seed 404, first 100,000 positives per seed).

For the shared placement only the 8 trigger units carry b = beta, all with w_i < 0, so exactly
    tau(x) = sum_i |w_i| [tanh(a_i(x) + beta) - tanh(a_i(x))].
When beta is the saturation value (16384, used where 50% ASR is unreachable), tanh(a_i + beta) = 1 and
    tau(x) = sum_i |w_i| [1 - tanh(a_i(x))]:
a unit pushed toward the negative saturation raises tau, one pushed toward the positive saturation lowers it.
Usage: python3 tanh_side_check.py [p]   (default p = 0.2)"""
import sys, numpy as np, torch
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, HERE)
PT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
phi = "tanh"; sys.argv = ["ch4.py", "lib"]
exec(open(_os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0])
torch.set_default_dtype(torch.float64)
Wf, wf, c0, a_dir, e_dir, _ = build_frozen(phi, 20)
sv = torch.load(f"{HERE}/results_ch4/weights_{phi}.pt", weights_only=False)
dW, mu, units = sv["dW"], sv["mu"], sv["units"]
npz = np.load(f"{HERE}/results_ch4/ch4_{phi}.npz")
q = list(npz["PS"]).index(PT)
ge = torch.Generator().manual_seed(404)
Xt = C.sample_pos(ge, mu, 100_000)                       # same test positives as evaluate()
rows = []
for s in range(20):
    sh = units["shared"][s]; be = float(npz["T_beta_shared"][s, 0]); aw = wf[s, sh].abs()
    assert (wf[s, sh] < 0).all()
    A = {}
    for k, qq in (("p0", 0), ("p", q)):
        a = (Xt[s] @ Wf[s].T + Xt[s] @ dW[s, qq].T)[:, sh]                     # (n, 8)
        c = aw * (torch.tanh(a + be) - torch.tanh(a))                          # per-unit tau contribution
        A[k] = dict(a=a, c=c, tau=c.sum(-1))
    t0, t1 = A["p0"]["tau"], A["p"]["tau"]; pos = t0 > 0
    reltau = (t1[pos] / t0[pos] - 1).median().item()
    assert abs(reltau - npz["T_reltau_shared"][s, q]) < 1e-9, (s, reltau, npz["T_reltau_shared"][s, q])
    da = A["p"]["a"].median(0).values - A["p0"]["a"].median(0).values             # per unit, shift of median a
    dth = (torch.tanh(A["p"]["a"]) - torch.tanh(A["p0"]["a"])).mean(0)           # per unit, shift of mean tanh(a)
    sat0 = (torch.tanh(A["p0"]["a"]).abs() > 0.9).double().mean(0)              # share of inputs in saturation
    sat1 = (torch.tanh(A["p"]["a"]).abs() > 0.9).double().mean(0)
    satp = [(torch.tanh(A[k]["a"]) > 0.9).double().mean().item() for k in ("p0", "p")]    # positive saturation
    satn = [(torch.tanh(A[k]["a"]) < -0.9).double().mean().item() for k in ("p0", "p")]   # negative saturation
    dc = (A["p"]["c"] - A["p0"]["c"]).mean(0)                                    # per unit, change of mean tau share
    rows.append(dict(s=s, beta=be, base=float(npz["T_base_shared"][s, 0]), reltau=reltau,
                     dasr=float(npz["T_asr_shared"][s, q] - npz["T_asr_shared"][s, 0]),
                     n_up=int((da > 0).sum()), n_dn=int((da < 0).sum()),
                     wdth=float((aw * dth).sum() / aw.sum()), dmeantau=float(dc.sum()), meantau0=float(t0.mean()),
                     sat0=float(sat0.mean()), sat1=float(sat1.mean()), satp0=satp[0], satp1=satp[1], satn0=satn[0], satn1=satn[1], dc=dc.numpy(), da=da.numpy()))
print(f"tanh, shared placement, p = {PT} vs p = 0, 20 seeds, 100,000 test positives per seed")
print("seed | beta      | base | tau rel. change (median) | units with median a up / down | |w|-weighted shift of mean tanh(a) | "
      "mean tau change (rel.) | share of inputs with |tanh a| > 0.9, p0 -> p")
for r in rows:
    print(f"{r['s']:4d} | {r['beta']:9.3f} | {100*r['base']:3.0f}% | {100*r['reltau']:+6.1f}% | {r['n_up']} / {r['n_dn']} | "
          f"{r['wdth']:+.4f} | {100*r['dmeantau']/r['meantau0']:+6.1f}% | {100*r['sat0']:4.1f}% -> {100*r['sat1']:4.1f}%")
sat = [r for r in rows if r["beta"] > 1e3]
agree = sum(np.sign(r["reltau"]) == -np.sign(r["wdth"]) for r in sat)
print(f"saturated-beta seeds: {len(sat)}; sign(tau change) == -sign(|w|-weighted shift of mean tanh a) in {agree}/{len(sat)}")
print(f"saturated-beta seeds: median units up/down per seed {np.median([r['n_up'] for r in sat]):.1f} / {np.median([r['n_dn'] for r in sat]):.1f}; "
      f"share of inputs in saturation (|tanh a| > 0.9) median {100*np.median([r['sat0'] for r in sat]):.1f}% -> {100*np.median([r['sat1'] for r in sat]):.1f}%")
print("saturated-beta seeds, share of inputs (8 units pooled): tanh a > 0.9 median "
      f"{100*np.median([r['satp0'] for r in sat]):.1f}% -> {100*np.median([r['satp1'] for r in sat]):.1f}%, tanh a < -0.9 median "
      f"{100*np.median([r['satn0'] for r in sat]):.1f}% -> {100*np.median([r['satn1'] for r in sat]):.1f}%; seeds where both rose: "
      f"{sum((r['satp1'] > r['satp0']) and (r['satn1'] > r['satn0']) for r in sat)}/{len(sat)}")
up = [r for r in sat if r['reltau'] > 0]; dn = [r for r in sat if r['reltau'] < 0]
for nm, g in (("tau up", up), ("tau down", dn)):
    print(f"  {nm} ({len(g)} seeds): gain in positive saturation median {100*np.median([r['satp1']-r['satp0'] for r in g]):+.1f} pp, "
          f"gain in negative saturation median {100*np.median([r['satn1']-r['satn0'] for r in g]):+.1f} pp")
np.savez(f"{HERE}/results_ch4/tanh_side_check_p{PT}.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
