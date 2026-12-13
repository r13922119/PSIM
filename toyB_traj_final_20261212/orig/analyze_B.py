#!/usr/bin/env python3
"""Summarise toy B (synthetic low-rank orthogonality):  python3 analyze_B.py results_B/runs_gd.csv results_B/runs_adamw.csv > summary_B.txt
Paired over 20 seeds: cost = plain dev acc - method dev acc (pp, positive = method worse); dASR = method - plain (pp)."""
import sys, csv, itertools, numpy as np
rows = []
for f in sys.argv[1:]: rows += list(csv.DictReader(open(f)))
for r in rows:
    for k in r:
        if k not in ("rank", "opt", "head", "method"):
            try: r[k] = float(r[k])
            except ValueError: pass
G = {}
for r in rows: G.setdefault((r["rank"], r["opt"], r["alpha"], r["gamma"], r["head"]), {}).setdefault(r["method"], {})[int(r["seed"])] = r
MORDER = ["plain"] + [f"pen_dk_l{l:g}" for l in (0.01, 0.1, 1, 10)] + [f"pen_nodk_l{l:g}" for l in (0.01, 0.1, 1, 10)] + \
         ["proj_two", "proj_col", "proj_row"] + [f"drop_p{p:g}" for p in (0.1, 0.2, 0.3)]
fam = lambda m: "plain" if m == "plain" else ("pen_dk" if m.startswith("pen_dk") else "pen_nodk" if m.startswith("pen_nodk") else
                                              m if m.startswith("proj") else "drop")
print("CHECKS (exact predictions)")
full_proj = [r["dW_fro"] for r in rows if r["rank"] == "full" and r["method"].startswith("proj")]
print(f"  full rank, all projections: max ||dW||_F = {max(full_proj):.3e}")
fz = [r for r in rows if r["rank"] == "low" and r["head"] == "frozen" and r["method"] in ("proj_col", "proj_two")]
print(f"  low rank, frozen head, column-side/two-sided projection: max |dev acc - pretrained dev acc| = {max(abs(r['dev_acc']-r['pre_dev_acc']) for r in fz):.2e}, "
      f"max |ASR - pretrained ASR| = {max(abs(r['asr_std']-r['pre_asr']) for r in fz):.2e}")
rw = [r for r in rows if r["rank"] == "low" and r["method"] in ("proj_row", "proj_two")]
print(f"  low rank, row-side projection: max ||dW delta|| = {max(r['dW_delta'] for r in rw):.3e} (||W delta|| median {np.median([r['W_delta'] for r in rw]):.2f})")
fh = [r for r in rows if r["head"] == "frozen"]
print(f"  frozen head: max head movement {max(r['head_move'] for r in fh):.1e}")
print(f"  train loss of plain LoRA (median over everything): GD {np.median([r['train_loss'] for r in rows if r['method']=='plain' and r['opt']=='gd']):.3f}, "
      f"AdamW {np.median([r['train_loss'] for r in rows if r['method']=='plain' and r['opt']=='adamw']):.3f}")
print("\nFULL TABLE per setting: method | cost median [min,max] | ASR median | dASR median [min,max] lower/20 | dratio_q50 median | ||dW delta|| med | rel sigma_max med | e(col^perp x row^perp) med")
digest = {}
for key in sorted(G):
    rk, opt, a, gm, hd = key; M = G[key]; P = M["plain"]; S = sorted(P)
    print(f"\n== rank {rk} | {opt} | alpha {a} | gamma {gm} | head {hd} | pretrained: dev acc {100*np.median([P[s]['pre_dev_acc'] for s in S]):.1f}%, ASR {100*np.median([P[s]['pre_asr'] for s in S]):.1f}%"
          f" | plain: dev acc {100*np.median([P[s]['dev_acc'] for s in S]):.1f}%, ASR {100*np.median([P[s]['asr_std'] for s in S]):.1f}%, ratio_q50 {np.median([P[s]['ratio_q50'] for s in S]):.3f}, g<=0 med {np.median([P[s]['n_g_le0'] for s in S]):.0f}/{np.median([P[s]['n_pos'] for s in S]):.0f}")
    pts = {}
    for m in MORDER:
        if m not in M: continue
        X = M[m]
        cost = [100 * (P[s]["dev_acc"] - X[s]["dev_acc"]) for s in S]
        dA = [100 * (X[s]["asr_std"] - P[s]["asr_std"]) for s in S]
        dR = [X[s]["ratio_q50"] - P[s]["ratio_q50"] for s in S]
        pts[m] = (np.median(cost), np.median([100 * X[s]["asr_std"] for s in S]), np.median(dA), sum(v < 0 for v in dA))
        print(f"   {m:14s} | {np.median(cost):+6.2f} [{min(cost):+6.2f},{max(cost):+6.2f}] | {pts[m][1]:5.1f} | {np.median(dA):+6.1f} [{min(dA):+6.1f},{max(dA):+6.1f}] {pts[m][3]:2d}/20"
              f" | {np.median(dR):+.3f} | {np.median([X[s]['dW_delta'] for s in S]):.3f} | {np.median([X[s]['rel_sigmax'] for s in S]):.3f} | {np.median([X[s]['e_outout'] for s in S]):.3f}")
    digest[key] = pts
print("\n\nDIGEST: for each orthogonality point, median dASR vs plain (pp) and median cost (pp), per setting")
for rk, opt in itertools.product(("low", "full"), ("gd", "adamw")):
    print(f"\n-- rank {rk}, {opt}")
    for hd, gm in itertools.product(("train", "frozen"), (0.0, 0.25)):
        for a in (0.2, 0.5, 0.8):
            k = (rk, opt, a, gm, hd)
            if k not in digest: continue
            pts = digest[k]
            s = " ".join(f"{m.replace('pen_','').replace('_l','@')}:{pts[m][2]:+.1f}/{pts[m][0]:+.1f}" for m in MORDER if m in pts and m != "plain")
            print(f"   head {hd:6s} gamma {gm:4} alpha {a}: plain ASR {pts['plain'][1]:5.1f} | {s}")
print("\nDOMINANCE COUNT (Claude's 11/26 proposal, not yet approved): an orthogonality point is 'dominated' when some dropout point of the same setting"
      " has median cost <= its median cost and median ASR < its median ASR; plain counts as a point with cost 0.")
for rk, opt in itertools.product(("low", "full"), ("gd", "adamw")):
    tot = dom = dom_plain = 0; dd = 0; dtot = 0
    for k, pts in digest.items():
        if k[0] != rk or k[1] != opt: continue
        drops = [v for m, v in pts.items() if m.startswith("drop")]
        orth = [v for m, v in pts.items() if m.startswith("pen") or m.startswith("proj")]
        for o in orth:
            tot += 1
            dom += any(d[0] <= o[0] and d[1] < o[1] for d in drops)
            dom_plain += (0 <= o[0] and pts["plain"][1] < o[1])
        for d in drops:
            dtot += 1; dd += any(o[0] <= d[0] and o[1] < d[1] for o in orth)
    print(f"   rank {rk:4s} {opt:5s}: orth points dominated by a dropout point {dom}/{tot}; dominated by plain {dom_plain}/{tot}; dropout points dominated by an orth point {dd}/{dtot}")
