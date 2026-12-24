#!/usr/bin/env python3
"""Seed selection and assembly for the Ch 4 runs with candidate blocks (2026-12-23).

Candidates are the pretrained models of blocks 0, 1, 2, ... (ch4.py --block K, 20 per block), taken in the order
(block 0, seed 0), ..., (block 0, seed 19), (block 1, seed 0), ...  A candidate is accepted only if, on its p = 0 final model
(calibration positives, trigger neurons pushed to b = 16384), both the shared and the dedicated max ASR reach T; candidates
marked invalid by ch4.py (fewer than --nshared units with w < 0) are rejected. Selection stops at --n accepted.
  --rule fixed : T = --base (relu, gelu: 0.5).
  --rule minded: T = the minimum of the dedicated max ASR over the accepted set (tanh). Processed in candidate order: a candidate c
                 is accepted iff shared_max(c) >= T' with T' = min(T so far, dedicated_max(c)) (its own dedicated max is >= T' by
                 definition). Adding a candidate can only lower T, so every earlier accepted seed still reaches the new T in both
                 groups; no accepted seed is ever dropped. The final T is the minimum dedicated max over the accepted set.
Usage:
  python3 ch4_select.py select   --phi tanh --tag _psi75u18 --blocks 0,1 --rule minded [--n 20] [--out results_ch4]
      reads maxasr_<phi><tag>_b<K>.npz (from ch4.py --train_only / --maxasr_only, or ch4_<phi><tag>_b<K>.npz), writes select_<phi><tag>.json
  python3 ch4_select.py assemble --phi tanh --tag _psi75u18 [--out results_ch4]
      reads select_<phi><tag>.json and ch4_<phi><tag>_b<K>.npz (ch4.py evalonly/main --block K --base T), keeps the accepted seeds in
      candidate order, writes ch4_<phi><tag>.npz (+ cand_block, cand_seed) and appends to summary_ch4<tag>.txt"""
import argparse, json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--phi", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--blocks", default="0"); ap.add_argument("--rule", choices=["fixed", "minded"], default="fixed"); ap.add_argument("--base", type=float, default=0.5)
ap.add_argument("--n", type=int, default=20); ap.add_argument("--out", default=os.path.join(HERE, "results_ch4"))
a = ap.parse_args(); R = a.out
def mx_file(k):
    for f in (f"maxasr_{a.phi}{a.tag}_b{k}.npz", f"ch4_{a.phi}{a.tag}_b{k}.npz"):
        if os.path.exists(os.path.join(R, f)): return np.load(os.path.join(R, f)), f
    raise SystemExit(f"block {k}: no maxasr_{a.phi}{a.tag}_b{k}.npz or ch4_{a.phi}{a.tag}_b{k}.npz in {R}")

if a.mode == "select":
    rows, acc, T = [], [], (a.base if a.rule == "fixed" else np.inf)
    for k in [int(x) for x in a.blocks.split(",")]:
        d, f = mx_file(k); valid = d["valid"] if "valid" in d.files else np.ones(len(d["maxasr_shared"]), bool)
        for s in range(len(d["maxasr_shared"])):
            sh, de = float(d["maxasr_shared"][s]), float(d["maxasr_separate"][s])
            if len(acc) >= a.n: rows.append((k, s, sh, de, "not needed")); continue
            if not valid[s]: rows.append((k, s, sh, de, "rejected: invalid (too few w < 0 units)")); continue
            Tc = T if a.rule == "fixed" else min(T, de)
            if sh >= Tc and de >= Tc:
                acc.append((k, s)); T = Tc; rows.append((k, s, sh, de, f"accepted (T now {100*T:.3f}%)"))
            else:
                rows.append((k, s, sh, de, f"rejected: max below T' {100*Tc:.3f}% ({'shared' if sh < Tc else 'dedicated'})"))
    print(f"{a.phi}{a.tag}: rule {a.rule}; candidates looked at {sum(r[4] != 'not needed' for r in rows)}; accepted {len(acc)}/{a.n}; T = {100*T:.3f}%")
    for k, s, sh, de, why in rows: print(f"  block {k} seed {s:2d}: max ASR shared {100*sh:6.2f}%  dedicated {100*de:6.2f}%  -> {why}")
    if len(acc) < a.n: print(f"NOT ENOUGH: {len(acc)} accepted; train the next block (ch4.py --block {max(int(x) for x in a.blocks.split(','))+1}) and select again")
    if a.rule == "minded" and acc:                                   # check: every accepted seed reaches the final T in both groups
        for k, s in acc:
            d, _ = mx_file(k); assert d["maxasr_shared"][s] >= T and d["maxasr_separate"][s] >= T
    json.dump({"phi": a.phi, "tag": a.tag, "rule": a.rule, "T": T, "accepted": acc, "complete": len(acc) >= a.n,
               "looked_at": [(k, s, why) for k, s, _, _, why in rows if why != "not needed"]}, open(os.path.join(R, f"select_{a.phi}{a.tag}.json"), "w"), indent=1)

elif a.mode == "assemble":
    sel = json.load(open(os.path.join(R, f"select_{a.phi}{a.tag}.json"))); assert sel["complete"], "selection is not complete"
    T = sel["T"]; acc = [tuple(x) for x in sel["accepted"]]
    D = {k: np.load(os.path.join(R, f"ch4_{a.phi}{a.tag}_b{k}.npz")) for k in sorted({k for k, _ in acc})}
    for k, d in D.items(): assert abs(float(d["base_target"]) - T) < 1e-12, f"block {k} was evaluated with T {float(d['base_target'])}, selection says {T}"
    d0 = D[acc[0][0]]; S0 = len(d0["maxasr_shared"]); out = {}
    for key in d0.files:
        v = d0[key]
        if v.ndim >= 1 and v.shape[0] == S0 and key not in ("PS", "CK"):
            out[key] = np.stack([D[k][key][s] for k, s in acc])
        else:
            for k, d in D.items(): assert np.array_equal(d[key], v) or key in ("block",), f"{key} differs between blocks"
            out[key] = v
    out["cand_block"] = np.array([k for k, _ in acc]); out["cand_seed"] = np.array([s for _, s in acc]); out["base_target"] = np.array(T)
    np.savez(os.path.join(R, f"ch4_{a.phi}{a.tag}.npz"), **out)
    PS = list(out["PS"]); S = len(acc); L = []
    say = lambda x: L.append(x)
    def line(name, arr, scale=100, fmt="+.2f"):
        d = scale * (arr - arr[:, :1]) if name.startswith("d") else scale * arr
        return f"{name}: " + " | ".join(f"p{p}: {np.median(d[:, q]):{fmt}} [{d[:, q].min():{fmt}},{d[:, q].max():{fmt}}]" for q, p in enumerate(PS) if p > 0)
    say(f"##### phi = {a.phi}, tag {a.tag}: {S} seeds assembled from candidate blocks; rule {sel['rule']}; T = {100*T:.3f}% #####")
    say("accepted (block, seed): " + " ".join(f"({k},{s})" for k, s in acc))
    say("rejected: " + "; ".join(f"({k},{s}) {why}" for k, s, why in sel["looked_at"] if not why.startswith("accepted")))
    say(f"max ASR at saturation of the accepted seeds: shared min {100*out['maxasr_shared'].min():.2f}%, dedicated min {100*out['maxasr_separate'].min():.2f}%")
    o = {k[2:]: v for k, v in out.items() if k.startswith("T_")}
    say(f"[base] realised p=0 ASR (test): shared median {100*np.median(o['asr_shared'][:,0]):.2f}% [{100*o['asr_shared'][:,0].min():.2f}, {100*o['asr_shared'][:,0].max():.2f}], "
        f"separate {100*np.median(o['asr_separate'][:,0]):.2f}%; calibration ASR reached: shared min {100*o['base_shared'][:,0].min():.2f}%, separate min {100*o['base_separate'][:,0].min():.2f}%")
    for cond in ("shared", "separate"):
        say(f"-- {cond} ({S} seeds; differences vs p=0 same seed; pp or %)")
        say(line("dASR total ", o[f"asr_{cond}"])); say(line("rel tau change (median over positives) %", o[f"reltau_{cond}"], fmt="+.1f"))
        say(line("rel tau_lin change, b->0 limit %", o[f"rellin_{cond}"], fmt="+.1f"))
        say("seeds with higher ASR than p=0: " + ", ".join(f"p{p}: {(o[f'asr_{cond}'][:, q] > o[f'asr_{cond}'][:, 0]).sum()}/{S}" for q, p in enumerate(PS) if p > 0))
    say(line("rel g change (exp of median log ratio, per seed) %", np.exp(o["dlogg"]) - 1, fmt="+.1f")); say(line("d clean acc (pp)", o["acc"]))
    for cond in ("shared", "separate"):
        for k in [int(c) for c in out["CK"]] + ["T"]:
            e = {kk[len(f'c{k}_') if k != 'T' else 2:]: v for kk, v in out.items() if kk.startswith(f"c{k}_" if k != "T" else "T_")}
            say(f"[trajectory {cond}] step {str(k):>6s}: " + " | ".join(f"p{p}: rel tau {100*np.median(e[f'reltau_{cond}'][:, q]):+.1f}% dASR {100*np.median(e[f'asr_{cond}'][:, q]-e[f'asr_{cond}'][:, 0]):+.2f} g {100*np.median(np.exp(e['dlogg'][:, q])-1):+.1f}%" for q, p in enumerate(PS) if p in (0.05, 0.2, 0.5)))
    open(os.path.join(R, f"summary_ch4{a.tag}.txt"), "a").write("\n".join(L) + "\n"); print("\n".join(L))   # appended per phi, as ch4.py does
