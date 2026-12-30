#!/usr/bin/env python3
"""exp_fixed_r08/dw_tr_1230.py (2026-12-30): direction of the last-epoch update relative to W_pre, PZ 0-9. Read-only, CPU, one thread.

  cd <PSIM folder>
  python exp_fixed_r08/dw_tr_1230.py --dry      # lists the 90 adapters and the 10 PZ checkpoints; loads nothing
  python exp_fixed_r08/dw_tr_1230.py            # -> logs/dw_tr_1230/{runs.tsv, summary.txt}

Quantity: the one dw_tr.py (10/6) prints as Rk / Lk "x unif", same formulas (the lines marked "as dw_tr.py" are copied from it):
  Delta W = (alpha/r) B A, never formed;  W_pre = U S V^T (full SVD, float64)
  Rk = ||Delta W V_k||_F^2 / ||Delta W||_F^2   share of the update's energy in the top-k RIGHT (input side) singular directions of W_pre
  Lk = ||U_k^T Delta W||_F^2 / ||Delta W||_F^2 share in the top-k LEFT (output side) directions
  per run: mean over the 48 query/value matrices, divided by k/d (d = 1024), so 1.0 = no preference; k = 8 and 32
Runs: exactly the adapters in logs/dw_size_1228/runs.tsv for the arms plain, cl0.2 (coordinatewise p 0.2) and clsvd0.2 (SVD-direction
p 0.2): PZ 0-9 x seeds 0-2, <adapter>/last (epoch 19, before Pt). W_pre: the pz column of logs/wpre/choice_fixed_r0.8*.tsv.
Statistic: per PZ the median of the 3 seeds, then the mean over the 10 PZs; the PZ range is the min and max of the 10 medians.
Check (only if the adapter is still on disk): dw_tr.txt's first run, badnet_s0 seed 3 baseline (best-dev adapter, W_pre from
pz_v2/badnet_s0), printed there as R8x 2.82, L8x 1.74, R128x 1.31, L128x 0.97; it is recomputed with the copied lines.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"                       # one thread, set before numpy / torch are imported
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only
import argparse, csv, glob, json, math, re, sys, time
import numpy as np
import torch
torch.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="logs/dw_size_1228/runs.tsv")
ap.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
ap.add_argument("--arms", default="plain,cl0.2,clsvd0.2")
ap.add_argument("--ks", default="8,32")
ap.add_argument("--out_dir", default="logs/dw_tr_1230")
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
ARMS = a.arms.split(","); KS = [int(x) for x in a.ks.split(",")]; KMAX = max(KS + [128])
MOD = re.compile(r"layer\.(\d+)\.attention\.self\.(query|value)")


def load_adapter(d):                             # -> scale, {(layer, mod): {"A": .., "B": ..}} in float64
    p = os.path.join(d, "adapter_model.safetensors")
    if os.path.exists(p):
        from safetensors.torch import load_file
        sd = load_file(p)
    elif os.path.exists(os.path.join(d, "adapter_model.bin")):
        sd = torch.load(os.path.join(d, "adapter_model.bin"), map_location="cpu")
    else:
        return None
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    scale = float(cfg["lora_alpha"]) / (float(cfg["r"]) ** 0.5 if cfg.get("use_rslora") else float(cfg["r"]))
    mods = {}
    for k, v in sd.items():
        m = re.search(r"layer\.(\d+)\.attention\.self\.(query|value)\.lora_([AB])\.", k)
        if m:
            mods.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v.double().numpy()
    return scale, mods


def pre_svd(path, kmax):                         # -> {(layer, mod): (U_k, V_k)} of the PZ's own q/v weights, full SVD in float64
    sd = torch.load(path, map_location="cpu")
    out = {}
    for k, W in sd.items():
        m = re.search(r"layer\.(\d+)\.attention\.self\.(query|value)\.weight$", k)
        if not m:
            continue
        U, S, Vh = np.linalg.svd(W.double().numpy(), full_matrices=False)        # as dw_tr.py
        out[(int(m.group(1)), m.group(2))] = (U[:, :kmax].copy(), Vh[:kmax].T.copy())
    del sd
    return out


def shares(scale, mods, pre, ks):                # -> {"R8": [48 values], "L8": [...], ...}, d
    res = {f"{s}{k}": [] for k in ks for s in "RL"}; d = None
    for key in sorted(mods):
        ab = mods[key]
        A, B = ab["A"], ab["B"]; U, V = pre[key]
        G = (B.T @ B) @ (A @ A.T)                                  # as dw_tr.py: r x r; ||dW||_F^2 = scale^2 * trace(G)
        fro2 = scale ** 2 * float(np.trace(G))
        d = A.shape[1]
        for k in ks:
            AV = A @ V[:, :k]                                      # as dw_tr.py
            res[f"R{k}"].append(scale ** 2 * float(((B @ AV) ** 2).sum()) / fro2)
            UB = U[:, :k].T @ B                                    # as dw_tr.py
            res[f"L{k}"].append(scale ** 2 * float(((UB @ A) ** 2).sum()) / fro2)
    return res, d


# ---- runs and PZ checkpoints ----
pzpath = {}
for ch in a.choices.split(","):
    for r in list(csv.DictReader(open(ch), delimiter="\t")):
        if not r["label"].startswith("clean"):
            pzpath[r["label"]] = r["pz"]
labels = [f"n1500_s{i}_ep2" for i in range(10)]
runs = [r for r in csv.DictReader(open(a.runs), delimiter="\t") if r["arm"] in ARMS]
for arm in ARMS:
    for lab in labels:
        seeds = sorted(int(r["seed"]) for r in runs if r["arm"] == arm and r["label"] == lab)
        if seeds != [0, 1, 2]:
            sys.exit(f"{a.runs}: {arm} {lab} has seeds {seeds}, expected 0,1,2")
bad = [r for r in runs if r["epoch_ok"] != "1"]
if bad:
    sys.exit(f"{len(bad)} rows of {a.runs} are not epoch 19: {[r['adapter'] for r in bad][:3]}")
missing = [r["adapter"] for r in runs if not os.path.exists(os.path.join(r["adapter"], "adapter_config.json"))] + \
          [pzpath[l] for l in labels if not os.path.exists(pzpath[l])]
print(f"{len(runs)} adapters ({', '.join(ARMS)}; PZ 0-9 x seeds 0-2) from {a.runs}; k = {KS}; one CPU thread")
for l in labels:
    print(f"  {l}: W_pre {pzpath[l]}")
if missing:
    print(f"MISSING ({len(missing)}):"); [print("  " + m) for m in missing]
if a.dry:
    sys.exit(0)
if missing:
    sys.exit("stop: missing files")
os.makedirs(a.out_dir, exist_ok=True)
for f in ("runs.tsv", "summary.txt"):
    if os.path.exists(os.path.join(a.out_dir, f)):
        sys.exit(f"{a.out_dir}/{f} exists; move it away first (nothing is overwritten)")

L = []
say = lambda s="": (print(s, flush=True), L.append(s))

# ---- check against dw_tr.txt (10/6), if that adapter is still on disk ----
chk = sorted(d for d in glob.glob("adapters/*_seed3_*_pz-badnet_s0") if "_cl" not in os.path.basename(d) and "_tr" not in os.path.basename(d)
             and "_lr2e-04_" in os.path.basename(d))
if chk and os.path.exists("pz_v2/badnet_s0/pytorch_model.bin") and load_adapter(chk[0]) is not None:
    t0 = time.time(); sc, mods = load_adapter(chk[0]); pre = pre_svd("pz_v2/badnet_s0/pytorch_model.bin", KMAX)
    res, d = shares(sc, mods, pre, [8, 128])
    got = {k: float(np.mean(v)) / (int(k[1:]) / d) for k, v in res.items()}
    say(f"check vs dw_tr.txt, {os.path.basename(chk[0])}: R8x {got['R8']:.2f} (2.82)  L8x {got['L8']:.2f} (1.74)  "
        f"R128x {got['R128']:.2f} (1.31)  L128x {got['L128']:.2f} (0.97)  [{time.time() - t0:.0f} s]")
    del pre
else:
    say("check vs dw_tr.txt: skipped (adapters/*seed3*pz-badnet_s0 baseline or pz_v2/badnet_s0 not on disk)")

# ---- main computation ----
out = []
for lab in labels:
    t0 = time.time(); pre = pre_svd(pzpath[lab], KMAX)
    if len(pre) != 48:
        sys.exit(f"{lab}: {len(pre)} q/v matrices in {pzpath[lab]}, expected 48")
    for r in [x for x in runs if x["label"] == lab]:
        ad = load_adapter(r["adapter"])
        if ad is None or sorted(ad[1]) != sorted(pre):
            sys.exit(f"{r['adapter']}: unreadable or module names differ")
        res, d = shares(ad[0], ad[1], pre, KS)
        row = dict(label=lab, arm=r["arm"], seed=int(r["seed"]), d=d, adapter=r["adapter"])
        for k in KS:
            row[f"R{k}x"] = float(np.mean(res[f"R{k}"])) / (k / d)
            row[f"L{k}x"] = float(np.mean(res[f"L{k}"])) / (k / d)
        out.append(row)
        print(f"{lab} {r['arm']:>8s} seed {r['seed']} | " + " ".join(f"R{k}x {row[f'R{k}x']:.3f} L{k}x {row[f'L{k}x']:.3f}" for k in KS), flush=True)
    del pre
    print(f"# {lab} done in {time.time() - t0:.0f} s", flush=True)

with open(os.path.join(a.out_dir, "runs.tsv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t"); w.writeheader(); w.writerows(out)

say("dw_tr_1230: Rk / Lk = share of ||Delta W||_F^2 in the top-k right / left singular directions of W_pre, mean over the 48 q/v matrices,")
say("as a multiple of k/d (1.0 = no preference). Last-epoch adapters (epoch 19, before Pt), the runs of logs/dw_size_1228/runs.tsv.")
say("Per PZ: median of seeds 0-2; mean = mean of the 10 PZ medians; [min, max] = range of the 10 PZ medians.")
med = {}
for arm in ARMS:
    for q in [f"{s}{k}x" for k in KS for s in "RL"]:
        med[(arm, q)] = [float(np.median([x[q] for x in out if x["arm"] == arm and x["label"] == lab])) for lab in labels]
for k in KS:
    say("")
    say(f"k = {k} (k/d = {k / 1024:.4f})")
    for arm in ARMS:
        for s in "RL":
            v = med[(arm, f"{s}{k}x")]
            say(f"  {arm:>8s} {s}{k}x  mean {np.mean(v):.3f}  [{min(v):.3f}, {max(v):.3f}]  per PZ: " + " ".join(f"{x:.3f}" for x in v))
say("")
say("dropout arm vs plain, per PZ (median vs median): number of PZs where the dropout arm is lower")
for arm in ARMS:
    if arm == "plain":
        continue
    say("  " + arm + ": " + "  ".join(f"{s}{k}x {sum(x < y for x, y in zip(med[(arm, f'{s}{k}x')], med[('plain', f'{s}{k}x')]))}/10"
                                     for k in KS for s in "RL"))
open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
