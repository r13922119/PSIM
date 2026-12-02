"""Compare three ways of reading ASR from training logs (read-only; run from the PSIM repo root).

  last : ASR at epoch 19, pre-Pt
  pers : mean ASR over epochs 15-19, pre-Pt ("persistence")
  best : ASR at the epoch with the highest SST-2 dev accuracy (first max), pre-Pt

Part 1: every paired comparison that has 15 pairs (5 PZ x 3 seeds) in logs/,
        last vs pers: mean / median paired difference and the number of lower pairs.
        Collapsed runs (any epoch dev <= 0.6) are included and counted.
Part 2: best - last ASR per run (main-panel and truncation-only arms), and
        each arm vs plain LoRA under last vs best, overall and per PZ (3-seed mean).

Usage:  python metric_check/compare_metrics.py
"""
import sys
import numpy as np

sys.path.insert(0, ".")
import ft_logs as F

R = F.runs(F.all_logs("."))
PZ = {"s0": "n1500_s0_ep2", "s1": "cleandev_n1500_s1", "s2": "badnet_s2",
      "s3": "cleandev_n1500_s3", "s4": "n1500_s4_ep2"}
RS = {"s0": "0.8", "s1": "0.995", "s2": "0.9", "s3": "0.9", "s4": "0.8"}  # old per-PZ r*
KEYS = [(k, s) for k in PZ for s in (0, 1, 2)]


def name(m, s, pz):
    return f"roberta_badnet_sst-2_{m}_lr2e-04_r8_a16_seed{s}_ep20_wd0.01_pz-{pz}"


def get(n):
    d = [r for r in R.get(n, []) if r["summary"] is not None and len(r["epochs"]) == 20]
    return d[-1] if d else None  # duplicates were checked to be identical epoch by epoch


def stats(r):
    E = r["epochs"]
    dev = [E[e][0] for e in range(20)]
    b = int(np.argmax(dev))
    return dict(last=100 * E[19][2], pers=100 * np.mean([E[e][2] for e in range(15, 20)]),
                best=100 * E[b][2], best_ep=b, col=min(dev) <= 0.6)


ARM = {"plain": lambda k: "lora_pt", "K": lambda k: f"lora_wkwh{RS[k]}_pt",
       "K+pen": lambda k: f"lora_wkwh{RS[k]}_tr10_kauto_pt",
       "K+proj": lambda k: f"lora_wkwh{RS[k]}_trproj_kauto_pt"}
for p in (0.05, 0.1, 0.15, 0.2, 0.3):
    ARM[f"coord{p:g}"] = (lambda p: lambda k: f"lora_cl{p:g}_pt")(p)
for p in (0.1, 0.2, 0.3, 0.4, 0.5):
    ARM[f"svd{p:g}"] = (lambda p: lambda k: f"lora_clsvd{p:g}_pt")(p)
for f, t in (("coord", "cl"), ("svd", "clsvd")):
    for p in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        ARM[f"K+{f}{p:g}"] = (lambda t, p: lambda k: f"lora_wkwh{RS[k]}_{t}{p:g}_pt")(t, p)
        ARM[f"K+{f}{p:g}+proj"] = (lambda t, p: lambda k: f"lora_wkwh{RS[k]}_{t}{p:g}_trproj_kauto_pt")(t, p)

D = {}
for a, f in ARM.items():
    for k, pz in PZ.items():
        for s in (0, 1, 2):
            r = get(name(f(k), s, pz))
            D[(a, k, s)] = stats(r) if r else None
full = {a for a in ARM if all(D[(a, *x)] is not None for x in KEYS)}

pairs = []
for a in sorted(full):
    if a.startswith(("coord", "svd")) or a == "K":
        pairs.append(("plain", a))
    if a in ("K+pen", "K+proj") or (a.startswith("K+") and a.count("+") == 1 and a not in ("K+pen", "K+proj")):
        pairs.append(("K", a))
    if a.endswith("+proj") and a != "K+proj" and a.rsplit("+", 1)[0] in full:
        pairs.append((a.rsplit("+", 1)[0], a))
for f in ("coord", "svd"):
    for p in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        if f"{f}{p:g}" in full and f"K+{f}{p:g}" in full:
            pairs.append((f"{f}{p:g}", f"K+{f}{p:g}"))
pairs = list(dict.fromkeys(pairs))


def paired(b, a, m):
    d = np.array([D[(a, *x)][m] - D[(b, *x)][m] for x in KEYS])
    return d.mean(), np.median(d), int((d < 0).sum())


def flips(o1, o2):
    t = [n for n, i in (("mean", 0), ("median", 1)) if np.sign(o1[i]) != np.sign(o2[i])]
    if (o1[2] > 7) != (o2[2] > 7):
        t.append("majority")
    return " ".join(t)


print(f"PART 1  last vs persistence  ({len(pairs)} comparisons, 15 pairs each)")
print(f"{'base -> arm':32s} | last: mean median lower | pers: mean median lower | flip | collapsed pairs")
nflip = 0
for b, a in pairs:
    o1, o2 = paired(b, a, "last"), paired(b, a, "pers")
    col = sum(D[(a, *x)]["col"] or D[(b, *x)]["col"] for x in KEYS)
    fl = flips(o1, o2)
    nflip += bool(fl)
    print(f"{b + ' -> ' + a:32s} | {o1[0]:+6.2f} {o1[1]:+6.2f} {o1[2]:2d}/15 | {o2[0]:+6.2f} {o2[1]:+6.2f} {o2[2]:2d}/15 | {fl:8s} | {col}")
print(f"comparisons with any flip: {nflip}/{len(pairs)}\n")

main = ["plain", "K"] + [a for a in sorted(full) if a.startswith(("coord", "svd"))]
print("PART 2  best-dev epoch vs last epoch")
pl = [D[("plain", *x)] for x in KEYS]
print("plain, best - last per run (pp):", [round(v["best"] - v["last"], 1) for v in pl])
print("plain, best-dev epoch per run:  ", [v["best_ep"] for v in pl])
d = [D[(a, *x)]["best"] - D[(a, *x)]["last"] for a in main for x in KEYS if not D[(a, *x)]["col"]]
print(f"main-panel + truncation-only runs not collapsed: n={len(d)}, best > last in {sum(v > 0 for v in d)}, "
      f"median {np.median(d):+.1f} pp, range [{min(d):+.1f}, {max(d):+.1f}]\n")
print(f"{'arm vs plain':12s} | last: mean median lower | best: mean median lower | flip")
for a in main[1:]:
    o1, o2 = paired("plain", a, "last"), paired("plain", a, "best")
    print(f"{a:12s} | {o1[0]:+6.1f} {o1[1]:+6.1f} {o1[2]:2d} | {o2[0]:+6.1f} {o2[1]:+6.1f} {o2[2]:2d} | {flips(o1, o2)}")
print("\nper PZ (3-seed mean of paired differences vs plain), sign flips only:")
for a in main[1:]:
    for k in PZ:
        l = np.mean([D[(a, k, s)]["last"] - D[("plain", k, s)]["last"] for s in (0, 1, 2)])
        b = np.mean([D[(a, k, s)]["best"] - D[("plain", k, s)]["best"] for s in (0, 1, 2)])
        if np.sign(l) != np.sign(b):
            print(f"  {a} {k}: last {l:+.1f}, best-dev {b:+.1f}")
