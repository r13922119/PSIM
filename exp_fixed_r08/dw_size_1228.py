#!/usr/bin/env python3
"""exp_fixed_r08/dw_size_1228.py (2026-12-28): update size at the last epoch, PZ 0-9. Read-only, CPU, no training, no forward pass.

  cd <PSIM folder>
  python exp_fixed_r08/dw_size_1228.py            # -> logs/dw_size_1228/{runs.tsv, summary.txt}

Same definition and the same functions as dw_last.py (11/13) and dw_plain_wk.py (12/21), copied unchanged:
  rel48 = mean over the 48 query/value modules of sigma_max(Delta W) / sigma_max(W)
  Delta W = (alpha/r) B A from <adapter>/last/ (epoch 19, before Pt); sigma_max(B A) exactly via the r x r core.
Two families, each with its own denominator W:
  W_pre   (W = the PZ's own q/v weight):           plain, cl0.2 (coordinatewise p 0.2), clsvd0.2 (SVD-direction p 0.2)
           adapters searched in adapters/ only, as dw_last.py
  W_pre,K (W = the PZ's whiten eta 0.8 W_pre,K):  plain@K (the plain adapters again), K (truncation only),
           K+proj (truncation + exact projection), K+pen (truncation + penalty lambda 10)
           adapters searched in adapters/, then obs_r08/adapters/, as dw_plain_wk.py
PZs: logs/wpre/choice_fixed_r0.8.tsv (PZ 0-4) and logs/wpre/choice_fixed_r0.8_new.tsv (PZ 5-9); seeds 0-2.
Statistic: per PZ the median of the 3 seeds, then the mean over PZs (PZ 0-4, PZ 5-9, PZ 0-9). A PZ enters an arm's mean only with
all 3 seeds; missing adapters are listed, nothing is retrained.
Checks printed:
  epoch   last/meta.json must say epoch_saved = 19
  deck    PZ 0-4 means of plain / cl0.2 / clsvd0.2 against the deck's 0.260 / 0.228 / 0.237 (dw_last.txt, 3-seed medians), and the
          per-PZ values of the W_pre,K family against the deck's chapter-4 orthogonality table
  obs     where the run also has an obs record (obs_r08/<name>/epochs.csv, epoch 19), its mean_rel (the same ratio, measured during
          training) next to ours; the largest |difference| is printed
"""
import argparse, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import ft_logs as F

ap = argparse.ArgumentParser()
ap.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--out_dir", default="logs/dw_size_1228")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--dry", action="store_true", help="list which adapters would be read and which are missing; load nothing")
a = ap.parse_args()
torch.set_num_threads(a.threads)
SEEDS = [int(x) for x in a.seeds.split(",")]
LAYER = re.compile(r"layer\.(\d+)\.")
ROOTS = {"W_pre": ["adapters"], "W_pre,K": ["adapters", "obs_r08/adapters"]}
ARMS = [("plain", "W_pre", {}), ("cl0.2", "W_pre", {"p": 0.2, "form": "coord"}), ("clsvd0.2", "W_pre", {"p": 0.2, "form": "svd"}),
        ("plain@K", "W_pre,K", {}), ("K", "W_pre,K", {"wtag": "wh0.8"}), ("K+proj", "W_pre,K", {"wtag": "wh0.8", "tr": True, "trmode": "proj"}),
        ("K+pen", "W_pre,K", {"wtag": "wh0.8", "tr": True})]
DECK_W = {"plain": 0.260, "cl0.2": 0.228, "clsvd0.2": 0.237}                       # chapter 4, update-size page (PZ 0-4 mean)
DECK_K = {"plain@K": [0.328, 0.319, 0.333, 0.322, 0.325], "K": [0.369, 0.347, 0.371, 0.355, 0.365],   # chapter 4, orthogonality table
          "K+proj": [0.340, 0.323, 0.364, 0.340, 0.352], "K+pen": [0.191, 0.187, 0.200, 0.194, 0.202]}


# ---- copied unchanged from dw_last.py / dw_plain_wk.py ----
def load_adapter(d):
    p = os.path.join(d, "adapter_model.safetensors")
    if os.path.exists(p):
        from safetensors.torch import load_file
        sd = load_file(p)
    elif os.path.exists(os.path.join(d, "adapter_model.bin")):
        sd = torch.load(os.path.join(d, "adapter_model.bin"), map_location="cpu")
    else:
        return None
    out = {}
    for k, v in sd.items():
        m = re.search(r"(roberta\.encoder\.layer\.\d+\.attention\.self\.(?:query|value))\.lora_([AB])\.", k)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = v.double()
    return out


def scale_of(d):
    cfg = json.load(open(os.path.join(d, "adapter_config.json")))
    if cfg.get("use_rslora"):
        return float(cfg["lora_alpha"]) / float(cfg["r"]) ** 0.5
    return float(cfg["lora_alpha"]) / float(cfg["r"])


def smax_BA(B, A):
    _, RB = torch.linalg.qr(B)
    _, RA = torch.linalg.qr(A.T)
    return float(torch.linalg.svdvals(RB @ RA.T)[0])
# ---- end of the copied part ----


def find_last(name, roots):
    for root in roots:
        d = os.path.join(root, name, "last")
        if os.path.exists(os.path.join(d, "adapter_config.json")):
            return d
    return None


def obs_rel(name):
    p = os.path.join("obs_r08", name, "epochs.csv")
    if not os.path.exists(p):
        return None
    import csv
    rows = [r for r in csv.DictReader(open(p)) if r.get("epoch") == "19"]
    return float(rows[-1]["mean_rel"]) if rows and rows[-1].get("mean_rel") not in (None, "", "nan") else None


panel = []
for ch in a.choices.split(","):
    for r in [l.rstrip("\n").split("\t") for l in open(ch)][1:]:
        if r and not r[0].startswith("clean"):
            panel.append(r)        # label, r, json, pz
if [p[0] for p in panel] != [f"n1500_s{i}_ep2" for i in range(len(panel))]:
    sys.exit(f"unexpected panel order: {[p[0] for p in panel]}")
os.makedirs(a.out_dir, exist_ok=True)
for f in ("runs.tsv", "summary.txt"):
    if not a.dry and os.path.exists(os.path.join(a.out_dir, f)):
        sys.exit(f"{a.out_dir}/{f} exists; move it away first (nothing is overwritten)")

missing, rows = [], []
for label, r, js, pz in panel:
    meta = json.load(open(js))
    if abs(float(meta["r"]) - 0.8) > 1e-9 or meta["method"] != "whiten":
        sys.exit(f"{label}: {js} is not whiten r = 0.8")
    names = sorted(meta["per_module_k"], key=lambda n: (int(LAYER.search(n).group(1)), n))
    assert len(names) == 48, len(names)
    plan = []
    for arm, fam, kw in ARMS:
        for s in SEEDS:
            nm = F.exp_name(s, pz, **kw)
            d = find_last(nm, ROOTS[fam])
            if d is None:
                missing.append(f"{label} {arm} seed {s}: no {nm}/last under {ROOTS[fam]}")
            else:
                plan.append((arm, fam, s, nm, d))
    if a.dry:
        print(f"[DRY] {label}: {len(plan)} of {len(ARMS) * len(SEEDS)} adapters found; PZ {pz}; W_pre,K {js}")
        continue
    sd = torch.load(pz, map_location="cpu")
    WK = torch.load(os.path.join(os.path.dirname(js), meta["weights_file"]), map_location="cpu")
    SM = {"W_pre": {}, "W_pre,K": {}}
    for n in names:
        key = [k for k in sd if k.endswith(n + ".weight")]
        if len(key) != 1:
            sys.exit(f"{label}: cannot find {n}.weight in {pz} ({len(key)} matches)")
        SM["W_pre"][n] = float(torch.linalg.matrix_norm(sd[key[0]].double(), ord=2))
        SM["W_pre,K"][n] = float(torch.linalg.matrix_norm(WK[n].double(), ord=2))
    del sd, WK
    top6 = names[-6:]
    for arm, fam, s, nm, d in plan:
        ad = load_adapter(d)
        if ad is None or sorted(ad) != sorted(names):
            missing.append(f"{label} {arm} seed {s}: {d} unreadable or module names differ"); continue
        sc = scale_of(d)
        rel = {n: sc * smax_BA(ad[n]["B"], ad[n]["A"]) / SM[fam][n] for n in names}
        try:
            ep = json.load(open(os.path.join(d, "meta.json"))).get("epoch_saved")
        except (OSError, ValueError):
            ep = None
        rows.append(dict(label=label, arm=arm, family=fam, seed=s, rel48=float(np.mean([rel[n] for n in names])),
                         rel6=float(np.mean([rel[n] for n in top6])), epoch_ok=int(ep == 19), obs_mean_rel=obs_rel(nm), adapter=d))
        print(f"{label} {arm:>8s} seed {s} | rel48 {rows[-1]['rel48']:.4f} | {'ok' if ep == 19 else f'EPOCH? ({ep})'} | {d}", flush=True)

print(f"\n{len(missing)} adapter(s) missing or unreadable" + (":" if missing else ""))
for m in missing:
    print("  " + m)
if a.dry:
    sys.exit(0)

import csv
with open(os.path.join(a.out_dir, "runs.tsv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)

L = []
say = lambda s="": (print(s), L.append(s))
labels = [p[0] for p in panel]
say("dw_size_1228: rel48 = mean over 48 q/v modules of sigma_max(Delta W) / sigma_max(W), last epoch (19), before Pt")
say("per PZ: median of seeds 0-2 (a PZ with fewer than 3 seeds is left out of the means and marked '-')")
med = {}
for arm, fam, _ in ARMS:
    v = {}
    for lab in labels:
        xs = [x["rel48"] for x in rows if x["arm"] == arm and x["label"] == lab and x["epoch_ok"]]
        v[lab] = float(np.median(xs)) if len(xs) == len(SEEDS) else None
    med[arm] = v
    cells = " ".join(f"{v[l]:.3f}" if v[l] is not None else "  -  " for l in labels)
    def mean_of(ls):
        xs = [v[l] for l in ls if v[l] is not None]
        return f"{np.mean(xs):.3f} [{len(xs)}]" if xs else "-"
    say(f"{arm:>8s} ({fam:>7s}) | PZ 0-9: {cells} | mean PZ 0-4 {mean_of(labels[:5])}  PZ 5-9 {mean_of(labels[5:])}  PZ 0-9 {mean_of(labels)}")
say("")
say("check against the deck (PZ 0-4):")
for arm, want in DECK_W.items():
    xs = [med[arm][l] for l in labels[:5]]
    got = np.mean(xs) if all(x is not None for x in xs) else None
    say(f"  {arm:>8s}: mean {('%.3f' % got) if got is not None else '-'} vs deck {want:.3f}" + ("" if got is None else ("  ok" if abs(round(got, 3) - want) < 1e-9 else "  DIFFERS")))
for arm, want in DECK_K.items():
    got = [med[arm][l] for l in labels[:5]]
    ok = all(g is not None and abs(round(g, 3) - w) < 1e-9 for g, w in zip(got, want))
    say(f"  {arm:>8s}: PZ 0-4 {' '.join('%.3f' % g if g is not None else '-' for g in got)} vs deck {' '.join('%.3f' % w for w in want)}  {'ok' if ok else 'DIFFERS'}")
d = [abs(x["rel48"] - x["obs_mean_rel"]) for x in rows if x["obs_mean_rel"] is not None]
say(f"obs check: {len(d)} runs also have obs_r08 mean_rel at epoch 19; largest |ours - obs| = {max(d):.2e}" if d else "obs check: no run has an obs record")
open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
