#!/usr/bin/env python3
"""dw_plain_wk.py: size of plain LoRA's last-epoch Delta W against the truncated W_pre,K (whiten, r = 0.8). Read-only, CPU, no training.

  cd <PSIM folder>
  python dw_plain_wk.py --choice logs/wpre/choice_fixed_r0.8.tsv > logs/dw_plain_wk.txt

Definition: the same as the W_pre,K family in dw_last.py.
  rel48 = mean over the 48 query/value modules of sigma_max(Delta W) / sigma_max(W_pre,K)
  Delta W = (alpha/r) B A from adapters/<name>/last/ (epoch 19); sigma_max(B A) exactly via the r x r core.
  W_pre,K = the weights file named in the choice file's json (the same file the K, K+Tr and K+Trproj runs trained on).
The only change from dw_last.py: the plain arm's adapters are divided by sigma_max(W_pre,K) instead of sigma_max(W_pre).
Plain LoRA never trained on W_pre,K, so this compares the size of each Delta W against one common reference per module.

Check: the K arm (LoRA on W_pre,K) is measured the same way wherever its last/ adapter is found; for PZ 0 and 4 it must give
dw_last.txt's 0.363 and 0.368 (rel48, 3-seed mean), which confirms the denominator is the same matrix.
The functions below are copied from dw_last.py unchanged.
"""
import argparse, json, os, re, sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import ft_logs as F

ap = argparse.ArgumentParser()
ap.add_argument("--choice", required=True)
ap.add_argument("--adapters", default="adapters,obs_r08/adapters", help="comma-separated folders searched in order for <name>/last/")
ap.add_argument("--seeds", default="0,1,2")
a = ap.parse_args()
SEEDS = [int(x) for x in a.seeds.split(",")]
ROOTS = a.adapters.split(",")
LAYER = re.compile(r"layer\.(\d+)\.")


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


def find_last(name):
    for root in ROOTS:
        d = os.path.join(root, name, "last")
        if os.path.exists(os.path.join(d, "adapter_config.json")):
            return d
    return None


def rel48(d, names, smax_w):
    ad = load_adapter(d)
    if ad is None or sorted(ad) != sorted(names):
        return None, "adapter unreadable or module names differ"
    sc = scale_of(d)
    try:
        ep = json.load(open(os.path.join(d, "meta.json"))).get("epoch_saved")
    except (OSError, ValueError):
        ep = None
    r = float(np.mean([sc * smax_BA(ad[n]["B"], ad[n]["A"]) / smax_w[n] for n in names]))
    return r, ("ok" if ep == 19 else f"EPOCH? (meta says {ep})")


rows = [l.rstrip("\n").split("\t") for l in open(a.choice)][1:]
table = {"plain@K": {}, "K": {}}
print("dw_plain_wk: rel48 = mean over 48 q/v modules of sigma_max(dW) / sigma_max(W_pre,K), last epoch")
for label, r, js, pz in rows:
    if label.startswith("clean"):
        continue
    meta = json.load(open(js))
    if abs(float(meta["r"]) - 0.8) > 1e-9 or meta["method"] != "whiten":
        sys.exit(f"{label}: {js} is not whiten r = 0.8")
    WK = torch.load(os.path.join(os.path.dirname(js), meta["weights_file"]), map_location="cpu")
    names = sorted(meta["per_module_k"], key=lambda n: (int(LAYER.search(n).group(1)), n))
    assert len(names) == 48, len(names)
    SMK = {n: float(torch.linalg.matrix_norm(WK[n].double(), ord=2)) for n in names}
    print(f"\n=== {label} (W_pre,K: {js}; PZ {pz})")
    for arm, kw in (("plain@K", {}), ("K", {"wtag": f"wh{float(r):g}"})):
        for s in SEEDS:
            nm = F.exp_name(s, pz, **kw)
            d = find_last(nm)
            if d is None:
                print(f"{arm:>8s} seed {s} | missing {nm}/last under {ROOTS}")
                continue
            v, chk = rel48(d, names, SMK)
            if v is None:
                print(f"{arm:>8s} seed {s} | {d}: {chk}")
                continue
            table[arm].setdefault(label, {})[s] = v
            print(f"{arm:>8s} seed {s} | rel48 {v:.4f} | {chk} | {d}")

print("\n=== 3-seed means per PZ (only PZ with all seeds)")
for arm, t in table.items():
    full = {lab: np.mean([v[s] for s in SEEDS]) for lab, v in t.items() if all(s in v for s in SEEDS)}
    line = "  ".join(f"{lab} {m:.3f}" for lab, m in full.items())
    mean = f"| {len(full)}-PZ mean {np.mean(list(full.values())):.3f}" if full else ""
    print(f"{arm:>8s} | {line} {mean}")
