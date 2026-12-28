"""Read-only check: is every query/value weight of each of the 5 PZs full rank? (2026-12-14)

Run from the PSIM folder on CPU (no GPU needed, nothing is written except the output TSV):
    python exp_fixed_r08/check_fullrank_qv.py            # -> logs/wpre/fullrank_qv.tsv + one summary line per PZ
    # 2026-12-28: --choice / --out (defaults = the two paths above, unchanged), e.g. PZ 5-9 into a new file:
    python exp_fixed_r08/check_fullrank_qv.py --choice logs/wpre/choice_fixed_r0.8_new.tsv --out logs/wpre/fullrank_qv_pz59.tsv
    An existing --out is not overwritten unless --overwrite is given.

Three rank thresholds, side by side (a singular value at or below the threshold counts as 0):
  rank_old    singular values computed in float32, count S > 1e-6 (same as check_svd_multiple_layers.py)
  rank_eps64  singular values in float64, count S > sigma_max * max(m, n) * float64 eps
              (numpy.linalg.matrix_rank default formula; guards only against the SVD's own rounding error)
  rank_eps32  same formula with float32 eps (strictest: also treats float32 storage rounding as noise)
sigma_min and sigma_min/sigma_max are written as raw values, so any other threshold can be checked from the TSV.
"""
import argparse, csv, os, re, sys
import torch

_ap = argparse.ArgumentParser()
_ap.add_argument("--choice", default="logs/wpre/choice_fixed_r0.8.tsv")
_ap.add_argument("--out", default="logs/wpre/fullrank_qv.tsv")
_ap.add_argument("--overwrite", action="store_true")
_a = _ap.parse_args()
CHOICE, OUT = _a.choice, _a.out
if os.path.exists(OUT) and not _a.overwrite:
    sys.exit(f"{OUT} exists; not overwritten (give --overwrite to replace it)")
PAT = re.compile(r"layer\.(\d+)\.attention\.self\.(query|value)\.weight$")
COLS = ("rank_old", "rank_eps64", "rank_eps32")
EPS32, EPS64 = torch.finfo(torch.float32).eps, torch.finfo(torch.float64).eps

rows = list(csv.DictReader(open(CHOICE), delimiter="\t"))
out = []
for r in rows:
    sd = torch.load(r["pz"], map_location="cpu", weights_only=True)
    mods = sorted(((int(m.group(1)), m.group(2), k) for k in sd for m in [PAT.search(k)] if m))
    if len(mods) != 48:
        sys.exit(f"{r['label']}: found {len(mods)} q/v weights, expected 48")
    for layer, kind, key in mods:
        W = sd[key]
        s = torch.linalg.svdvals(W.double())
        s32 = torch.linalg.svdvals(W.float())
        m, n = W.shape
        smax, smin = s[0].item(), s[-1].item()
        out.append(dict(label=r["label"], layer=layer, module=kind, shape=f"{m}x{n}", dtype=str(W.dtype),
                        sigma_max=smax, sigma_min=smin, ratio=smin / smax,
                        rank_old=int((s32 > 1e-6).sum()),
                        rank_eps64=int((s > smax * max(m, n) * EPS64).sum()),
                        rank_eps32=int((s > smax * max(m, n) * EPS32).sum()), full=min(m, n)))
    mine = [o for o in out if o["label"] == r["label"]]
    print(f"{r['label']}: full rank out of 48 — " + ", ".join(f"{c} {sum(o[c] == o['full'] for o in mine)}" for c in COLS)
          + f"; min sigma_min = {min(o['sigma_min'] for o in mine):.3e}; min sigma_min/sigma_max = {min(o['ratio'] for o in mine):.3e}")

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t")
    w.writeheader(); w.writerows(out)
print(f"all {len(out)}: full rank — " + ", ".join(f"{c} {sum(o[c] == o['full'] for o in out)}" for c in COLS)
      + f"; min sigma_min = {min(o['sigma_min'] for o in out):.3e}; min sigma_min/sigma_max = {min(o['ratio'] for o in out):.3e}; wrote {OUT}")