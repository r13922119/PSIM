"""Arms shared by trig_cancel_1230.py, clean_margin_1230.py and g_tau_1230.py (2026-12-30 16:34 request).

Each arm: (family, ft_logs.exp_name keyword arguments). family "W_pre" = adapters trained on the untruncated W_pre,
"W_pre,K" = adapters trained on the truncated W_pre,K (whiten, keep ratio 0.8). All evaluation only: last epoch, before Pt.

  plain            plain LoRA
  official         official penalty (trofficial10, top 32 directions)            untruncated
  ours             our penalty (tr10, top 32 directions)                         untruncated
  proj             orthogonal projection (trproj, top 32 directions)            untruncated
  cl0.2            coordinatewise W_pre dropout p 0.2                            untruncated
  cl0.2+official   cl0.2 + official penalty   } q1228 item 2 (queue_1228.sh setting 2 a, b, c)
  cl0.2+ours       cl0.2 + our penalty        }
  cl0.2+proj       cl0.2 + orthogonal projection }
  K                truncation only
  K+proj           truncation + orthogonal projection
  K+pen            truncation + our penalty (tr10)
  K+cl0.2          truncation + coordinatewise p 0.2
  K+clsvd0.2       truncation + SVD p 0.2
  K+cl0.2+proj, K+cl0.2+pen, K+clsvd0.2+proj, K+clsvd0.2+pen

references(arm, arms): the arms an arm is compared with (request item 3): plain; K for every truncated arm; and, for an arm
with an orthogonality term, the same truncation and dropout without it (cl0.2+ours -> cl0.2, K+cl0.2+pen -> K+cl0.2,
K+proj -> K, official -> plain). Only references that are among `arms` are returned, without duplicates.
"""

W, WK = "W_pre", "W_pre,K"
_K = {"wtag": "wh0.8"}
_C = {"p": 0.2, "form": "coord"}
_S = {"p": 0.2, "form": "svd"}

# name: (family, exp_name kwargs, truncation, dropout, orthogonality)
_DEF = [
    ("plain", W, {}, "", "", ""),
    ("official", W, {"tr": True, "trform": "official", "k": 32}, "", "", "official"),
    ("ours", W, {"tr": True, "k": 32}, "", "", "ours"),
    ("proj", W, {"tr": True, "trmode": "proj", "k": 32}, "", "", "proj"),
    ("cl0.2", W, dict(_C), "", "cl0.2", ""),
    ("cl0.2+official", W, dict(_C, tr=True, trform="official", k=32), "", "cl0.2", "official"),
    ("cl0.2+ours", W, dict(_C, tr=True, k=32), "", "cl0.2", "ours"),
    ("cl0.2+proj", W, dict(_C, tr=True, trmode="proj", k=32), "", "cl0.2", "proj"),
    ("K", WK, dict(_K), "K", "", ""),
    ("K+proj", WK, dict(_K, tr=True, trmode="proj"), "K", "", "proj"),
    ("K+pen", WK, dict(_K, tr=True), "K", "", "pen"),
    ("K+cl0.2", WK, dict(_K, **_C), "K", "cl0.2", ""),
    ("K+clsvd0.2", WK, dict(_K, **_S), "K", "clsvd0.2", ""),
    ("K+cl0.2+proj", WK, dict(_K, **_C, tr=True, trmode="proj"), "K", "cl0.2", "proj"),
    ("K+cl0.2+pen", WK, dict(_K, **_C, tr=True), "K", "cl0.2", "pen"),
    ("K+clsvd0.2+proj", WK, dict(_K, **_S, tr=True, trmode="proj"), "K", "clsvd0.2", "proj"),
    ("K+clsvd0.2+pen", WK, dict(_K, **_S, tr=True), "K", "clsvd0.2", "pen"),
]
ALL_ARMS = {n: (fam, kw) for n, fam, kw, *_ in _DEF}
PARTS = {n: (t, d, o) for n, _, _, t, d, o in _DEF}
ORDER = [n for n, *_ in _DEF]
DEFAULT_ARMS = ",".join(ORDER)


def name_of(t, d, o):
    for n, parts in PARTS.items():
        if parts == (t, d, o):
            return n
    return None


def references(arm, arms):
    t, d, o = PARTS[arm]
    out = []
    if arm != "plain":
        out.append("plain")
    if t and arm != "K":
        out.append("K")
    if o:
        out.append(name_of(t, d, ""))
    return [r for i, r in enumerate(out) if r and r in arms and r not in out[:i] and r != arm]


def pairs(arms):
    """(arm, reference) for every arm in `arms`, in ORDER."""
    return [(x, r) for x in ORDER if x in arms for r in references(x, arms)]
