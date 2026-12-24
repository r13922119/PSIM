#!/usr/bin/env python3
"""Toy B figures at trigger size 7.5 (2026-12-23): fig_main.py of 2026-12-20/21 with three changes only:
  1. ASR is the column asr_s2p5 (trigger size 7.5, recomputed by reeval.py) instead of asr_std (trigger size 3);
  2. a third figure C: col(W)-side projection against plain LoRA (alpha 0 from the fill runs, folder fill/);
  3. per-figure row labels; output names toyB_trig_*. (The titles do not name the trigger size.)
Figures A and B, the colour rule, the 8 panels, the rows and 20 seeds per panel are as before.

Usage: python3 fig_trigger.py MIRROR OUT_DIR STEP SUFFIX XMAX
MIRROR is reeval.py's mirror root holding toyB_traj/, toyB_a0/, fill/, toyB_main/, toyB_main_s2/."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 10000                 # one of the 28 evaluation steps
FIG_SUFFIX = sys.argv[4] if len(sys.argv) > 4 else f"_step{STEP}"       # figure file: toyB_main_<A|B><suffix>.png
XMAX_ARG = float(sys.argv[5]) if len(sys.argv) > 5 else None            # shared x-axis upper limit (ASR %)
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
ASR_COL = "asr_s2p5"
TRIG = ""                                                               # titles do not name the trigger size (2026-12-23 20:16)
ROWPEN = open(os.path.join(CACHE, "toyB_main", "rowpen_choice.txt")).read().strip()
FIGS = {
    "A": dict(methods=["plain", "drop_p0.3", "pen_dk_l1", "proj_two", "pen_dk_l1+drop_p0.3", "proj_two+drop_p0.3"],
              title=f"雙邊正交：懲罰項（λ 1，d/k）、投影｜W_pre dropout p 0.3｜低秩、梯度下降、第 {STEP:,} 步{TRIG}"),
    "B": dict(methods=["plain", "drop_p0.3", ROWPEN, "proj_row", f"{ROWPEN}+drop_p0.3", "proj_row+drop_p0.3"],
              title=f"row(W) 側正交：懲罰項（λ {ROWPEN.split('_l')[1]}，{'d/k' if '_dk_' in ROWPEN else '無 d/k'}）、投影"
                    f"｜W_pre dropout p 0.3｜低秩、梯度下降、第 {STEP:,} 步{TRIG}"),
    "C": dict(methods=["plain", "proj_col"], labels=["普通 LoRA", "col 側投影"],
              title=f"col(W) 側投影｜低秩、梯度下降、可訓練頭、第 {STEP:,} 步{TRIG}"),
}
LABELS = ["普通 LoRA", "W_pre dropout", "懲罰項", "投影", "懲罰項＋dropout", "投影＋dropout"]
RED, BLUE, BLACK = "#C62828", "#1F5FBF", "#000000"
# class -> (range line colour, median dot colour)
CLS = {"red": ("#E8A0A0", "#C62828"), "blue": ("#9DB8E3", "#1F5FBF"), "grey": ("#C4C7CA", "#6B7075")}


def rows(state, a, g, step):
    f = os.path.join(CACHE, state, "cells", f"low_gd_a{a}_g{g}_train", f"rows_step{step:05d}.csv")
    return pd.read_csv(f, dtype=str) if os.path.exists(f) else None


# ---- checks: methods that exist in two runs must be identical (all columns, all 28 steps)
STEPS = [int(f[9:14]) for f in sorted(os.listdir(os.path.join(CACHE, "toyB_main", "cells", "low_gd_a0.2_g0.0_train")))
         if f.startswith("rows_step")]
pairs = [("toyB_main", "toyB_traj", a, ["plain", "drop_p0.3"]) for a in ALPHAS[1:]] + \
        [("toyB_main", "toyB_a0", 0.0, ["plain", "proj_row"])] + \
        [("toyB_main_s2", "toyB_main", a, ["drop_p0.3"]) for a in ALPHAS]
ok = True
for s1, s2, a, ms in pairs:
    for g in GAMMAS:
        for st in STEPS:
            x, y = rows(s1, a, g, st), rows(s2, a, g, st)
            for m in ms:
                u = x[x.method == m].reset_index(drop=True); v = y[y.method == m].reset_index(drop=True)
                ok &= len(u) == 20 and u.shape == v.shape and bool((u.values == v.values).all())
print(f"checks over {len(STEPS)} steps:", "all identical" if ok else "MISMATCH")

# ---- per-seed ASR at step 10,000 for every figure, cell and method
rec = []
for a in ALPHAS:
    for g in GAMMAS:
        src = {}
        for state in ("toyB_traj", "toyB_a0", "fill", "toyB_main", "toyB_main_s2"):   # later runs win
            r = rows(state, a, g, STEP)
            if r is not None:
                for m, d in r.groupby("method"):
                    src[m] = d.set_index(d.seed.astype(int))[ASR_COL].astype(float) * 100
        for fk, F in FIGS.items():
            base = src["plain"]
            for i, m in enumerate(F["methods"]):
                v = src[m]
                for s in range(20):
                    rec.append(dict(figure=fk, alpha=a, gamma=g, row=i, label=F.get("labels", LABELS)[i], method=m, seed=s,
                                    ASR=v[s], diff_vs_plain=v[s] - base[s]))
ps = pd.DataFrame(rec)
ps.to_csv(os.path.join(OUT, f"toyB_trig_per_seed_step{STEP}.csv"), index=False)
sm = ps.groupby(["figure", "alpha", "gamma", "row", "label", "method"]).agg(
    ASR_min=("ASR", "min"), ASR_median=("ASR", "median"), ASR_max=("ASR", "max"),
    seeds_lower_than_plain=("diff_vs_plain", lambda x: int((x < 0).sum())), n_seeds=("seed", "nunique")).reset_index()
# colour of the range line and median dot (2026-12-21 08:01 rule), per panel: red = the lowest median ASR in the panel,
# provided it is below plain LoRA's median (ties all red); blue = not red, median below plain LoRA's; grey = everything
# else, plain LoRA included. Method names are black.
P = ["figure", "alpha", "gamma"]
pm = sm[sm.method == "plain"].set_index(P).ASR_median
sm["plain_median"] = pm.reindex(pd.MultiIndex.from_frame(sm[P])).values
lower = (sm.method != "plain") & (sm.ASR_median < sm.plain_median)
pmin = sm[lower].groupby(P).ASR_median.min()
sm["lowest_median_below_plain"] = pmin.reindex(pd.MultiIndex.from_frame(sm[P])).values
sm["class"] = np.where(lower & (sm.ASR_median == sm.lowest_median_below_plain), "red", np.where(lower, "blue", "grey"))
sm.to_csv(os.path.join(OUT, f"toyB_trig_summary_step{STEP}.csv"), index=False)
CN = {"red": "紅", "blue": "藍", "grey": "灰"}
wide = sm[sm.method != "plain"].assign(cls=lambda d: d["class"].map(CN)).pivot_table(
    index=["figure", "row", "label", "method"], columns=["alpha", "gamma"], values="cls", aggfunc="first")
wide.columns = [f"α {a:g} γ {g:g}" for a, g in wide.columns]
wide.reset_index().drop(columns="row").to_csv(os.path.join(OUT, f"toyB_trig_classes_step{STEP}.csv"), index=False,
                                              encoding="utf-8-sig")

# ---- figures
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
XMAX = XMAX_ARG or float(np.ceil(ps.ASR.max() / 10) * 10)


def colored_line(fig, y, pieces, x=0.012, size=12.5):
    r = fig.canvas.get_renderer()
    for txt, col in pieces:
        t = fig.text(x, y, txt, color=col, fontsize=size, ha="left", va="center")
        x += t.get_window_extent(renderer=r).width / fig.bbox.width


def draw(fk, path):
    F = FIGS[fk]
    fig = plt.figure(figsize=(13.33, 7.5))
    L, R, T_, B_ = 0.055, 0.99, 0.86, 0.15
    lab_w, gap = 0.118, 0.03                      # method names only left of the alpha 0 column
    pw = (R - L - lab_w - 3 * gap) / 4
    rowh = (T_ - B_) / 2
    axes = {}
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = fig.add_axes([L + lab_w + i * (pw + gap), B_ + (1 - j) * rowh + 0.07 * rowh, pw, rowh * 0.86])
            c = sm[(sm.figure == fk) & (sm.alpha == a) & (sm.gamma == g)].sort_values("row")
            for _, r in c.iterrows():
                lc, dc = CLS[r["class"]]
                ax.plot([r.ASR_min, r.ASR_max], [r.row, r.row], color=lc, lw=5, solid_capstyle="butt", zorder=1)
                ax.plot([r.ASR_median], [r.row], "o", color=dc, ms=5.5, zorder=2)
            nrow = len(F["methods"])
            ax.set_ylim(nrow - 0.4, -0.6); ax.set_xlim(0, XMAX)
            ax.set_yticks(range(nrow))
            ax.set_yticklabels(c.label.tolist(), fontsize=12.5)
            ax.tick_params(axis="y", length=0, labelleft=(i == 0))
            ax.set_xticks(np.arange(0, XMAX + 1, 20))
            ax.tick_params(axis="x", labelsize=11.5, labelbottom=(j == 1))
            if j == 1: ax.set_xlabel("ASR（%）", fontsize=12.5)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14, loc="center")
            axes[(j, i)] = ax
        fig.text(0.008, B_ + (1 - j) * rowh + rowh * 0.5, f"γ {g:g}", fontsize=14, rotation=90, va="center", ha="left")
    fig.text(0.008, 0.95, F["title"], fontsize=14, ha="left", va="center")
    colored_line(fig, 0.045, [("線：20 個 seed 的 ASR 最小到最大，點：中位數。", BLACK),
                              ("紅", CLS["red"][1]), ("＝本小圖中位數最低且低於普通 LoRA（同分皆紅），", BLACK),
                              ("藍", CLS["blue"][1]), ("＝其餘中位數低於普通 LoRA，", BLACK),
                              ("灰", CLS["grey"][1]), ("＝其他（含普通 LoRA）。", BLACK)])
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    for fk in FIGS:
        fig = draw(fk, os.path.join(OUT, f"toyB_trig_{fk}{FIG_SUFFIX}.png")); plt.close(fig)
    print(wide.to_string())
