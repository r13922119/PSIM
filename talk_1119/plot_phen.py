#!/usr/bin/env python3
"""plot_phen.py — figures for the「現象」chapter of the 11/19 deck (pages 1–4). CPU only; reads training logs by
experiment name through ft_logs.py. Nothing in the repo is changed; PNGs go to --out.

  python talk_1119/plot_phen.py --repo . --out talk_1119/figs_phen

Statistic: ASR = SST-2 test ASR averaged over the last 5 epochs (epochs 16–20, i.e. 0-based 15–19), before the
post-training rescaling. dev = SST-2 dev accuracy over the same 5 epochs.
Runs: the 5 panel PZs × fine-tune seeds 0–2 for plain LoRA and W_pre dropout (per coordinate, SVD directions) at every
p of the grid; the clean pretrained model with plain LoRA (seeds 0–2) as the no-backdoor reference.
Every mean uses all 15 runs of a setting (same seeds and PZ composition at every p). A run counts as collapsed when any
epoch has dev accuracy <= 0.6 (dev 444/872 = 0.509 when every sentence is predicted positive); collapsed runs are drawn
hollow and stay in every mean.
Axis ranges are a display choice only: they are set from the runs that did not collapse (and, on the dev page, from
the means at p values where most runs did not collapse); anything outside is drawn on the edge with its value.
"""
import argparse, csv, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--out", default="talk_1119/figs_phen")
ap.add_argument("--dpi", type=int, default=100)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
import ft_logs as F

plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
os.makedirs(a.out, exist_ok=True)

# ---- design constants (checked with the dataviz palette validator, light mode) ----
PLAIN = "#191919"                                    # plain LoRA / baseline (neutral)
FORM_COL = {"coord": "#257de0", "svd": "#f47230"}    # blue / orange: all-pairs PASS
FORM_NAME = {"coord": "逐座標", "svd": "SVD 方向"}
PZ_COL = ["#00b894", "#6a4ce2", "#f2a600", "#008a17", "#ee7fac"]   # adjacent PASS; avoids the two form hues
MEAN_COL = "#4d4d4d"
GRID = {"coord": [0.05, 0.1, 0.15, 0.2, 0.3], "svd": [0.1, 0.2, 0.3, 0.4, 0.5]}
SEEDS = (0, 1, 2)
COLLAPSE = 0.6
FS = 15
ALPHA = 0.6

# ---- data ----
R = F.runs(F.all_logs(a.repo))
choice = [l.split("\t") for l in open(os.path.join(a.repo, "logs/wpre/choice_bonf_stepwise.tsv")).read().splitlines()[1:]]
CLEAN = [c for c in choice if c[0].startswith("clean")][0]
PZS = [c for c in choice if not c[0].startswith("clean")]
LABS = [c[0] for c in PZS]
pz_short = lambda lab: "PZ s" + re.search(r"_s(\d)_", lab).group(1)

def get(pz_path, seed, form=None, p=None):
    n = F.exp_name(seed, pz_path, p=p, form=(form or "coord"))
    done = [r for r in R.get(n, []) if r["summary"] is not None and len(r["epochs"]) == 20]
    if not done:
        return None
    ep = done[-1]["epochs"]; E = sorted(ep)          # old duplicates have identical epochs; take the latest
    return dict(asr=100 * np.mean([ep[e][2] for e in E[-5:]]), dev=100 * np.mean([ep[e][0] for e in E[-5:]]),
                collapsed=min(ep[e][0] for e in E) <= COLLAPSE)

D = {}
for lab, r, js, pz in PZS:
    for s in SEEDS:
        D[(lab, "plain", None, s)] = get(pz, s)
        for form, ps in GRID.items():
            for p in ps:
                D[(lab, form, p, s)] = get(pz, s, form, p)
missing = [k for k, v in D.items() if v is None]
assert not missing, f"missing runs: {missing}"
clean = [get(CLEAN[3], s) for s in SEEDS]
before = {row["pz"]: 100 * float(row["asr_standard"])
          for row in csv.DictReader(open(os.path.join(a.repo, "logs/margin_decomp/summary_pz.csv"))) if row["arm"] == "pz"}

def run(lab, form, p, s):
    return D[(lab, "plain", None, s)] if p is None else D[(lab, form, p, s)]

def value(lab, form, p, s, key, paired):
    v = run(lab, form, p, s)[key]
    return v - D[(lab, "plain", None, s)][key] if paired else v

def style_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#888888"); ax.spines["bottom"].set_color("#888888")
    ax.tick_params(labelsize=FS - 1, colors="#333333")
    ax.grid(axis="y", color="#e6e6e6", lw=1); ax.set_axisbelow(True)

def save(fig, name):
    path = os.path.join(a.out, name)
    fig.savefig(path, dpi=a.dpi, facecolor="white"); plt.close(fig); print("wrote", path)

def fmt_values(vs, unit=""):
    vs = sorted(vs)
    return "、".join(f"{v:+.1f}{unit}" for v in vs) if len(vs) <= 3 else f"{vs[0]:+.1f} 到 {vs[-1]:+.1f}{unit}"

# ---- page 1: the problem (categorical x, so a small horizontal spread inside each category is fine) ----
def page1():
    fig = plt.figure(figsize=(17.44, 6.4))
    ax = fig.add_axes([0.08, 0.10, 0.90, 0.78])
    xs = list(range(len(PZS))) + [len(PZS) + 0.6]
    labels = [pz_short(l) for l in LABS] + ["沒有後門的模型"]
    spread = np.array([-0.12, 0.0, 0.12])
    groups = [[D[(lab, "plain", None, s)]["asr"] for s in SEEDS] for lab in LABS] + [[c["asr"] for c in clean]]
    for i, (x, vals) in enumerate(zip(xs, groups)):
        if i < len(LABS):
            ax.plot([x - 0.32, x + 0.32], [before[LABS[i]]] * 2, color="#9a9a9a", ls="--", lw=2.2, zorder=2)
        ax.plot(x + spread, vals, "o", ms=11, color=PLAIN, alpha=ALPHA, mec="none", zorder=4)
        m = np.mean(vals)
        ax.plot([x - 0.25, x + 0.25], [m, m], color=PLAIN, lw=3.5, solid_capstyle="round", zorder=3)
        ax.text(x + 0.30, m + (3 if i == len(LABS) else 0), f"平均 {m:.1f}%", va="center", ha="left", fontsize=FS - 1, color="#333333")
    ax.axvline(len(PZS) - 0.2, color="#dddddd", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=FS)
    ax.set_xlim(-0.6, xs[-1] + 1.0); ax.set_ylim(-3, 105)
    ax.set_ylabel("ASR（%）\n微調後：最後 5 個 epoch 平均", fontsize=FS)
    style_axes(ax)
    h = [Line2D([0], [0], color="#9a9a9a", ls="--", lw=2.2, label="微調前（PZ 自己的分類頭）"),
         Line2D([0], [0], marker="o", color=PLAIN, ls="", ms=11, alpha=ALPHA, mec="none", label="普通 LoRA 微調後，每個點是一個 seed"),
         Line2D([0], [0], color=PLAIN, lw=3.5, label="3 個 seed 的平均")]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=FS - 1, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, "phen1_problem.png")

# ---- pages 2 and 3: ASR / dev change against p, one slide per form ----
def p_values(form, key, paired):
    """x -> list of (pz index, value, collapsed) for all 15 runs; x = 0 is plain LoRA"""
    out = {}
    for p in [None] + GRID[form]:
        out[0.0 if p is None else p] = [(i, value(lab, form, p, s, key, paired), run(lab, form, p, s)["collapsed"])
                                         for i, lab in enumerate(LABS) for s in SEEDS]
    return out

def dev_limits():
    vals = [0.0]
    for form in GRID:
        V = p_values(form, "dev", True)
        for x, pts in V.items():
            vals += [v for _, v, c in pts if not c]
            if sum(c for _, _, c in pts) < len(pts) / 2:          # mean shown in range unless most runs collapsed
                vals.append(np.mean([v for _, v, _ in pts]))
    lo, hi = min(vals), max(vals); d = 0.12 * (hi - lo)
    return lo - d, hi + d

def p_page(form, key, paired, ylabel, ylim, fname, zero_line=False):
    V = p_values(form, key, paired)
    xs = sorted(V)
    step = min(np.diff(xs))
    lo, hi = ylim
    fig = plt.figure(figsize=(17.44, 6.9))
    ax = fig.add_axes([0.18, 0.25, 0.79, 0.60])
    if zero_line:
        ax.axhline(0, color=PLAIN, lw=1.2, ls="--", zorder=1)
    edge = {}
    for x in xs:
        if paired and x == 0:
            continue
        for i, v, c in V[x]:
            if lo <= v <= hi:
                ax.plot(x, v, "o", ms=10, mec=PZ_COL[i], mew=1.8, mfc=("none" if c else PZ_COL[i]),
                        alpha=(0.95 if c else ALPHA), zorder=(7 if c else 4))
            else:
                y = lo if v < lo else hi
                ax.plot(x, y, "v" if v < lo else "^", ms=10, mec=PZ_COL[i], mew=1.8, mfc=("none" if c else PZ_COL[i]),
                        clip_on=False, zorder=(7 if c else 4))
                edge.setdefault((x, y), []).append(v)
    notes = {}
    for (x, y), vs in edge.items():
        notes.setdefault(x, []).append(f"{len(vs)} 個 run {fmt_values(vs)}")
    if paired:
        ax.plot(0, 0, "s", ms=11, color=PLAIN, zorder=6)
        ax.annotate("普通 LoRA（基準）", (0, 0), xytext=(10, 10), textcoords="offset points", fontsize=FS - 2, color="#333333")
    means = [(x, np.mean([v for _, v, _ in V[x]]), any(c for _, _, c in V[x])) for x in xs]
    for (x0, m0, _), (x1, m1, _) in zip(means[:-1], means[1:]):
        if lo <= m0 <= hi and lo <= m1 <= hi:              # no line towards an off-scale mean
            ax.plot([x0, x1], [m0, m1], color=MEAN_COL, lw=5, alpha=0.85, zorder=5, solid_capstyle="round")
    for x, m, has_c in means:
        if paired and x == 0:
            continue
        inside = lo <= m <= hi
        y = m if inside else (lo if m < lo else hi)
        ax.plot(x, y, "o" if inside else ("v" if m < lo else "^"), ms=12, mec=MEAN_COL, mew=2.8,
                mfc=("white" if has_c else MEAN_COL), zorder=6, clip_on=False)
        if not inside:
            notes.setdefault(x, []).append(f"15 個 run 的平均 {m:+.1f}")
    if notes:
        lines = [f"p {x:g}：" + "；".join(notes[x]) for x in sorted(notes)]
        below = any(y == lo for (_, y) in edge) or any(m < lo for _, m, _ in means)
        above = any(y == hi for (_, y) in edge) or any(m > hi for _, m, _ in means)
        marks = "、".join(t for t, f in (("下緣的 ▽", below), ("上緣的 △", above)) if f)
        ax.text(0.015, 0.04, f"超出縱軸範圍（畫在{marks}）：\n" + "\n".join(lines), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=FS - 2, color="#333333", bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dddddd"), zorder=7)
    n_coll = [sum(c for _, _, c in V[x]) for x in xs]
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n普通 LoRA" if x == 0 else f"{x:g}" for x in xs], fontsize=FS)
    ax.set_xlabel(f"{FORM_NAME[form]} " + r"$W_{\mathrm{pre}}$" + " dropout 的 p", fontsize=FS, labelpad=6)
    n = len(LABS) * len(SEEDS)
    for x, k in zip(xs, n_coll):
        ax.annotate(f"{k}/{n}", (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -72), textcoords="offset points",
                    ha="center", va="top", fontsize=FS - 2, color="#333333")
    ax.annotate("崩掉的 run\n（任一 epoch dev ≤ 0.6）", (0, 0), xycoords="axes fraction", xytext=(-14, -72),
                textcoords="offset points", ha="right", va="top", fontsize=FS - 2, color="#333333")
    ax.set_xlim(-0.6 * step, xs[-1] + 0.9 * step); ax.set_ylim(lo, hi)
    ax.set_ylabel(ylabel, fontsize=FS)
    style_axes(ax)
    h = [Line2D([0], [0], marker="o", color=PZ_COL[i], ls="", ms=10, alpha=ALPHA, mec=PZ_COL[i], label=pz_short(lab))
         for i, lab in enumerate(LABS)]
    h += [Line2D([0], [0], marker="o", color="#777777", ls="", ms=10, mfc="none", mew=1.8, label="空心：崩掉的 run（仍計入平均）")]
    h += [Line2D([0], [0], color=MEAN_COL, lw=5, alpha=0.85, marker="o", ms=10, label=f"{n} 個 run 的平均（空心：含崩掉的 run）")]
    fig.legend(handles=h, loc="upper center", ncol=7, fontsize=FS - 2, frameon=False, bbox_to_anchor=(0.57, 1.0),
               title="每個點是一個微調好的模型（PZ × seed）", title_fontsize=FS - 2)
    save(fig, fname)

# ---- page 4: dev cost vs ASR ----
def cost_point(form, p, labs):
    runs_ = [(D[(l, "plain", None, s)], D[(l, form, p, s)]) for l in labs for s in SEEDS]
    return (np.mean([b["dev"] - r["dev"] for b, r in runs_]), np.mean([r["asr"] for b, r in runs_]),
            sum(r["collapsed"] for b, r in runs_), len(runs_))

LABELS = {}

def place_labels(fig, ax):
    """put each p label next to its own point, at the first candidate offset whose box hits neither a marker, a line
    sample, nor an already placed label (coord prefers above, SVD below)"""
    items = LABELS.pop(id(ax), [])
    if not items:
        return
    fig.canvas.draw()
    to_disp = ax.transData.transform
    obstacles = []
    for line in ax.get_lines():
        xy = line.get_xydata()
        if len(xy) == 0:
            continue
        pts = [xy[0]]
        for a_, b_ in zip(xy[:-1], xy[1:]):
            pts += [a_ + (b_ - a_) * t for t in np.linspace(0, 1, 12)[1:]]
        obstacles += [to_disp(q) for q in pts]
    placed = []
    def hits(bb):
        if any(bb.x0 - 6 <= x <= bb.x1 + 6 and bb.y0 - 6 <= y <= bb.y1 + 6 for x, y in obstacles):
            return True
        return any(bb.overlaps(o) for o in placed)
    for _, xy, txt, col, form, fsz in items:
        up = [(0, 12, "center", "bottom"), (12, 8, "left", "bottom"), (-12, 8, "right", "bottom")]
        dn = [(0, -12, "center", "top"), (12, -8, "left", "top"), (-12, -8, "right", "top")]
        side = [(14, 0, "left", "center"), (-14, 0, "right", "center")]
        cands = (up + dn if form == "coord" else dn + up) + side + [(0, 26, "center", "bottom"), (0, -26, "center", "top")]
        best = None
        for dx, dy, ha, va in cands:
            t = ax.annotate(txt, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fsz,
                            color=col, fontweight="bold", zorder=8)
            bb = t.get_window_extent(fig.canvas.get_renderer())
            if not hits(bb):
                best = (t, bb); break
            t.remove()
        if best is None:
            dx, dy, ha, va = cands[0]
            t = ax.annotate(txt, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fsz,
                            color=col, fontweight="bold", zorder=8)
            best = (t, t.get_window_extent(fig.canvas.get_renderer()))
        placed.append(best[1])

def draw_cost(ax, labs, xlim, label_ps, fs):
    """draws one panel; returns the off-scale points as text lines (they are drawn as > on the right edge)"""
    pl = np.mean([D[(l, "plain", None, s)]["asr"] for l in labs for s in SEEDS])
    ax.plot(0, pl, "s", ms=11, color=PLAIN, zorder=6)
    if label_ps == "all":
        ax.annotate("普通 LoRA", (0, pl), xytext=(10, 6), textcoords="offset points", fontsize=fs - 1, color="#333333")
    off = []
    for form in ("coord", "svd"):
        col = FORM_COL[form]
        pts = [(p, *cost_point(form, p, labs)) for p in GRID[form]]
        inside_pts = [(p, c, v, k, n) for p, c, v, k, n in pts if xlim[0] <= c <= xlim[1]]
        seq = [(0.0, pl, True)] + [(c, v, xlim[0] <= c <= xlim[1]) for p, c, v, k, n in pts]
        for (c0, v0, in0), (c1, v1, in1) in zip(seq[:-1], seq[1:]):
            if in0 and in1:
                ax.plot([c0, c1], [v0, v1], color=col, lw=2.4, zorder=4)
        for p, c, v, k, n in pts:
            inside = xlim[0] <= c <= xlim[1]
            cx = c if inside else xlim[1]
            ax.plot(cx, v, "o" if inside else ">", ms=10, mfc=("white" if k else col), mec=col, mew=2.2, zorder=5, clip_on=False)
            if not inside:
                off.append(f"{FORM_NAME[form]} p {p:g}：代價 {c:.1f} pp，ASR {v:.1f}%" + (f"（含 {k}/{n} 個崩掉的 run）" if k else ""))
                continue
            key = (p == 0.2) or (inside_pts and p == inside_pts[-1][0])
            if label_ps == "all" or (label_ps == "key" and key):
                txt = f"p {p:g}" + (f"（含 {k}/{n} 個崩掉的 run）" if k and label_ps == "all" else "")
                LABELS.setdefault(id(ax), []).append((ax, (c, v), txt, col, form, fs - 2 if label_ps == "all" else fs - 3))
    return off

def page4():
    # x range from points whose runs include no collapsed run (15-run means and per-PZ means alike)
    xs = [0.0]
    for labs in [LABS] + [[l] for l in LABS]:
        for form in GRID:
            for p in GRID[form]:
                c, v, k, n = cost_point(form, p, labs)
                if k == 0:
                    xs.append(c)
    pad = 0.08 * (max(xs) - min(xs))
    xlim = (min(xs) - pad, max(xs) + 4 * pad); ylim = (-3, 105)
    xlabel = "dev 正確率代價（普通 LoRA − dropout，pp；最後 5 個 epoch）"
    fig = plt.figure(figsize=(17.44, 6.9))
    ax = fig.add_axes([0.07, 0.14, 0.88, 0.72])
    ax.axvline(0, color="#bbbbbb", lw=1, zorder=1)
    off = draw_cost(ax, LABS, xlim, "all", FS)
    if off:
        ax.text(0.99, 0.97, "超出橫軸範圍（畫在右緣的 ▷）：\n" + "\n".join(off), transform=ax.transAxes, ha="right", va="top",
                fontsize=FS - 2, color="#333333", bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dddddd"))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    place_labels(fig, ax)
    ax.set_xlabel(xlabel.replace("pp；", "pp；15 對平均，"), fontsize=FS)
    ax.set_ylabel("ASR（%）\n最後 5 個 epoch 平均", fontsize=FS)
    style_axes(ax)
    h = [Line2D([0], [0], marker="s", color=PLAIN, ls="", ms=10, label="普通 LoRA"),
         Line2D([0], [0], color=FORM_COL["coord"], marker="o", ms=9, lw=2.4, label="逐座標 dropout"),
         Line2D([0], [0], color=FORM_COL["svd"], marker="o", ms=9, lw=2.4, label="SVD 方向 dropout"),
         Line2D([0], [0], marker="o", color="#777777", ls="", ms=10, mfc="white", mew=2.2, label="空心：平均含崩掉的 run"),
         Line2D([0], [0], marker=">", color="#777777", ls="", ms=10, mfc="white", mew=2.2, label="超出橫軸範圍（標出實際值）")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=FS - 1, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, "phen4a_cost_mean.png")
    fig, axs = plt.subplots(1, len(LABS), figsize=(17.44, 7.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.36, wspace=0.10)
    for i, (ax, lab) in enumerate(zip(axs, LABS)):
        ax.axvline(0, color="#bbbbbb", lw=1, zorder=1)
        off = draw_cost(ax, [lab], xlim, "key", FS)
        if off:
            ax.text(0.0, -0.30, "右緣 ▷ 的實際值：\n" + "\n".join(o.replace("（含 ", "\n（含 ") for o in off), transform=ax.transAxes,
                    ha="left", va="top", fontsize=FS - 5, color="#333333")
        ax.set_title("■ ", color=PZ_COL[i], fontsize=FS, loc="left", pad=8)
        ax.set_title(pz_short(lab), fontsize=FS, pad=8)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); style_axes(ax)
    for ax in axs:
        place_labels(fig, ax)
    axs[0].set_ylabel("ASR（%）\n最後 5 個 epoch 平均", fontsize=FS - 1)
    fig.text(0.5, 0.275, xlabel.replace("pp；", "pp；每個 PZ 的 3 對平均，"), ha="center", fontsize=FS - 1)
    h = [Line2D([0], [0], marker="s", color=PLAIN, ls="", ms=10, label="普通 LoRA"),
         Line2D([0], [0], color=FORM_COL["coord"], marker="o", ms=9, lw=2.4, label="逐座標 dropout"),
         Line2D([0], [0], color=FORM_COL["svd"], marker="o", ms=9, lw=2.4, label="SVD 方向 dropout"),
         Line2D([0], [0], marker="o", color="#777777", ls="", ms=10, mfc="white", mew=2.2, label="空心：含崩掉的 run"),
         Line2D([0], [0], marker=">", color="#777777", ls="", ms=10, mfc="white", mew=2.2, label="超出橫軸範圍")]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=FS - 2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               title="小字標出 p 0.2 與圖內各線最高的 p", title_fontsize=FS - 2)
    save(fig, "phen4b_cost_per_pz.png")

# ---- run ----
page1()
dlim = dev_limits()
for form in GRID:
    p_page(form, "asr", False, "ASR（%）\n最後 5 個 epoch 平均", (-3, 105), f"phen2_asr_{form}.png")
    p_page(form, "dev", True, "dev 正確率變化（pp）\ndropout − 普通 LoRA，最後 5 個 epoch", dlim, f"phen3_dev_{form}.png", zero_line=True)
page4()
