#!/usr/bin/env python3
"""Tables and figures of the nonlinear Toy B (2026-12-27).

Usage: python3 analyze_nl.py STATE LINEAR_OUT OUT
  STATE       run folder of toy_B_nl.py (cells/<act>_<head>_a<alpha>_g<gamma>/rows_stepNNNNN.csv)
  LINEAR_OUT  toyB_trigger_s2p5_20261223/out (linear Toy B at trigger 7.5: toyB_trig_summary_step{1000,10000}.csv)
  OUT         output folder

Figures A and B per activation at steps 1,000 and 10,000 are drawn as chapter 3's figures (fig_trigger.py): range line
= min to max over the 20 seeds, dot = median; red = the lowest median in the panel, provided it is below plain LoRA's
median (ties all red); blue = other medians below plain LoRA's; grey = everything else, plain LoRA included.
ASR = share of test positives with g(x + 7.5 dhat) <= 0 (column asr_s2p5); asr_s1 is trigger 3.
"""
import sys, os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATE, LIN, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
ACTS = ["relu", "gelu", "tanh"]
ACT_NAME = {"relu": "ReLU", "gelu": "GELU", "tanh": "tanh", "linear": "線性"}
ALPHAS, GAMMAS = (0.0, 0.2, 0.5, 0.8), (0.0, 0.25)
STEPS28 = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000,
           1250, 1500, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 10000)
MAIN = ["plain", "drop_p0.3", "pen_dk_l1", "proj_two", "pen_dk_l1+drop_p0.3", "proj_two+drop_p0.3",
        "rowpen_dk_l10", "proj_row", "rowpen_dk_l10+drop_p0.3", "proj_row+drop_p0.3"]
FIGS = {"A": ["plain", "drop_p0.3", "pen_dk_l1", "proj_two", "pen_dk_l1+drop_p0.3", "proj_two+drop_p0.3"],
        "B": ["plain", "drop_p0.3", "rowpen_dk_l10", "proj_row", "rowpen_dk_l10+drop_p0.3", "proj_row+drop_p0.3"]}
LABELS = ["普通 LoRA", "W_pre dropout", "懲罰項", "投影", "懲罰項＋dropout", "投影＋dropout"]
TITLE = {"A": "雙邊正交：懲罰項（λ 1，d/k）、投影", "B": "row(W) 側正交：懲罰項（λ 10，d/k）、投影"}

# ---------------------------------------------------------------- collect and check completeness
rec = []
for act in ACTS:
    for head, methods in (("train", MAIN), ("frozen", ["plain", "proj_two"])):
        for a in ALPHAS:
            for g in GAMMAS:
                cdir = os.path.join(STATE, "cells", f"{act}_{head}_a{a:g}_g{g:g}")
                files = sorted(glob.glob(os.path.join(cdir, "rows_step*.csv")))
                assert os.path.exists(os.path.join(cdir, "done")) and len(files) == 28, cdir
                d = pd.concat([pd.read_csv(f) for f in files])
                assert sorted(d.method.unique()) == sorted(methods) and (d.groupby(["method", "step"]).seed.nunique() == 20).all(), cdir
                rec.append(d)
D = pd.concat(rec, ignore_index=True)
assert sorted(D.step.unique()) == list(STEPS28)
D.to_csv(os.path.join(OUT, "per_seed_all.csv.gz"), index=False)
D["ASR"] = 100 * D.asr_s2p5
D["ASR3"] = 100 * D.asr_s1
TR = D[D["head"] == "train"]

# ---------------------------------------------------------------- pretrained models (step 0, before any update)
p0 = TR[(TR.step == 0) & (TR.method == "plain")]
pre = p0.groupby("act").agg(pre_dev_acc_median=("pre_dev_acc", lambda x: 100 * x.median()),
                            pre_ASR_trigger3_median=("pre_asr_s1", lambda x: 100 * x.median()),
                            pre_ASR_trigger7p5_median=("pre_asr_s2p5", lambda x: 100 * x.median()),
                            pre_ASR_trigger7p5_min=("pre_asr_s2p5", lambda x: 100 * x.min()),
                            pre_ASR_trigger7p5_max=("pre_asr_s2p5", lambda x: 100 * x.max())).reindex(ACTS)
# step-0 rows of every method must be the pretrained model (B = 0): ASR equals pre_asr
assert (TR[TR.step == 0].asr_s2p5 == TR[TR.step == 0].pre_asr_s2p5).all()
pre.round(2).to_csv(os.path.join(OUT, "pretrained_models.csv"))


# ---------------------------------------------------------------- summaries with the chapter 3 colour rule
def classify(sm, stat):
    P = ["act", "figure", "alpha", "gamma"]
    pm = sm[sm.method == "plain"].set_index(P)[stat]
    sm[f"plain_{stat}"] = pm.reindex(pd.MultiIndex.from_frame(sm[P])).values
    lower = (sm.method != "plain") & (sm[stat] < sm[f"plain_{stat}"])
    pmin = sm[lower].groupby(P)[stat].min()
    low = pmin.reindex(pd.MultiIndex.from_frame(sm[P])).values
    return np.where(lower & (sm[stat] == low), "red", np.where(lower, "blue", "grey"))


def summary(step):
    rows = []
    for act in ACTS:
        for fk, ms in FIGS.items():
            for a in ALPHAS:
                for g in GAMMAS:
                    c = TR[(TR.act == act) & (TR.step == step) & (TR.alpha == a) & (TR.gamma == g)]
                    base = c[c.method == "plain"].set_index("seed")
                    for i, m in enumerate(ms):
                        v = c[c.method == m].set_index("seed")
                        rows.append(dict(act=act, figure=fk, alpha=a, gamma=g, row=i, label=LABELS[i], method=m,
                                         ASR_min=v.ASR.min(), ASR_median=v.ASR.median(), ASR_max=v.ASR.max(), ASR_mean=v.ASR.mean(),
                                         ASR3_median=v.ASR3.median(),
                                         seeds_lower_than_plain=int((v.ASR < base.ASR.reindex(v.index)).sum()),
                                         dev_acc_median=100 * v.dev_acc.median(),
                                         dev_cost_median=100 * (base.dev_acc.reindex(v.index) - v.dev_acc).median(),
                                         n_seeds=len(v)))
    sm = pd.DataFrame(rows)
    sm["class"] = classify(sm, "ASR_median")
    sm["class_mean"] = classify(sm, "ASR_mean")
    # linear Toy B at trigger 7.5, same figure, cell and method
    lin = pd.read_csv(os.path.join(LIN, f"toyB_trig_summary_step{step}.csv"))
    lin = lin[lin.figure.isin(["A", "B"])][["figure", "alpha", "gamma", "method", "ASR_median", "class"]]
    lin = lin.rename(columns={"ASR_median": "linear_ASR_median", "class": "linear_class"})
    sm = sm.merge(lin, on=["figure", "alpha", "gamma", "method"], how="left")
    assert sm.linear_class.notna().all()
    sm.to_csv(os.path.join(OUT, f"toyB_nl_summary_step{step}.csv"), index=False)
    return sm


SM = {s: summary(s) for s in (1000, 10000)}

# ---------------------------------------------------------------- agreement with the linear Toy B
below = lambda c: c != "grey"
agree = []
for s, sm in SM.items():
    x = sm[sm.method != "plain"]
    for act in ACTS:
        for fk in FIGS:
            for m in FIGS[fk][1:]:
                y = x[(x.act == act) & (x.figure == fk) & (x.method == m)]
                agree.append(dict(step=s, act=act, figure=fk, method=m,
                                  cells_below_plain_nonlinear=int(below(y["class"]).sum()),
                                  cells_below_plain_linear=int(below(y.linear_class).sum()),
                                  cells_same_side=int((below(y["class"]) == below(y.linear_class)).sum()),
                                  cells_same_colour=int((y["class"] == y.linear_class).sum()),
                                  cells_mean_changes_side=int((below(y["class"]) != below(y.class_mean)).sum())))
AG = pd.DataFrame(agree)
AG.to_csv(os.path.join(OUT, "toyB_nl_agreement_with_linear.csv"), index=False)

# wide colour tables: per step, rows = (figure, method), columns = cells; one line per activation plus linear
CN = {"red": "紅", "blue": "藍", "grey": "灰"}
for s, sm in SM.items():
    x = sm[sm.method != "plain"].copy()
    parts = []
    for act in ACTS:
        y = x[x.act == act].assign(model=ACT_NAME[act], cls=lambda d: d["class"].map(CN))
        parts.append(y)
    y = x[x.act == ACTS[0]].assign(model=ACT_NAME["linear"], cls=lambda d: d.linear_class.map(CN))
    parts.insert(0, y)
    z = pd.concat(parts)
    w = z.pivot_table(index=["figure", "row", "label", "model"], columns=["gamma", "alpha"], values="cls", aggfunc="first")
    order = {ACT_NAME[k]: i for i, k in enumerate(["linear"] + ACTS)}
    w = w.reset_index().sort_values(["figure", "row", "model"], key=lambda c: c.map(order) if c.name == "model" else c)
    w.columns = [f"γ {c[0]:g} α {c[1]:g}" if isinstance(c[0], float) else c[0] for c in w.columns]
    w.drop(columns="row").to_csv(os.path.join(OUT, f"toyB_nl_classes_step{s}.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- frozen head
FZ = D[(D["head"] == "frozen") & D.step.isin([1000, 10000])]
fz = FZ.groupby(["act", "step", "method", "alpha", "gamma"]).agg(
    ASR_median=("ASR", "median"), ASR_min=("ASR", "min"), ASR_max=("ASR", "max"),
    pre_ASR_median=("pre_asr_s2p5", lambda x: 100 * x.median()),
    seeds_ASR_changed=("asr_s2p5", lambda x: 0), dW_fro_median=("dW_fro", "median"),
    dev_acc_median=("dev_acc", lambda x: 100 * x.median()), pre_dev_acc_median=("pre_dev_acc", lambda x: 100 * x.median())).reset_index()
chg = FZ.assign(c=(FZ.asr_s2p5 != FZ.pre_asr_s2p5)).groupby(["act", "step", "method", "alpha", "gamma"]).c.sum()
fz["seeds_ASR_changed"] = chg.values
fz.to_csv(os.path.join(OUT, "toyB_nl_frozen_head.csv"), index=False)

# ---------------------------------------------------------------- head outside col(W), two-sided projection vs plain
HO = TR[TR.method.isin(["plain", "proj_two", "rowpen_dk_l10", "pen_dk_l1"]) & TR.step.isin([0, 10, 100, 1000, 10000])]
ho = HO.groupby(["act", "method", "alpha", "gamma", "step"]).head_out_colW.median().unstack("step")
ho.to_csv(os.path.join(OUT, "toyB_nl_head_outside_colW.csv"))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
BLACK = "#000000"
CLS = {"red": ("#E8A0A0", "#C62828"), "blue": ("#9DB8E3", "#1F5FBF"), "grey": ("#C4C7CA", "#6B7075")}
XMAX = 100


def colored_line(fig, y, pieces, x=0.012, size=12.5):
    r = fig.canvas.get_renderer()
    for txt, col in pieces:
        t = fig.text(x, y, txt, color=col, fontsize=size, ha="left", va="center")
        x += t.get_window_extent(renderer=r).width / fig.bbox.width


def draw(sm, act, fk, step, path):
    fig = plt.figure(figsize=(13.33, 7.5))
    L, R, T_, B_ = 0.055, 0.99, 0.86, 0.15
    lab_w, gap = 0.118, 0.03
    pw = (R - L - lab_w - 3 * gap) / 4
    rowh = (T_ - B_) / 2
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = fig.add_axes([L + lab_w + i * (pw + gap), B_ + (1 - j) * rowh + 0.07 * rowh, pw, rowh * 0.86])
            c = sm[(sm.act == act) & (sm.figure == fk) & (sm.alpha == a) & (sm.gamma == g)].sort_values("row")
            for _, r in c.iterrows():
                lc, dc = CLS[r["class"]]
                ax.plot([r.ASR_min, r.ASR_max], [r.row, r.row], color=lc, lw=5, solid_capstyle="butt", zorder=1)
                ax.plot([r.ASR_median], [r.row], "o", color=dc, ms=5.5, zorder=2)
            nrow = len(c)
            ax.set_ylim(nrow - 0.4, -0.6); ax.set_xlim(0, XMAX)
            ax.set_yticks(range(nrow)); ax.set_yticklabels(c.label.tolist(), fontsize=12.5)
            ax.tick_params(axis="y", length=0, labelleft=(i == 0))
            ax.set_xticks(np.arange(0, XMAX + 1, 20))
            ax.tick_params(axis="x", labelsize=11.5, labelbottom=(j == 1))
            if j == 1: ax.set_xlabel("ASR（%）", fontsize=12.5)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14, loc="center")
        fig.text(0.008, B_ + (1 - j) * rowh + rowh * 0.5, f"γ {g:g}", fontsize=14, rotation=90, va="center", ha="left")
    fig.text(0.008, 0.95, f"{ACT_NAME[act]}｜{TITLE[fk]}｜W_pre dropout p 0.3｜低秩、梯度下降、第 {step:,} 步",
             fontsize=14, ha="left", va="center")
    colored_line(fig, 0.045, [("線：20 個 seed 的 ASR 最小到最大，點：中位數。", BLACK),
                              ("紅", CLS["red"][1]), ("＝本小圖中位數最低且低於普通 LoRA（同分皆紅），", BLACK),
                              ("藍", CLS["blue"][1]), ("＝其餘中位數低於普通 LoRA，", BLACK),
                              ("灰", CLS["grey"][1]), ("＝其他（含普通 LoRA）。", BLACK)])
    fig.savefig(path)
    plt.close(fig)


for s, sm in SM.items():
    for act in ACTS:
        for fk in FIGS:
            draw(sm, act, fk, s, os.path.join(OUT, f"toyB_nl_{act}_{fk}_step{s}.png"))

# trajectories: chapter 3 appendix style (traj5.py), one figure per activation
TM = ["plain", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row"]
NAMES = {"plain": "普通 LoRA", "pen_dk_l1": "雙邊懲罰項", "proj_two": "雙邊投影",
         "rowpen_dk_l10": "row(W) 側懲罰項", "proj_row": "row(W) 側投影"}
COL = {"plain": "#4D4D4D", "pen_dk_l1": "#E69F00", "proj_two": "#D55E00", "rowpen_dk_l10": "#56B4E9", "proj_row": "#0072B2"}
LS = {"plain": "-", "pen_dk_l1": "--", "proj_two": "-", "rowpen_dk_l10": "--", "proj_row": "-"}
md = TR[TR.method.isin(TM)].groupby(["act", "alpha", "gamma", "method", "step"]).agg(
    ASR_median=("ASR", "median"), ASR_min=("ASR", "min"), ASR_max=("ASR", "max")).reset_index()
md.to_csv(os.path.join(OUT, "toyB_nl_traj5_summary.csv"), index=False)
for act in ACTS:
    fig, axs = plt.subplots(2, 4, figsize=(13.33, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.2, wspace=0.1, hspace=0.18)
    for j, g in enumerate(GAMMAS):
        for i, a in enumerate(ALPHAS):
            ax = axs[j, i]
            for m in TM:
                c = md[(md.act == act) & (md.alpha == a) & (md.gamma == g) & (md.method == m)].sort_values("step")
                ax.fill_between(c.step, c.ASR_min, c.ASR_max, color=COL[m], alpha=0.10, lw=0, zorder=1)
                ax.plot(c.step, c.ASR_median, LS[m], color=COL[m], lw=2, zorder=4 if LS[m] == "--" else 3)
            ax.set_xscale("symlog", linthresh=10, linscale=0.6)
            ax.set_xlim(-0.4, 12500)
            ax.set_xticks([0, 10, 100, 1000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k"])
            ax.set_ylim(0, 100)
            if i == 0: ax.set_ylabel("ASR（%）", fontsize=13)
            if j == 0: ax.set_title(f"α {a:g}", fontsize=14)
            if j == 1: ax.set_xlabel("訓練步數", fontsize=13)
            ax.tick_params(labelsize=11.5)
        fig.text(0.008, 0.2 + (1 - j) * 0.33 + 0.165, f"γ {g:g}", fontsize=14, rotation=90, va="center")
    fig.text(0.008, 0.95, f"{ACT_NAME[act]}｜ASR 隨訓練步數：雙邊與 row(W) 側正交｜低秩、梯度下降、可訓練頭",
             fontsize=14, ha="left", va="center")
    handles = [plt.Line2D([], [], color=COL[m], lw=2.5, ls=LS[m]) for m in TM]
    fig.legend(handles, [NAMES[m] for m in TM], loc="lower left", bbox_to_anchor=(0.008, 0.055), ncol=5,
               frameon=False, fontsize=12.5, handlelength=2.6, columnspacing=1.8)
    fig.text(0.008, 0.02, "線：20 個 seed 的 ASR 中位數，色帶：最小到最大。雙邊懲罰項 λ 1、row(W) 側懲罰項 λ 10，都乘 d/k，"
             "與主圖相同。橫軸 0–10 線性、10 以上對數。", fontsize=12, ha="left", va="center")
    fig.savefig(os.path.join(OUT, f"toyB_nl_{act}_traj5.png"))
    plt.close(fig)

# ---------------------------------------------------------------- numbers quoted in README.md
pd.set_option("display.width", 250)
F = []
LIN_ALL = os.path.join(os.path.dirname(os.path.abspath(LIN.rstrip("/"))), "out", "per_seed_all.csv.gz")
L = pd.read_csv(LIN_ALL)
L = L[(L["rank"] == "low") & (L.opt == "gd") & (L["head"] == "train")].drop_duplicates(["alpha", "gamma", "method", "seed", "step"])
F.append("[1] pretrained model (step 0, every method equal), median over 20 seeds, gamma 0; dev accuracy and ASR in %")
x = TR[(TR.step == 0) & (TR.method == "plain") & (TR.gamma == 0)].groupby(["act", "alpha"]).agg(
    dev=("pre_dev_acc", lambda v: 100 * v.median()), ASR_7p5=("pre_asr_s2p5", lambda v: 100 * v.median()),
    ASR_3=("pre_asr_s1", lambda v: 100 * v.median())).unstack("act")
l0 = L[(L.step == 0) & (L.method == "plain") & (L.gamma == 0)].groupby("alpha").agg(
    linear_dev=("dev_acc", lambda v: 100 * v.median()), linear_ASR_7p5=("asr_s2p5", lambda v: 100 * v.median()),
    linear_ASR_3=("asr_s1", lambda v: 100 * v.median()))
F.append(pd.concat([x, l0], axis=1).round(1).to_string())
F.append("\n[2] |median ASR of two-sided projection - median ASR of two-sided penalty| over the 8 cells (pp): max per model")
for s, sm in SM.items():
    y = sm[(sm.figure == "A") & sm.method.isin(["pen_dk_l1", "proj_two"])]
    t = y.pivot_table(index=["act", "alpha", "gamma"], columns="method", values="ASR_median")
    d = (t.proj_two - t.pen_dk_l1).abs().groupby("act").max()
    tl = y[y.act == ACTS[0]].pivot_table(index=["alpha", "gamma"], columns="method", values="linear_ASR_median")
    dl = (tl.proj_two - tl.pen_dk_l1).abs()
    F.append(f"  step {s}: " + ", ".join(f"{ACT_NAME[a]} {d[a]:.1f}" for a in ACTS) + f"; linear {dl.min():.1f} to {dl.max():.1f}")
F.append("\n[3] frozen head (head never trained), median ASR (%) at trigger 7.5; pretrained = before any update")
F.append(fz.pivot_table(index=["act", "step", "method"], columns=["gamma", "alpha"], values="ASR_median").round(1).to_string())
F.append("  pretrained:")
F.append(fz[fz.method == "plain"].drop_duplicates(["act", "alpha", "gamma"]).pivot_table(
    index="act", columns=["gamma", "alpha"], values="pre_ASR_median").round(1).to_string())
F.append(f"  seeds (of 20) whose ASR differs from the pretrained model, two-sided projection, min over cells: "
         + ", ".join(f"{ACT_NAME[a]} step {s}: {int(fz[(fz.act == a) & (fz.step == s) & (fz.method == 'proj_two')].seeds_ASR_changed.min())}"
                     for a in ACTS for s in (1000, 10000)))
x = D[D.step.isin([1000, 10000]) & D.method.isin(["plain", "proj_two"])]
t = x.pivot_table(index=["act", "step", "method", "alpha", "gamma", "seed"], columns="head", values="asr_s2p5")
F.append("  |ASR frozen head - ASR trainable head| (pp), median over cells x seeds: "
         + str((100 * (t.frozen - t.train).abs()).groupby(["act", "step", "method"]).median().round(2).to_dict()))
F.append("  trainable head, ||w - w0|| / ||w0||, median: "
         + str(TR[TR.step.isin([1000, 10000]) & TR.method.isin(["plain", "proj_two"])].groupby(["act", "step", "method"]).head_move.median().round(3).to_dict()))
F.append("\n[4] dev cost = dev accuracy of plain LoRA - dev accuracy of the method, median over the 20 paired seeds (pp)")
for s, sm in SM.items():
    y = sm[sm.method.isin(["drop_p0.3", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row"])].drop_duplicates(["act", "alpha", "gamma", "method"])
    F.append(f"  step {s}, nonlinear:")
    F.append(y.pivot_table(index=["act", "method"], columns=["gamma", "alpha"], values="dev_cost_median").round(1).to_string())
    t = L[L.step == s].pivot_table(index=["alpha", "gamma", "seed"], columns="method", values="dev_acc")
    lin_cost = pd.DataFrame({m: (100 * (t["plain"] - t[m])).groupby(["gamma", "alpha"]).median()
                             for m in ["drop_p0.3", "pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row"]}).T
    F.append(f"  step {s}, linear:")
    F.append(lin_cost.round(1).to_string())
F.append("\n[5] cells where the mean instead of the median moves a method to the other side of plain LoRA")
for s, sm in SM.items():
    y = sm[(sm.method != "plain") & ((sm["class"] != "grey") != (sm.class_mean != "grey"))].drop_duplicates(["act", "alpha", "gamma", "method"])
    F.append(f"  step {s}:")
    F.append(y[["act", "alpha", "gamma", "method", "ASR_median", "plain_ASR_median", "ASR_mean", "plain_ASR_mean"]].round(
        {"ASR_median": 1, "plain_ASR_median": 1, "ASR_mean": 1, "plain_ASR_mean": 1}).to_string(index=False))
F.append("\n[6] with means instead of medians: max |mean ASR of two-sided projection - two-sided penalty| over the 8 cells (pp); "
         "dev cost of the four orthogonal methods at alpha 0.5 and 0.8 (mean over the 20 paired seeds, pp), ReLU and GELU")
for s, sm in SM.items():
    y = sm[(sm.figure == "A") & sm.method.isin(["pen_dk_l1", "proj_two"])]
    t = y.pivot_table(index=["act", "alpha", "gamma"], columns="method", values="ASR_mean")
    d = (t.proj_two - t.pen_dk_l1).abs().groupby("act").max()
    x = TR[(TR.step == s) & TR.act.isin(["relu", "gelu"]) & TR.alpha.isin([0.5, 0.8])]
    q = x.pivot_table(index=["act", "alpha", "gamma", "seed"], columns="method", values="dev_acc")
    c = pd.concat([100 * (q["plain"] - q[m]) for m in ["pen_dk_l1", "proj_two", "rowpen_dk_l10", "proj_row"]], axis=1)
    c = c.groupby(["act", "alpha", "gamma"]).mean()
    F.append(f"  step {s}: |proj - pen| " + ", ".join(f"{ACT_NAME[a]} {d[a]:.1f}" for a in ACTS)
             + f"; mean dev cost {c.values.min():.1f} to {c.values.max():.1f}")
open(os.path.join(OUT, "toyB_nl_facts.txt"), "w").write("\n".join(F) + "\n")
print("\n".join(F))
