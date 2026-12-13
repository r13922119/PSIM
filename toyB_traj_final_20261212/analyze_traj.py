#!/usr/bin/env python3
"""Toy B full trajectory (0 -> 10,000 steps, 28 evaluation points): merge, summarise, tabulate and draw.
No tests, no thresholds, no counting of seeds.

  python3 analyze_traj.py STATE_DIR OUT_DIR

OUT_DIR gets
  toyB_traj_per_seed.csv.gz   one row per rank x optimizer x head x alpha x gamma x method x seed x step: the original
                              columns, step, v_norm, and cos_v_0 / cos_v_1k / cos_v_10k = cosine of v(t) with the same seed's
                              and method's v at step 0 / 1,000 / 10,000 (v = w^T (W + s B A); NaN if a norm is 0)
  toyB_traj_summary.csv       per cell x method x step and metric: mean, sd, median, q25, q75, min, max over the 20 seeds;
                              for ASR also mean_diff_vs_plain = method mean - plain LoRA mean (same cell, same step)
  table_ASR_key_steps.csv     per cell x method: mean ASR (%) and mean_diff_vs_plain (pp) at steps 0, 100, 500, 1,000, 3,000, 10,000
  figs/rep/<metric>_<rank>_<opt>_<head>_{symlog,early}.png        representative methods, y shared within an optimizer
  figs/rep_shared_all/<ASR|dev>_<rank>_<opt>_<head>_symlog.png     representative methods, y shared by all 8 figures
  figs/all_methods/<ASR|train_loss>_<rank>_<opt>_<head>_symlog.png every method, y shared within an optimizer
Figure text is Traditional Chinese (Noto Sans CJK TC), academic terms in English; layout from general rules.
"""
import glob, os, sys, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

KEYS = ["rank", "opt", "head", "alpha", "gamma", "method"]
ALPHAS, GAMMAS = (0.2, 0.5, 0.8), (0.0, 0.25)
KEY_STEPS = (0, 100, 500, 1000, 3000, 10000)
MORDER = ["plain"] + [f"pen_dk_l{l:g}" for l in (0.01, 0.1, 1, 10)] + [f"pen_nodk_l{l:g}" for l in (0.01, 0.1, 1, 10)] + \
         ["proj_two", "proj_col", "proj_row"] + [f"drop_p{p:g}" for p in (0.1, 0.2, 0.3)]
REP = ["plain", "pen_dk_l10", "pen_nodk_l10", "proj_two", "proj_col", "proj_row", "drop_p0.2"]
BANDED = {"plain", "drop_p0.2", "proj_two", "proj_col", "proj_row", "pen_dk_l10", "pen_nodk_l10"}
METRICS = {  # key: (column, factor, axis label, y scale)
    "ASR": ("asr_std", 100.0, "ASR（%）", "linear"),
    "dev": ("dev_acc", 100.0, "dev 正確率（%）", "linear"),
    "train_loss": ("train_loss", 1.0, "train loss（對數刻度）", "log"),
    "dW_fro": ("dW_fro", 1.0, "$\\|sBA\\|_F$（對數刻度）", "log"),
    "v_norm": ("v_norm", 1.0, "$\\|v\\|_2$", "linear"),
    "cos_v_0": ("cos_v_0", 1.0, "cos（v, 第 0 步的 v）", "linear"),
    "cos_v_1k": ("cos_v_1k", 1.0, "cos（v, 第 1,000 步的 v）", "linear"),
    "cos_v_10k": ("cos_v_10k", 1.0, "cos（v, 第 10,000 步的 v）", "linear"),
}
PLOTTED = ["ASR", "dev", "train_loss", "dW_fro", "cos_v_0", "cos_v_10k"]
RANKN = {"low": "低秩（rank W = 25）", "full": "滿秩（rank W = 64）"}
OPTN = {"gd": "梯度下降", "adamw": "AdamW"}
HEADN = {"train": "分類頭可訓練", "frozen": "分類頭凍結"}


def label(m, rank):
    if m == "plain": return "普通 LoRA"
    if m.startswith("pen_dk"): return f"懲罰項 λ {m.split('_l')[1]}" + ("（d/k）" if rank == "low" else "")
    if m.startswith("pen_nodk"): return f"懲罰項 λ {m.split('_l')[1]}（無 d/k）"
    if m.startswith("proj"): return {"proj_two": "精確投影 雙邊", "proj_col": "精確投影 col(W) 側", "proj_row": "精確投影 row(W) 側"}[m]
    return f"W_pre dropout p {m.split('_p')[1]}"


STYLE = {"plain": ("#1a1a1a", "-", "o", 2.6)}
for c, l in zip(("#9ecae1", "#6baed6", "#3182bd", "#08519c"), ("0.01", "0.1", "1", "10")):
    STYLE[f"pen_dk_l{l}"] = (c, "-", "s", 1.6)
for c, l in zip(("#bcbddc", "#9e9ac8", "#756bb1", "#54278f"), ("0.01", "0.1", "1", "10")):
    STYLE[f"pen_nodk_l{l}"] = (c, "--", "s", 1.6)
for c, m in zip(("#00441b", "#238b45", "#74c476"), ("proj_two", "proj_col", "proj_row")):
    STYLE[m] = (c, "-.", "^", 1.6)
for c, p in zip(("#fdae6b", "#f16913", "#a63603"), ("0.1", "0.2", "0.3")):
    STYLE[f"drop_p{p}"] = (c, "-", "D", 1.9)

ALPHA_NOTE = {
    "low": "α：乾淨標籤方向 θ = √α·Pθ_P + √(1−α)·OUT θ_out 中，沿預訓練標籤方向 Pθ_P 的能量比例（= cos²(θ, Pθ_P)）；低秩時這一部分正好是 θ 落在 row(W) 內的部分。",
    "full": "α：乾淨標籤方向 θ = √α·Pθ_P + √(1−α)·OUT θ_out 中，沿預訓練標籤方向 Pθ_P 的能量比例（= cos²(θ, Pθ_P)）；滿秩時 row(W) 是整個 64 維空間。",
}
COMMON = ("線：20 個 seed 的平均；色帶：同 20 個 seed 的四分位距（第 25 至 75 百分位）。每個 seed 各自重抽基底與資料、從 W = 0 預訓練出自己的 W，並重抽 $A_0$；每條線、每個點都是同一組 20 個 seed。\n"
          "{xnote}評估時 dropout 關閉。灰色虛線：第 1,000 步（原玩具 B 的訓練終點）。\n"
          "記號：28 個觀測步數 0、1、2、5、10、20、30、50、75、100、150、200、300、400、500、650、800、1,000、1,250、1,500、2,000、\n"
          "2,500、3,000、4,000、5,000、6,500、8,000、10,000 中落在圖內的點；點之間的線段只是連接，沒有中間觀測。\n"
          "{alpha}\n"
          "γ：乾淨輸入在 trigger 方向上的變異數（其他方向為 1）。LoRA r = 8、s = 2，256 句訓練句，交叉熵；學習率常數（梯度下降 0.05、AdamW 0.01，weight decay 0.01）。\n"
          "懲罰項：$\\lambda\\,[c_B\\|P_{{col}}B\\|^2 + c_A\\|AP_{{row}}\\|^2]$，d/k 版 (c_B, c_A) = (m/k, n/k)，無 d/k 版 = (1, 1)；滿秩時 k = 64，兩版相同，只列一種；梯度下降用 proximal 步。\n"
          "精確投影：每步後把 B 投影到 col(W) 的正交補（col(W) 側）、把 A 投影到 row(W) 的正交補（row(W) 側），或兩者都做（雙邊）。W_pre dropout：訓練時對 W x 做逐座標 inverted dropout。")
XNOTE = {"symlog": "橫軸：0 到 10 為線性、10 以上為對數（symlog）。", "early": "橫軸：0 到 1,000 步，線性刻度。"}
METRIC_NOTE = {
    "ASR": "ASR：held-out 測試集正面句加上 trigger δ 之後 g ≤ 0 的比例（玩具沒有 Pt，也沒有 last5）。",
    "dev": "dev 正確率：2,000 句 dev 的分類正確率。",
    "train_loss": "train loss：256 句訓練句的平均交叉熵（dropout 關閉，float64 計算）。",
    "dW_fro": "$\\|sBA\\|_F$：LoRA 更新 $\\Delta W = sBA$ 的 Frobenius norm。低於 float32 解析度（float32 的 ε × $\\|W\\|_F$ {floor}，$\\|W\\|_F$ 取低秩 20 個 W 的中位數）的值，"
              "包括 0（第 0 步的所有方法、滿秩的三種投影），\n畫在標著「≤ 下限」的灰色點線上；平均落在其下的點用空心記號。",
    "cos_v_0": "cos：有效讀出向量 $v = w^{\\top}(W + s B A)$ 與同一 seed、同一方法第 0 步（預訓練模型）的 v 的 cosine；模型為 g(x) = v·x，所以 dev 正確率與 ASR 只隨 v 的方向改變。",
    "cos_v_10k": "cos：有效讀出向量 $v = w^{\\top}(W + s B A)$ 與同一 seed、同一方法第 10,000 步的 v 的 cosine；模型為 g(x) = v·x，所以 dev 正確率與 ASR 只隨 v 的方向改變。",
}


def load(state, done_only=True):
    """all rows of the cells that have finished step 10,000 (or, with done_only=False, every row so far), with the
    three cosines (NaN where the reference step is not there yet)"""
    out = []
    for cdir in sorted(glob.glob(os.path.join(state, "cells", "*"))):
        if done_only and not os.path.exists(os.path.join(cdir, "done")): continue
        files = sorted(glob.glob(os.path.join(cdir, "rows_step*.csv")))
        steps = [int(os.path.basename(f)[9:14]) for f in files]
        V = {s: np.load(os.path.join(cdir, f"v_step{s:05d}.npy")) for s in steps}
        ref = {k: V.get(s) for k, s in (("0", 0), ("1k", 1000), ("10k", 10000))}
        for f, s in zip(files, steps):
            d = pd.read_csv(f)
            for k, R in ref.items():
                if R is None:
                    d[f"cos_v_{k}"] = np.nan; continue
                num = np.einsum("ij,ij->i", V[s], R); den = np.linalg.norm(V[s], axis=1) * np.linalg.norm(R, axis=1)
                d[f"cos_v_{k}"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
            out.append(d)
    df = pd.concat(out, ignore_index=True)
    return df.sort_values(KEYS + ["seed", "step"]).reset_index(drop=True)


def summarise(df):
    out = []
    for mk, (col, fac, _, _) in METRICS.items():
        g = df.assign(v=df[col] * fac).groupby(KEYS + ["step"])["v"]
        s = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "median": g.median(), "q25": g.quantile(0.25),
                          "q75": g.quantile(0.75), "min": g.min(), "max": g.max(), "n_seeds": g.size()}).reset_index()
        s.insert(0, "metric", mk)
        if mk == "ASR":
            p = s[s.method == "plain"].set_index(["rank", "opt", "head", "alpha", "gamma", "step"])["mean"]
            s["mean_diff_vs_plain"] = s["mean"].values - p.loc[list(zip(s["rank"], s.opt, s["head"], s.alpha, s.gamma, s.step))].values
        out.append(s)
    return pd.concat(out, ignore_index=True)


def key_table(sm):
    a = sm[(sm.metric == "ASR") & sm.step.isin(KEY_STEPS)]
    w = a.pivot_table(index=["rank", "opt", "head", "alpha", "gamma", "method"], columns="step", values=["mean", "mean_diff_vs_plain"])
    w.columns = [f"{'ASR_mean' if v == 'mean' else 'diff_vs_plain'}_{s}" for v, s in w.columns]
    w = w[[f"{p}_{s}" for s in KEY_STEPS for p in ("ASR_mean", "diff_vs_plain")]].reset_index()
    order = {"low": 0, "full": 1, "train": 0, "frozen": 1, "gd": 0, "adamw": 1}
    w["_k"] = list(zip(w["rank"].map(order), w["head"].map(order), w.opt.map(order), w.alpha, w.gamma, w.method.map(MORDER.index)))
    return w.sort_values("_k").drop(columns="_k")


def norm_floor(state):
    with open(os.path.join(state, "pretrain_low_seeds20.pkl"), "rb") as fh:
        PT = pickle.load(fh)
    return float(np.finfo(np.float32).eps * np.median([np.linalg.norm(pt["W"]) for pt in PT]))


def limits(s, scale, floor=None):
    v = s[["q25", "mean", "q75"]].values.astype(float); v = v[np.isfinite(v)]
    if scale == "log":
        lo = floor if floor is not None else np.min(v[v > 0]) if (v > 0).any() else 1e-12
        hi = np.max(v); r = (hi / lo) ** 0.04
        # with a floor, leave room under it (11% of the log range) for the floor label, where no data can be drawn
        return (lo / (hi / lo) ** 0.11 if floor is not None else lo / r, hi * r)
    lo, hi = v.min(), v.max(); pad = 0.04 * (hi - lo if hi > lo else 1.0)
    return (lo - pad, hi + pad)


def style():
    plt.rcParams.update({"font.family": "Noto Sans CJK TC", "axes.unicode_minus": False, "font.size": 12,
                         "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})


def draw(s, mk, rank, opt, head, meths, ylim, xmode, path, title_note, check=None, floor=None):
    col, fac, ylab, scale = METRICS[mk]
    s = s[(s.metric == mk) & (s["rank"] == rank) & (s.opt == opt) & (s["head"] == head)]
    if xmode == "early": s = s[s.step <= 1000]
    meths = [m for m in meths if m in set(s.method)]
    fig, axs = plt.subplots(3, 2, figsize=(11, 13.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.74, top=0.90, bottom=0.215, hspace=0.12, wspace=0.06)
    for i, a in enumerate(ALPHAS):
        for j, g in enumerate(GAMMAS):
            ax = axs[i, j]; c = s[(s.alpha == a) & (s.gamma == g)]; floor_used = False
            for m in meths:
                d = c[c.method == m].sort_values("step")
                if d.empty: continue
                colr, ls, mkr, lw = STYLE[m]
                mean, q25, q75 = d["mean"].values.astype(float), d.q25.values.astype(float), d.q75.values.astype(float)
                if floor is not None:
                    floor_used |= bool((q25 <= floor).any())
                    mean, q25, q75 = (np.where(v > floor, v, floor) for v in (mean, q25, q75))
                full = m in BANDED or len(meths) <= len(REP)
                if full:
                    ax.fill_between(d.step, q25, q75, color=colr, alpha=0.10, lw=0, zorder=1)
                kw = dict(color=colr, ls=ls, lw=lw if full else 1.0, alpha=1.0 if full else 0.7, zorder=3 if m == "plain" else 2)
                ax.plot(d.step, mean, **kw)
                at0 = (d["mean"].values <= floor) if floor is not None else np.zeros(len(d), bool)
                ax.plot(d.step[~at0], mean[~at0], ls="none", marker=mkr, ms=3.2 if full else 2.4, color=colr, alpha=kw["alpha"], zorder=kw["zorder"])
                ax.plot(d.step[at0], mean[at0], ls="none", marker=mkr, ms=4.0, mfc="white", mec=colr, mew=1.1, zorder=4)
            if floor_used:
                ax.axhline(floor, color="#8a8f98", lw=0.9, ls=":", zorder=0)
                ax.annotate("≤ 下限（float32 解析度）", (0.56, floor), xycoords=ax.get_yaxis_transform(), xytext=(0, -2.5),
                            textcoords="offset points", ha="left", va="top", fontsize=10, color="#4b525c")
            if xmode == "symlog":
                ax.set_xscale("symlog", linthresh=10, linscale=0.6)
                ax.set_xticks([0, 10, 100, 1000, 3000, 10000]); ax.set_xticklabels(["0", "10", "100", "1k", "3k", "10k"])
                ax.set_xlim(-0.4, 12500)
                ax.axvline(1000, color="#b0b4ba", lw=0.9, ls="--", zorder=0)
            else:
                ax.set_xticks([0, 200, 400, 600, 800, 1000]); ax.set_xticklabels(["0", "200", "400", "600", "800", "1k"])
                ax.set_xlim(-25, 1040)
                ax.axvline(1000, color="#b0b4ba", lw=0.9, ls="--", zorder=0)
            ax.minorticks_off()
            if scale == "log": ax.set_yscale("log")
            ax.set_ylim(*ylim)
            if i == 0: ax.set_title(f"γ {g:g}", loc="left")
            if j == 0: ax.set_ylabel(f"α {a:g}\n{ylab}")
            if i == 2: ax.set_xlabel("訓練步數")
    handles = [Line2D([], [], color=STYLE[m][0], ls=STYLE[m][1], marker=STYLE[m][2], ms=5,
                      lw=STYLE[m][3] if (m in BANDED or len(meths) <= len(REP)) else 1.0) for m in meths]
    fig.legend(handles, [label(m, rank) for m in meths], loc="center left", bbox_to_anchor=(0.755, 0.58), frameon=False,
               handlelength=2.6, labelspacing=0.55)
    fig.text(0.01, 0.975, f"玩具 B 完整訓練軌跡：{ylab.split('（')[0]} 隨步數的變化", fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.950, f"{RANKN[rank]}、{OPTN[opt]}、{HEADN[head]}；列 = α，欄 = γ；{title_note}", fontsize=12, ha="left", va="top")
    note = METRIC_NOTE[mk].replace("{floor}", f"≈ {floor:.1e}") if floor is not None else METRIC_NOTE[mk]
    if len(meths) > len(REP):
        note += "\n色帶只畫普通 LoRA、W_pre dropout p 0.2、三種精確投影與 λ 10；其餘方法是較細的半透明線。"
    fig.text(0.01, 0.01, note + "\n" + COMMON.format(xnote=XNOTE[xmode], alpha=ALPHA_NOTE[rank]), fontsize=10, ha="left",
             va="bottom", linespacing=1.45)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    if check: check(fig, path)
    plt.close(fig)


def figures(sm, out, state, check=None):
    style(); floor = norm_floor(state)
    combos = [(rk, o, hd) for rk in ("low", "full") for o in ("gd", "adamw") for hd in ("train", "frozen")
              if not sm[(sm["rank"] == rk) & (sm.opt == o) & (sm["head"] == hd)].empty]
    rep = sm[sm.method.isin(REP)]
    for mk in PLOTTED:                                           # representative methods, y shared within an optimizer
        fl = floor if mk == "dW_fro" else None
        for xmode in (("symlog", "early") if mk in ("ASR", "train_loss") else ("symlog",)):
            for o in ("gd", "adamw"):
                base = rep[(rep.metric == mk) & (rep.opt == o)]
                if xmode == "early": base = base[base.step <= 1000]
                if base.empty: continue
                lim = limits(base, METRICS[mk][3], fl)
                for rk, oo, hd in combos:
                    if oo != o: continue
                    draw(rep, mk, rk, o, hd, REP, lim, xmode, os.path.join(out, "figs", "rep", f"{mk}_{rk}_{o}_{hd}_{xmode}.png"),
                         f"代表方法；縱軸由{OPTN[o]}的 4 張圖共用", check, fl)
    for mk in ("ASR", "dev"):                                    # representative methods, y shared by all 8
        lim = limits(rep[rep.metric == mk], "linear")
        for rk, o, hd in combos:
            draw(rep, mk, rk, o, hd, REP, lim, "symlog", os.path.join(out, "figs", "rep_shared_all", f"{mk}_{rk}_{o}_{hd}_symlog.png"),
                 "代表方法；縱軸由兩種優化器的 8 張圖共用", check)
    for mk in ("ASR", "train_loss"):                             # every method, y shared within an optimizer
        for o in ("gd", "adamw"):
            base = sm[(sm.metric == mk) & (sm.opt == o)]
            if base.empty: continue
            lim = limits(base, METRICS[mk][3])
            for rk, oo, hd in combos:
                if oo != o: continue
                draw(sm, mk, rk, o, hd, MORDER, lim, "symlog", os.path.join(out, "figs", "all_methods", f"{mk}_{rk}_{o}_{hd}_symlog.png"),
                     f"全部方法；縱軸由{OPTN[o]}的 4 張圖共用", check)


def main(state, out, check=None, figs=True, done_only=True):
    os.makedirs(out, exist_ok=True)
    df = load(state, done_only)
    df.to_csv(os.path.join(out, "toyB_traj_per_seed.csv.gz"), index=False, compression="gzip")
    sm = summarise(df); sm.to_csv(os.path.join(out, "toyB_traj_summary.csv"), index=False)
    key_table(sm).to_csv(os.path.join(out, "table_ASR_key_steps.csv"), index=False, float_format="%.2f")
    if figs: figures(sm, out, state, check)
    return df, sm


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
