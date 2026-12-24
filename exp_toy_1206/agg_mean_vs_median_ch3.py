#!/usr/bin/env python3
"""Ch 3 toys (psi = 75 deg): every seed-aggregated number on the Ch 3 pages and the appendix, three ways (2026-12-23).
  (a) median over the 20 seeds (current deck);  (b) mean over the 20 seeds;
  (c) mean after dropping seeds whose trigger cannot reach the target T at p = 0 (beta stopped at the cap 16384 in calibration).
Only the aggregation across seeds changes; the per-seed numbers are unchanged (tau and g: per seed, median over test positives of
x_p/x_0 - 1; ASR change: ASR_p - ASR_0 of the same seed).
(c) is applied per trigger placement: shared rows drop the seeds whose shared trigger hits the cap, dedicated rows the seeds whose
dedicated trigger hits the cap; g, which does not depend on the placement, follows the placement of the row. Rows with no trigger
(clean accuracy, update ratio, the ReLU sum, sigma'(g)) drop nothing, so (c) = (b) there.
Linear: tau is solved in closed form per seed, every seed hits 20 / 50 / 80 % exactly, so nothing is dropped and (c) = (b).
Usage: python3 agg_mean_vs_median_ch3.py <exp_toy_1206 dir> <extra.npz> <out.md>"""
import sys, os, numpy as np
R, EXTRA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = np.load(os.path.join(R, "results_ch3_psi75", "ch3.npz"))
F = {"ReLU": "ch4_relu_psi75.npz", "GELU": "ch4_gelu_psi75.npz", "tanh": "ch4_tanh_psi75n18s.npz"}
N = {k: np.load(os.path.join(R, "results_ch4", v)) for k, v in F.items()}
E = np.load(EXTRA) if os.path.exists(EXTRA) else None
CAP = 16384.0
rows = []                                   # (section, page, item, unit, a, b, c, dropped list, note)
def ids(m): return [int(i) for i in np.where(m)[0]]
def add(sec, page, item, unit, v, keep=None, note=""):
    v = np.asarray(v, float); keep = np.ones(len(v), bool) if keep is None else keep
    rows.append((sec, page, item, unit, np.median(v), v.mean(), v[keep].mean(), ids(~keep), note))
def addcount(sec, page, item, up, keep):
    up = np.asarray(up, bool)
    rows.append((sec, page, item, "count", f"{up.sum()}/{len(up)}", f"{up.sum()}/{len(up)}", f"{up[keep].sum()}/{keep.sum()}", ids(~keep), ""))
def addraw(sec, page, item, unit, a, b, c, dropped, note=""): rows.append((sec, page, item, unit, a, b, c, dropped, note))

# ---------------- linear (5/21, 6/21, 7/21, 21/21)
S = "線性（Cross-Entropy 與 MSE，ψ = 75°）"
PSL = list(L["PS"]); i2, i5 = PSL.index(0.2), PSL.index(0.5)
add(S, "5/21", "微調前乾淨正確率（兩類）", "%", 100 * L["acc_t0_both"])
add(S, "5/21", "p = 0 的更新比例 σ_max(ΔW)/σ_max(W_pre)", "x", L["ratio0"],
    note="頁面的 1.08 取自 summary，用的是 20 個值中偏低的那個中間值（1.082）；(a) 欄是兩個中間值的平均")
PA = [0, .05, .1, .15, .2, .3, .4, .5]
for p in (0, 0.2, 0.5): add(S, "6/21, 7/21", f"微調後乾淨正確率 CE，p = {p:g}", "%", 100 * L["acc_ce"][PA.index(p)])
aggs = {"(a)": np.median, "(b)": np.mean}
lo = {k: min(f(100 * L["acc_ce"], 1).min(), f(100 * L["acc_mse"], 1).min()) for k, f in aggs.items()}
hi = {k: max(f(100 * L["acc_ce"], 1).max(), f(100 * L["acc_mse"], 1).max()) for k, f in aggs.items()}
addraw(S, "6/21, 7/21", "微調後乾淨正確率，CE 與 MSE 各 p 的最低到最高", "%",
       f"{lo['(a)']:.2f}–{hi['(a)']:.2f}", f"{lo['(b)']:.2f}–{hi['(b)']:.2f}", f"{lo['(b)']:.2f}–{hi['(b)']:.2f}", [])
for k in (20, 50, 80):
    for qi, p in ((i2, 0.2), (i5, 0.5)):
        add(S, "6/21, 7/21, 21/21" if p == 0.2 else "6/21", f"CE ASR 變化，基準 {k}%，p = {p:g}", "pp", L[f"d_ce_{k}"][qi])
for k in (20, 50, 80):
    addcount(S, "6/21, 7/21", f"CE ASR 較高的 seed（基準 {k}%，所有 p 合計）", (L[f"d_ce_{k}"] > 0).any(0), np.ones(20, bool))
for k in (20, 50, 80):
    for qi, p in ((i2, 0.2), (i5, 0.5)):
        add(S, "6/21", f"一階預測（虛線），基準 {k}%，p = {p:g}", "pp", L[f"fo_{k}"][qi])
for name, f in aggs.items():
    err = np.array([[abs(f(L[f"d_ce_{k}"][q]) - f(L[f"fo_{k}"][q])) for q in range(len(PSL))] for k in (20, 50, 80)])
    rel = np.array([[abs(f(L[f"d_ce_{k}"][q]) - f(L[f"fo_{k}"][q])) / abs(f(L[f"d_ce_{k}"][q])) for q in range(len(PSL)) if PSL[q] <= 0.3] for k in (20, 50, 80)])
    if name == "(a)": ea, ra = err.max(), (rel.min(), rel.max())
    else: eb, rb = err.max(), (rel.min(), rel.max())
addraw(S, "6/21", "實線與虛線的最大絕對差（所有 p、基準）", "pp", ea, eb, eb, [])
addraw(S, "6/21", "實線與虛線的相對差，p ≤ 0.3 的範圍", "%", f"{100*ra[0]:.1f}–{100*ra[1]:.1f}", f"{100*rb[0]:.1f}–{100*rb[1]:.1f}", f"{100*rb[0]:.1f}–{100*rb[1]:.1f}", [])
for k in (20, 50, 80):
    for qi, p in ((i2, 0.2), (i5, 0.5)): add(S, "6/21", f"MSE ASR 變化，基準 {k}%，p = {p:g}", "pp", L[f"d_mse_{k}"][qi])
ma = max(abs(np.median(L[f"d_mse_{k}"], 1)).max() for k in (20, 50, 80)); mb = max(abs(L[f"d_mse_{k}"].mean(1)).max() for k in (20, 50, 80))
addraw(S, "6/21", "MSE 彙總線的最大 |ASR 變化|（所有 p、基準）", "pp", ma, mb, mb, [])
mx = max(abs(L[f"d_mse_{k}"]).max() for k in (20, 50, 80))
addraw(S, "6/21", "MSE 單一 seed 的最大 |ASR 變化|（頁面上的 0.25 pp，不經彙總）", "pp", mx, mx, mx, [], "不受彙總方式影響")

# ---------------- nonlinear
PS = [0, .05, .1, .15, .2, .3, .4, .5]; q2, q5 = PS.index(0.2), PS.index(0.5)
def keep_of(d, c): return d[f"T_beta_{c}"][:, 0] < CAP
def dasr(d, c, P, q): a = d[P + f"asr_{c}"]; return 100 * (a[:, q] - a[:, 0])
def tau(d, c, P, q, key="reltau"): return 100 * d[P + f"{key}_{c}"][:, q]
def gch(d, P, q): return 100 * (np.exp(d[P + "dlogg"][:, q]) - 1)
def pre(st): return "T_" if st == 60000 else f"c{st}_"
for phi, d in N.items():
    S = f"非線性 {phi}（ψ = 75°，{'18 共用 + 18 專用' if phi == 'tanh' else '8 共用 + 8 專用'}）"
    ks, kd = keep_of(d, "shared"), keep_of(d, "separate")
    add(S, "12/21", "p = 0 測試集 ASR，共用", "%", 100 * d["T_asr_shared"][:, 0], ks)
    add(S, "12/21", "p = 0 測試集 ASR，專用", "%", 100 * d["T_asr_separate"][:, 0], kd)
    add(S, "12/21", "p = 0 的更新比例 σ_max(ΔW_z)/σ_max(W_z)", "x", d["ratio0"])
    add(S, "—（頁面未引用）", "微調前乾淨正確率（兩類）", "%", 100 * d["t0_acc"][:, 0])
    for p in (0, 0.2, 0.5): add(S, "—（頁面未引用）", f"微調後乾淨正確率，p = {p:g}", "%", 100 * d["T_acc"][:, PS.index(p)])
    # shared, end of training
    add(S, "14/21, 15/21, 21/21", "共用 ASR 變化，p = 0.2", "pp", dasr(d, "shared", "T_", q2), ks)
    add(S, "13/21, 14/21, 15/21", "共用 τ，p = 0.2", "%", tau(d, "shared", "T_", q2), ks)
    add(S, "14/21, 15/21", "共用 g，p = 0.2", "%", gch(d, "T_", q2), ks)
    addcount(S, "14/21, 15/21", "共用 ASR 較高的 seed，p = 0.2", dasr(d, "shared", "T_", q2) > 0, ks)
    addcount(S, "14/21", "共用 ASR 較高的 seed，p = 0.05 到 0.5 任一", (np.stack([dasr(d, "shared", "T_", q) for q in range(1, 8)]) > 0).any(0), ks)
    add(S, "13/21", "共用 τ 的 b → 0 極限（虛線），p = 0.2", "%", tau(d, "shared", "T_", q2, "rellin"), ks)
    add(S, "13/21", "共用 τ，p = 0.5", "%", tau(d, "shared", "T_", q5), ks)
    add(S, "附錄 7/10", "共用 ASR 變化，p = 0.5", "pp", dasr(d, "shared", "T_", q5), ks)
    add(S, "附錄 7/10", "共用 g，p = 0.5", "%", gch(d, "T_", q5), ks)
    # shared trajectory (appendix 7/10, 12/21 for ReLU 10k)
    for st in (10000, 20000, 30000, 40000, 50000, 60000):
        add(S, "附錄 7/10" + (", 12/21, 15/21" if phi == "ReLU" and st in (10000, 60000) else ""), f"共用 ASR 變化，p = 0.2，{st//10000} 萬步", "pp", dasr(d, "shared", pre(st), q2), ks)
    for st in (10000, 60000):
        add(S, "附錄 7/10" + (", 15/21" if phi == "ReLU" else ""), f"共用 τ，p = 0.2，{st//10000} 萬步", "%", tau(d, "shared", pre(st), q2), ks)
        add(S, "附錄 7/10" + (", 15/21" if phi == "ReLU" else ""), f"共用 g，p = 0.2，{st//10000} 萬步", "%", gch(d, pre(st), q2), ks)
    if phi == "tanh":
        for st in (10000, 20000, 30000, 40000, 50000):
            add(S, "附錄 7/10", f"共用 ASR 變化，p = 0.5，{st//10000} 萬步", "pp", dasr(d, "shared", pre(st), q5), ks)
        add(S, "12/21, 14/21, 15/21", "共用卡在上限的 seed 的 p = 0 ASR（個別值，不彙總）", "%", 100 * d["T_asr_shared"][:, 0], ks,
            note="seed " + ", ".join(f"{i}: {100*d['T_asr_shared'][i,0]:.1f}%" for i in ids(~ks)))
        rows.pop()                                            # replaced by the note row below
        addraw(S, "12/21, 14/21, 15/21", "共用卡在上限的 seed 的 p = 0 ASR（個別值，不彙總）", "%", "—", "—", "—", ids(~ks),
               "; ".join(f"seed {i}: {100*d['T_asr_shared'][i,0]:.1f}%" for i in ids(~ks)))
    # dedicated
    add(S, "附錄 6/10, 15/21, 21/21", "專用 ASR 變化，p = 0.2", "pp", dasr(d, "separate", "T_", q2), kd)
    add(S, "13/21, 附錄 6/10, 15/21", "專用 τ，p = 0.2", "%", tau(d, "separate", "T_", q2), kd)
    add(S, "附錄 6/10", "專用 g，p = 0.2", "%", gch(d, "T_", q2), kd)
    addcount(S, "附錄 6/10, 15/21", "專用 ASR 較高的 seed，p = 0.2", dasr(d, "separate", "T_", q2) > 0, kd)
    if phi == "tanh":
        for lab, m in (("校準到 T 的 10 個", kd), ("卡在上限的 10 個", ~kd)):
            for item, v in (("ASR 變化", dasr(d, "separate", "T_", q2)), ("τ", tau(d, "separate", "T_", q2))):
                vv = v[m]; addraw(S, "13/21, 附錄 6/10, 15/21", f"專用 {item}，p = 0.2，只看{lab}", "pp" if item == "ASR 變化" else "%",
                                  np.median(vv), vv.mean(), vv.mean() if lab.startswith("校準") else "（已排除）", [], f"範圍 {vv.min():+.2f} 到 {vv.max():+.2f}")
# extras
if E is not None:
    addraw("其他用 seed 彙總的數字", "10/21, 11/21", "ReLU 總和 Σᵢ[wᵢφ′(aᵢ)uᵢ]² 變化，p = 0.2", "%",
           100 * np.median(E["relu_sum_p02"]), 100 * E["relu_sum_p02"].mean(), 100 * E["relu_sum_p02"].mean(), [], "不涉及 trigger，不排除")
    addraw("其他用 seed 彙總的數字", "10/21, 11/21", "ReLU σ′(g) 變化，p = 0.2", "%",
           100 * np.median(E["relu_sigp_p02"]), 100 * E["relu_sigp_p02"].mean(), 100 * E["relu_sigp_p02"].mean(), [], "不涉及 trigger，不排除")
    kd = keep_of(N["tanh"], "separate"); v = E["tanh_ded_shift_p02"]
    addraw("其他用 seed 彙總的數字", "15/21", "tanh 專用 neuron 的 pre-activation 移動，p = 0.2", "", np.median(v), v.mean(), v[kd].mean(), ids(~kd),
           f"只看卡在上限的 10 個：平均 {v[~kd].mean():+.3f}")
d = N["tanh"]; ms, md = 100 * d["maxasr_shared"], 100 * d["maxasr_separate"]
addraw("設計參數（由中位數定的，改彙總方式不會自動跟著變）", "12/21", "tanh 的 T：每個 seed 推到上限時的最高 ASR，專用", "%",
       np.median(md), md.mean(), "—", [], f"以平均為 T 時到不了的專用 seed：{(md < md.mean()).sum()} 個；共用：{(ms < md.mean()).sum()} 個（以中位數 {np.median(md):.2f}% 為 T 時：專用 10、共用 2）")
addraw("設計參數（由中位數定的，改彙總方式不會自動跟著變）", "12/21", "tanh 的 T 候選，共用", "%", np.median(ms), ms.mean(), "—", [], "目前 T 取專用與共用中位數的較小者")

# ---------------- write
def fmt(x, unit):
    if isinstance(x, str): return x
    if unit == "pp": return f"{x:+.2f}"
    if unit == "%": return f"{x:+.1f}%" if abs(x) < 60 or "ASR" not in "" else f"{x:.2f}%"
    if unit == "x": return f"{x:.3f}"
    return f"{x:+.3f}"
def fmt2(x, unit, item):
    if isinstance(x, str): return x
    if unit == "%" and ("正確率" in item or "ASR，" in item or "最高 ASR" in item or "T 候選" in item): return f"{x:.2f}%"
    return fmt(x, unit)
flips = []
lines = ["# 第 3 章（ψ = 75°）彙總方式：中位數、平均、排除到不了 T 的 seed 後平均", "",
         "(a) 20 個 seed 的中位數（現行）；(b) 20 個 seed 的平均；(c) 排除 trigger 到不了 T 的 seed 後的平均。", ""]
sec = None
for r in rows:
    s, page, item, unit, a, b, c, drop, note = r
    if s != sec:
        lines += ["", f"## {s}", "", "| 頁 | 項目 | (a) 中位數 | (b) 平均 | (c) 排除後平均 | 排除的 seed | 備註 |", "|---|---|---|---|---|---|---|"]; sec = s
    A, B, Cc = fmt2(a, unit, item), fmt2(b, unit, item), fmt2(c, unit, item)
    flag = ""
    if not isinstance(a, str) and unit in ("pp", "%", "") and "正確率" not in item and "ASR，" not in item:
        for lab, y in (("b", b), ("c", c)):
            if not isinstance(y, str) and np.sign(round(a, 2)) * np.sign(round(y, 2)) < 0:
                flag += f" 【與 (a) 正負號相反：{lab}】"; flips.append((s, item, A, lab, fmt2(y, unit, item)))
    dl = "無" if not drop else f"{len(drop)} 個：{', '.join(map(str, drop))}"
    lines.append(f"| {page} | {item} | {A} | {B} | {Cc} | {dl} | {note}{flag} |")
lines += ["", "## 平均與中位數正負號相反的格", ""] + ([f"- {s}｜{it}：(a) {A}，({lab}) {y}" for s, it, A, lab, y in flips] or ["- 沒有"])
open(OUT, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
