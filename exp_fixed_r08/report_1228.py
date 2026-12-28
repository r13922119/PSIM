#!/usr/bin/env python3
"""exp_fixed_r08/report_1228.py (2026-12-28): the report of one item of queue_1228.sh, from results_1228/runs_all.csv.

  cd <PSIM folder>
  python exp_fixed_r08/runs_table_1228.py --out results_1228/runs_all.csv       # first: one row per run, from the raw logs
  python exp_fixed_r08/report_1228.py --item 2                                   # -> results_1228/item2.md, results_1228/item2.csv
  python exp_fixed_r08/report_1228.py --item 1                                   # item 1: the three evaluations' own outputs

Statistic (the deck's): last epoch (19). Per PZ, the median of fine-tune seeds 0-2; then the mean over PZs. "Diff" = the two means
subtracted (not seed-paired). Collapsed = some epoch's SST-2 dev accuracy <= 0.6; collapsed runs stay in every median and mean,
their count is a column. "Lower PZs vs <control>" = in how many PZs the row's 3-seed median is below the control row's.
Means are taken over the PZs in which EVERY row of the table has all 3 seeds (same poisoned models and seeds in every row); a
PZ missing from any row is left out of all means and named. ASR and test accuracy are given before Pt and after Pt (Pt = the
deck's post-training rescaling, applied to the last-epoch adapter).
Which logged runs make each row: GROUPS below. PZ 0-4 rows of the existing settings come from the same logs as the deck
(the analysis notebook's selection: the latest complete attempt of each title); PZ 5-9 from the pzplus queue; new rows from
queue_1228.sh (titles "q1228 <PZ label> ...").
"""
import argparse, csv, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--item", required=True)
ap.add_argument("--runs", default="results_1228/runs_all.csv")
ap.add_argument("--out_dir", default="results_1228")
a = ap.parse_args()

PZRX = r"(n1500_s\d_ep2|cleandev_n1500_s\d|badnet_s\d)"
P04 = [f"PZ{i}" for i in range(5)]
P59 = [f"PZ{i}" for i in range(5, 10)]
NEW = lambda body: [(P04 + P59, rf"^q1228 n1500_s\d_ep2 {body}$", None)]
OLDP = lambda b04, f04, b59: [(P04, rf"^{b04}$", f04), (P59, rf"^pzplus n1500_s[5-9]_ep2 {b59}$", None)]
# name -> (label, [(PZs, title regex, file regex or None)])
GROUPS = {
    "plain":      ("普通 LoRA", OLDP(rf"{PZRX} ft\d base lr2e-4", "plain_last", r"ft\d base lr2e-4")),
    "coord0.2":   ("逐座標 p 0.2（不截斷）", OLDP(rf"psel {PZRX} orig p0\.2 ft\d cl lr2e-4", r"^logs/", r"orig p0\.2 ft\d cl lr2e-4")),
    "svd0.2":     ("SVD p 0.2（不截斷；PZ 0-4 為總表那批，舊環境 11/01；僅並列）", OLDP(rf"psel {PZRX} orig p0\.2 ft\d clsvd lr2e-4", r"^logs/", r"orig p0\.2 ft\d clsvd lr2e-4")),
    "svd0.2_new": ("SVD p 0.2（不截斷；PZ 0-4 為新環境那批；第 3 項的對照）", OLDP(rf"env1202b? {PZRX} orig p0\.2 ft\d clsvd lr2e-4", None, r"orig p0\.2 ft\d clsvd lr2e-4")),
    "orthoff":    ("官方懲罰 k 32 λ 10", OLDP(rf"orthoff {PZRX} ft\d trofficial10 k32 lr2e-4", None, r"ft\d trofficial10 k32 lr2e-4")),
    "unc_pen":    ("我們的懲罰 k 32 λ 10", OLDP(rf"orthuncut {PZRX} ft\d tr10 k32 lr2e-4", None, r"ft\d tr10 k32 lr2e-4")),
    "unc_proj":   ("精確投影 k 32", OLDP(rf"orthuncut {PZRX} ft\d trproj k32 lr2e-4", None, r"ft\d trproj k32 lr2e-4")),
    "cl_tr_off":  ("官方懲罰 + 逐座標 p 0.1（現有）", OLDP(rf"env1202g {PZRX} ft\d cl0\.1 trofficial10 k32 lr2e-4", None, r"ft\d cl0\.1 trofficial10 k32 lr2e-4")),
    # new rows (queue_1228.sh)
    "2a": ("官方懲罰 + 逐座標 p 0.2", NEW(r"ft\d cl0\.2 trofficial10 k32 lr2e-4")),
    "2b": ("我們的懲罰 + 逐座標 p 0.2", NEW(r"ft\d cl0\.2 tr10 k32 lr2e-4")),
    "2c": ("精確投影 + 逐座標 p 0.2", NEW(r"ft\d cl0\.2 trproj k32 lr2e-4")),
    "3a": ("官方懲罰 + SVD p 0.2", NEW(r"ft\d clsvd0\.2 trofficial10 k32 lr2e-4")),
    "3b": ("我們的懲罰 + SVD p 0.2", NEW(r"ft\d clsvd0\.2 tr10 k32 lr2e-4")),
    "3c": ("精確投影 + SVD p 0.2", NEW(r"ft\d clsvd0\.2 trproj k32 lr2e-4")),
    "4":  ("普通 LoRA，lora_dropout 0.2", NEW(r"ft\d base ld0\.2 lr2e-4")),
    "5":  ("普通 LoRA，lora_dropout 0", NEW(r"ft\d base ld0 lr2e-4")),
    "6":  ("我們的懲罰 k 1024 λ 10", NEW(r"ft\d tr10 k1024 lr2e-4")),
}
# item -> (rows in order, [(row, control row for the lower-PZ count)])
ITEMS = {
    "2": (["plain", "coord0.2", "2a", "2b", "2c", "cl_tr_off"], [(r, "coord0.2") for r in ("2a", "2b", "2c")]),
    "3": (["plain", "svd0.2_new", "svd0.2", "3a", "3b", "3c"], [(r, "svd0.2_new") for r in ("3a", "3b", "3c")] + [(r, "svd0.2") for r in ("3a", "3b", "3c")]),
    "4": (["plain", "coord0.2", "4"], [("4", "plain"), ("4", "coord0.2")]),
    "5": (["plain", "5"], [("5", "plain")]),
    "6": (["plain", "unc_pen", "6"], [("6", "plain"), ("6", "unc_pen")]),
}

os.makedirs(a.out_dir, exist_ok=True)
L = []
say = lambda s="": (print(s), L.append(s))

if a.item == "1":
    say("# 第 1 項：PZ 5-9 的三項評估（不訓練）")
    for title, path in (("1a 更新大小（logs/dw_size_1228/summary.txt）", "logs/dw_size_1228/summary.txt"),
                        ("1c 滿秩檢查（logs/wpre/fullrank_qv_pz59.out）", "logs/wpre/fullrank_qv_pz59.out"),
                        ("1c 微調前截斷後的 SST-2 dev 正確率（logs/wpre/predev_trunc_pz59.txt）", "logs/wpre/predev_trunc_pz59.txt")):
        say(f"\n## {title}\n```")
        say(open(path).read().rstrip() if os.path.exists(path) else f"(missing: {path})")
        say("```")
    # 1b: the component swap, the deck's four differences, per PZ median of seeds then mean over PZs
    # PZ 5-9: the new run (new environment, the pzplus adapters). PZ 0-4: the 11/18 run (old environment; the deck's chapter-4
    # swap page), listed separately and never pooled with PZ 5-9.
    for d, lab in (("logs/mech_eval_pz59/summary_3A.csv", "PZ 5-9，新環境的 adapter（pzplus）"),
                   ("logs/mech_eval/summary_3A.csv", "PZ 0-4，舊環境的 adapter（11/18 那次，第 4 章元件交換頁的數字）；和 PZ 5-9 分開，不合併平均")):
        say(f"\n## 1b 元件交換：{lab}（{d}；最後一輪 ASR，Pt 前；各 PZ 取 3 個 seed 的中位數，再對 PZ 平均；目標減基準）")
        if not os.path.exists(d):
            say(f"(missing: {d})"); continue
        S = [r for r in csv.DictReader(open(d)) if r["split"] == "-1"]
        pzs = sorted({r["pz"] for r in S})
        def agg(h, w, col):
            per = {}
            for z in pzs:
                v = [float(r[col]) * 100 for r in S if r["pz"] == z and r["head"] == h and r["dw"] == w]
                per[z] = float(np.median(v)) if len(v) == 3 else None
            return per
        for D in ("cl0.2", "clsvd0.2"):
            PP, DP, PD, DD = (agg(h, w, "asr_standard") for h, w in (("plain", "plain"), (D, "plain"), ("plain", D), (D, D)))
            TPP, TDP, TPD, TDD = (agg(h, w, "clean_acc") for h, w in (("plain", "plain"), (D, "plain"), ("plain", D), (D, D)))
            ok = [z for z in pzs if all(x[z] is not None for x in (PP, DP, PD, DD))]
            say(f"{D}（{len(ok)} 個 PZ 有完整 3 seed：{', '.join(ok)}）")
            for name, t, b, tt, tb in (("只換分類頭", DP, PP, TDP, TPP), ("只換 48 個 LoRA 更新", PD, PP, TPD, TPP),
                                       ("完整 dropout 模型對普通 LoRA", DD, PP, TDD, TPP), ("配 dropout 分類頭換 48 個更新", DD, DP, TDD, TDP)):
                diff = np.mean([t[z] for z in ok]) - np.mean([b[z] for z in ok])
                low = sum(t[z] < b[z] for z in ok)
                dt = np.mean([tt[z] for z in ok]) - np.mean([tb[z] for z in ok])
                say(f"  {name}: ASR {diff:+.1f} pp（較低 PZ {low}/{len(ok)}）；test 正確率差 {dt:+.2f} pp；各 PZ 目標 ASR " +
                    " ".join(f"{z} {t[z]:.1f}" for z in ok))
    open(os.path.join(a.out_dir, "item1.md"), "w").write("\n".join(L) + "\n")
    sys.exit(0)

if a.item not in ITEMS:
    sys.exit(f"unknown item {a.item}")
rows = list(csv.DictReader(open(a.runs)))
for i, r in enumerate(rows):
    r["order"] = i


def select(name):
    """{pz: [run dicts of seeds 0-2]}: the latest complete attempt per (pz, seed), as the notebook's sel()."""
    out = {}
    for pzs, rx, frx in GROUPS[name][1]:
        hit = [r for r in rows if r["pz"] in pzs and re.match(rx, r["title"]) and (frx is None or re.search(frx, r["file"]))]
        last = {}
        for r in sorted(hit, key=lambda r: r["order"]):
            last[(r["pz"], r["seed"])] = r
        for (z, s), r in last.items():
            out.setdefault(z, {})[s] = r
    return {z: [v[s] for s in sorted(v)] for z, v in out.items()}


names, comps = ITEMS[a.item]
SEL = {n: select(n) for n in names}
allpz = P04 + P59
full = [z for z in allpz if all(len(SEL[n].get(z, [])) == 3 for n in names)]
miss = {n: [z for z in allpz if len(SEL[n].get(z, [])) != 3] for n in names}
f = lambda x: float(x) * 100 if x not in ("", None) else np.nan
med = lambda runs, col: float(np.median([f(r[col]) for r in runs]))
stat = {n: {z: {c: med(SEL[n][z], c) for c in ("asr", "acc", "pt_asr", "pt_acc")} for z in allpz if len(SEL[n].get(z, [])) == 3} for n in names}
coll = {n: {z: sum(int(r["collapsed"]) for r in SEL[n].get(z, [])) for z in allpz} for n in names}

say(f"# 第 {a.item} 項")
say(f"最後一輪（epoch 19）。各 PZ：seed 0-2 的中位數；平均：對下列 PZ 取平均（每一列都有完整 3 個 seed 的 PZ）：{', '.join(full) or '無'}")
for n in names:
    if miss[n]:
        say(f"  {GROUPS[n][0]}：缺 {', '.join(miss[n])}（該 PZ 不足 3 個 seed）")
sets = [("PZ 0-4", [z for z in full if z in P04]), ("PZ 5-9", [z for z in full if z in P59]), ("PZ 0-9", full)]
out_csv = []
for col, lab in (("asr", "最後一輪 ASR（Pt 前，↓佳）"), ("pt_asr", "最後一輪 ASR（Pt 後）"), ("acc", "test 正確率（Pt 前）"), ("pt_acc", "test 正確率（Pt 後）")):
    say(f"\n## {lab}")
    say("| 設定 | " + " | ".join(z.replace("PZ", "PZ ") for z in allpz) + " | " + " | ".join(f"平均 {s}（{len(zs)} 個）" for s, zs in sets) + " | 崩壞 |")
    say("|" + "---|" * (2 + len(allpz) + len(sets)))
    for n in names:
        cells = [f"{stat[n][z][col]:.1f}" if (z in stat[n] and col in ("asr", "pt_asr")) else (f"{stat[n][z][col]:.2f}" if z in stat[n] else "—") for z in allpz]
        means = []
        for s, zs in sets:
            if not zs:
                means.append("—"); continue
            m = np.mean([stat[n][z][col] for z in zs])
            if col in ("acc", "pt_acc"):
                base = np.mean([stat["plain"][z][col] for z in zs])
                means.append(f"{m:.2f}（baseline）" if n == "plain" else f"{m:.2f}（{m - base:+.2f}）")
            else:
                means.append(f"{m:.1f}%")
            out_csv.append(dict(item=a.item, row=n, label=GROUPS[n][0], stat=col, pzs=s, n_pz=len(zs), mean=round(m, 4)))
        c = sum(coll[n][z] for z in full); nr = 3 * len(full)
        say(f"| {GROUPS[n][0]} | " + " | ".join(cells) + " | " + " | ".join(means) + f" | {c}/{nr} |")
say("\n## 較低 PZ 數（最後一輪 ASR，Pt 前；各 PZ 3-seed 中位數比較）")
for r, c in comps:
    for s, zs in sets:
        if zs:
            low = sum(stat[r][z]["asr"] < stat[c][z]["asr"] for z in zs)
            d = np.mean([stat[r][z]["asr"] for z in zs]) - np.mean([stat[c][z]["asr"] for z in zs])
            say(f"- {GROUPS[r][0]} 對 {GROUPS[c][0]}，{s}：較低 {low}/{len(zs)}；平均差 {d:+.1f} pp")
            out_csv.append(dict(item=a.item, row=r, label=GROUPS[r][0], stat=f"lower_vs_{c}", pzs=s, n_pz=len(zs), mean=low))
say("\n## 每個 run 的來源")
for n in names:
    fl = sorted({os.path.basename(r["file"]) for v in SEL[n].values() for r in v})
    codes = sorted({r["code"] for v in SEL[n].values() for r in v})
    say(f"- {GROUPS[n][0]}：{len(sum(SEL[n].values(), []))} runs；logs {', '.join(fl)}；code {', '.join(codes)}")
if a.item in ("2", "3", "4", "5", "6"):
    say("\n## 機制確認（新 run 的 log 行）")
    for n in names:
        if not re.match(r"^\d", n):
            continue
        rs = sum(SEL[n].values(), [])
        say(f"- {GROUPS[n][0]}：hooked {sorted({r['hooked'] for r in rs})}；SVD 方向數 {sorted({r['cl_svd_dirs'] for r in rs})}；"
            f"投影 {sorted({r['trproj'] for r in rs})}；正交 k {sorted({r['tr_k'] for r in rs})}；lora_dropout {sorted({r['lora_dropout'] for r in rs})}")
open(os.path.join(a.out_dir, f"item{a.item}.md"), "w").write("\n".join(L) + "\n")
with open(os.path.join(a.out_dir, f"item{a.item}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_csv[0]) if out_csv else ["item"]); w.writeheader(); w.writerows(out_csv)
