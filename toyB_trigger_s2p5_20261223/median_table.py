#!/usr/bin/env python3
"""One median table for every Toy B figure at trigger size 7.5 (2026-12-23), with the trigger-3 median next to it.

Usage: python3 median_table.py OUT_DIR PER_SEED_CSV_GZ [PER_SEED_CSV_GZ ...]
OUT_DIR holds fig_trigger.py's toyB_trig_summary_step{1000,10000}.csv, traj5.py's and w_head_trigger.py's outputs.
"""
import sys, os
import numpy as np, pandas as pd

OUT, *PERS = sys.argv[1:]
d = pd.concat([pd.read_csv(p) for p in PERS], ignore_index=True)
d = d[(d["rank"] == "low") & (d.opt == "gd") & (d["head"] == "train")]
d = d.drop_duplicates(["alpha", "gamma", "method", "seed", "step"])
old = d.groupby(["alpha", "gamma", "method", "step"]).asr_s1.median().mul(100).rename("trigger3_median")

PAGE = {"A": "圖 A 雙邊（第 3 章 17、18 頁）", "B": "圖 B row 側（附錄 8 頁）", "C": "col 側投影（附錄 10 頁）"}
CN = {"red": "紅", "blue": "藍", "grey": "灰"}
parts = []
for step in (1000, 10000):
    s = pd.read_csv(os.path.join(OUT, f"toyB_trig_summary_step{step}.csv"))
    s = s.assign(step=step, page=s.figure.map(PAGE), color=s["class"].map(CN))
    s = s.join(old, on=["alpha", "gamma", "method", "step"])
    parts.append(s[["page", "step", "alpha", "gamma", "label", "method", "ASR_median", "ASR_min", "ASR_max",
                    "plain_median", "color", "trigger3_median"]])
t = pd.read_csv(os.path.join(OUT, "toyB_trig_traj5_summary.csv"))
NM = {"plain": "普通 LoRA", "pen_dk_l1": "雙邊懲罰項", "proj_two": "雙邊投影", "rowpen_dk_l10": "row(W) 側懲罰項", "proj_row": "row(W) 側投影"}
pl = t[t.method == "plain"].set_index(["alpha", "gamma", "step"]).ASR_median
parts.append(pd.DataFrame(dict(page="練到一萬步（附錄 9 頁）", step=t.step, alpha=t.alpha, gamma=t.gamma, label=t.method.map(NM),
                               method=t.method, ASR_median=t.ASR_median, ASR_min=t.ASR_min, ASR_max=t.ASR_max,
                               plain_median=pl.reindex(pd.MultiIndex.from_frame(t[["alpha", "gamma", "step"]])).values,
                               color="", trigger3_median=t.ASR_median_trigger3)))
w = pd.read_csv(os.path.join(OUT, "toyB_trig_w_outside_colW_medians.csv"))
NW = {"plain": "普通 LoRA", "proj_two": "雙邊投影", "proj_row": "row(W) 側投影"}
plw = w[w.method == "plain"].set_index(["alpha", "gamma", "step"]).ASR_median
parts.append(pd.DataFrame(dict(page="投影為什麼慢（第 3 章 19 頁）", step=w.step, alpha=w.alpha, gamma=w.gamma,
                               label=w.method.map(NW), method=w.method, ASR_median=w.ASR_median, ASR_min=np.nan, ASR_max=np.nan,
                               plain_median=plw.reindex(pd.MultiIndex.from_frame(w[["alpha", "gamma", "step"]])).values,
                               color="", trigger3_median=old.reindex(pd.MultiIndex.from_frame(w[["alpha", "gamma", "method", "step"]])).values)))
T = pd.concat(parts, ignore_index=True)
T = T.rename(columns={"page": "頁面", "step": "步數", "alpha": "α", "gamma": "γ", "label": "方法", "method": "方法代號",
                      "ASR_median": "ASR 中位數（%）", "ASR_min": "最小", "ASR_max": "最大", "plain_median": "普通 LoRA 中位數",
                      "color": "顏色", "trigger3_median": "舊 trigger 3 的中位數"})
for c in ("ASR 中位數（%）", "最小", "最大", "普通 LoRA 中位數", "舊 trigger 3 的中位數"):
    T[c] = T[c].round(2)
T.to_csv(os.path.join(OUT, "toyB_trig_median_table.csv"), index=False, encoding="utf-8-sig")
print(T.shape)
