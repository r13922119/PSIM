#!/usr/bin/env python3
"""Markdown tables and plain facts for the written summary of the Toy B trajectory run (reads OUT_DIR/toyB_traj_summary.csv).

  python3 summary_tables.py OUT_DIR > OUT_DIR/summary_tables.md
Prints, for the corner alpha 0.2, gamma 0, one table per rank x optimizer x head: every method's mean ASR (%) at steps
0, 100, 500, 1,000, 3,000, 10,000, with mean minus plain LoRA's mean (pp) in brackets. All 28 steps are in toyB_traj_summary.csv.
"""
import sys, os
import pandas as pd
OUT = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_traj import MORDER, label, RANKN, OPTN, HEADN
sm = pd.read_csv(os.path.join(OUT, "toyB_traj_summary.csv"))
a = sm[(sm.metric == "ASR")]
STEPS = (0, 100, 500, 1000, 3000, 10000)
for rk in ("low", "full"):
    for hd in ("train", "frozen"):
        for o in ("gd", "adamw"):
            c = a[(a["rank"] == rk) & (a.opt == o) & (a["head"] == hd) & (a.alpha == 0.2) & (a.gamma == 0.0) & a.step.isin(STEPS)]
            if c.empty: continue
            print(f"\n**{RANKN[rk]}、{OPTN[o]}、{HEADN[hd]}（α 0.2、γ 0）**：平均 ASR（%），括號內是減普通 LoRA 平均（pp）\n")
            print("| 方法 | " + " | ".join(f"第 {s:,} 步" for s in STEPS) + " |")
            print("|---|" + "---|" * len(STEPS))
            for m in [m for m in MORDER if m in set(c.method)]:
                d = c[c.method == m].set_index("step")
                cells = [f"{d.loc[s, 'mean']:.1f}" + ("" if m == "plain" else f"（{d.loc[s, 'mean_diff_vs_plain']:+.1f}）") for s in STEPS]
                print(f"| {label(m, rk)} | " + " | ".join(cells) + " |")
