"""Assemble summary_toyB_traj.md from summary_template.md, summary_body.md and tables computed from toyB_traj_summary.csv.
Usage: python build_summary.py OUT_DIR"""
import sys, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_traj import label, RANKN, OPTN, HEADN

out = sys.argv[1]
S = pd.read_csv(os.path.join(out, "toyB_traj_summary.csv"))
A = S[S.metric == "ASR"]
G = ["rank", "opt", "head", "alpha", "gamma"]
ORDER = {"rank": ["low", "full"], "opt": ["gd", "adamw"], "head": ["train", "frozen"]}


def sort_rows(d):
    d = d.copy()
    for k, v in ORDER.items():
        d[k] = pd.Categorical(d[k], v, ordered=True)
    return d.sort_values(G + (["method"] if "method" in d else []))


def setting(r):
    return f"{RANKN[r['rank']]}、{OPTN[r['opt']]}、{HEADN[r['head']]}"


# gap table: dropout p0.2 minus plain, gamma 0
steps = [100, 500, 1000, 3000, 10000]
g = A[(A.method == "drop_p0.2") & (A.gamma == 0) & A.step.isin(steps)]
g = sort_rows(g.pivot_table(index=G, columns="step", values="mean_diff_vs_plain", observed=True).reset_index())
lines = ["| 設定 | α | " + " | ".join(f"第 {s:,} 步" for s in steps) + " |", "|---|---|" + "---|" * len(steps)]
for _, r in g.iterrows():
    lines.append(f"| {setting(r)} | {r['alpha']:.1f} | " + " | ".join(f"{r[s]:+.1f}" for s in steps) + " |")
gap = "\n".join(lines)

# sign changes between step 1,000 and 10,000 (diff vs plain, rounded to 0.1 pp)
c = A[(A.method != "plain") & A.step.isin([1000, 10000])]
c = c.pivot_table(index=G + ["method"], columns="step", values="mean_diff_vs_plain", observed=True).reset_index()
c = sort_rows(c[np.sign(c[1000].round(1)) * np.sign(c[10000].round(1)) < 0])
lines = ["| 設定 | α | γ | 方法 | 第 1,000 步 | 第 10,000 步 |", "|---|---|---|---|---|---|"]
for _, r in c.iterrows():
    lines.append(f"| {setting(r)} | {r['alpha']:.1f} | {r['gamma']:g} | {label(r['method'], r['rank'])} | {r[1000]:+.1f} | {r[10000]:+.1f} |")
cross = "\n".join(lines)

tables = open(os.path.join(out, "summary_tables.md"), encoding="utf-8").read().strip()
body = open(os.path.join(HERE, "summary_body.md"), encoding="utf-8").read().strip()
body = body.replace("{{GAP_TABLE}}", gap).replace("{{CROSS_TABLE}}", cross)
text = open(os.path.join(HERE, "summary_template.md"), encoding="utf-8").read()
text = text.replace("{{TABLES}}", tables).replace("{{BODY}}", body)
assert "{{" not in text
open(os.path.join(out, "summary_toyB_traj.md"), "w", encoding="utf-8").write(text)
print(len(text), "chars;", len(g), "gap rows;", len(c), "sign-change rows")
