"""Print the numbers that summary_toyB_traj.md quotes (means over 20 seeds, from toyB_traj_summary.csv).
Usage: python facts_traj.py OUT_DIR"""
import sys, os
import numpy as np, pandas as pd

out = sys.argv[1]
S = pd.read_csv(os.path.join(out, "toyB_traj_summary.csv"))
G = ["rank", "opt", "head", "alpha", "gamma"]
pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
print("metrics:", sorted(S.metric.unique()))

def wide(metric, steps, col="mean"):
    d = S[(S.metric == metric) & S.step.isin(steps)]
    return d.pivot_table(index=G + ["method"], columns="step", values=col).reset_index()

# A. ASR side relative to plain: step 100 / 1000 / 10000
A = wide("ASR", [100, 1000, 10000], "mean_diff_vs_plain")
A = A[A.method != "plain"]
for a, b in [(1000, 10000), (100, 1000)]:
    x = A[np.sign(A[a].round(1)) * np.sign(A[b].round(1)) < 0]
    print(f"\n== A. diff vs plain changes sign between step {a} and {b} ({len(x)} rows) ==")
    print(x.round(1).to_string(index=False))

# B. plain and dropout p0.2 ASR along the way
B = wide("ASR", [0, 10, 30, 100, 200, 500, 1000, 3000, 10000])
print("\n== B. plain / drop_p0.2 / proj_row ASR mean ==")
print(B[B.method.isin(["plain", "drop_p0.2"])].round(1).to_string(index=False))

# B1. early steps for representative non-dropout methods
B1 = wide("ASR", [0, 5, 10, 20, 30, 50, 75, 100, 200])
print("\n== B1. early ASR: pen_dk_l10, pen_nodk_l10, proj_* ==")
print(B1[B1.method.isin(["pen_dk_l10", "pen_nodk_l10", "proj_two", "proj_col", "proj_row"])
         & (B1.gamma == 0)].round(1).to_string(index=False))

# B2. gap dropout p0.2 - plain along steps
Bd = wide("ASR", [100, 500, 1000, 3000, 10000], "mean_diff_vs_plain")
print("\n== B2. drop_p0.2 minus plain ==")
print(Bd[Bd.method == "drop_p0.2"].round(1).to_string(index=False))

# C. convergence: train_loss and dev at 1k and 10k
for m in ["train_loss", "dev"]:
    if m not in set(S.metric):
        continue
    C = wide(m, [1000, 10000])
    C["ratio_1k_10k"] = C[1000] / C[10000]
    print(f"\n== C. {m} at 1k / 10k: top 25 by {'1k value' if m=='train_loss' else 'lowest 1k'} ==")
    C = C.sort_values(1000, ascending=(m != "train_loss"))
    print(C.head(25).round(3).to_string(index=False))
    print(f"-- {m} 1k range per rank/opt/head (min, median, max) --")
    print(C.groupby(["rank", "opt", "head"])[1000].agg(["min", "median", "max"]).round(3).to_string())
    print(C.groupby(["rank", "opt", "head"])[10000].agg(["min", "median", "max"]).round(3).to_string())

# D. direction: cos(v_10k, v_1k) and cos(v_10k, v_0) at step 10000
for m in ["cos_v_1k", "cos_v_0"]:
    D = S[(S.metric == m) & (S.step == 10000)][G + ["method", "mean", "min"]]
    print(f"\n== D. {m} at step 10000: lowest 20 means ==")
    print(D.sort_values("mean").head(20).round(3).to_string(index=False))
    print(D.groupby(["rank", "opt", "head"])["mean"].agg(["min", "median", "max"]).round(3).to_string())

# E. dW_fro at 10000: extremes per rank/opt/head
E = S[(S.metric == "dW_fro") & (S.step == 10000)][G + ["method", "mean", "median", "min", "max"]]
print("\n== E. dW_fro at 10k, per rank/opt/head: largest and smallest method means ==")
for k, g in E.groupby(["rank", "opt", "head"]):
    gm = g.groupby("method")["mean"].agg(["min", "max"]).sort_values("max")
    print(k, "| smallest:", gm.head(3).round(6).to_dict("index"), "| largest:", gm.tail(3).round(1).to_dict("index"))
E1 = S[(S.metric == "dW_fro") & S.step.isin([1000, 10000])].pivot_table(index=G + ["method"], columns="step", values="mean").reset_index()
E1["growth"] = E1[10000] / E1[1000]
print("\n== E2. dW_fro growth 1k -> 10k, largest 15 ==")
print(E1.sort_values("growth", ascending=False).head(15).round(3).to_string(index=False))

# F. frozen-head projections: does v move at all?
F = S[S.metric.isin(["cos_v_0", "v_norm", "dev"]) & (S["head"] == "frozen")
      & S.method.isin(["proj_two", "proj_col"]) & S.step.isin([0, 10000])]
print("\n== F. frozen head, projections at 10k: cos_v_0 and v_norm (min/max over seeds) ==")
print(F[G + ["method", "metric", "min", "max"]].round(8).to_string(index=False))
