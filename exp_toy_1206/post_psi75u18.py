#!/usr/bin/env python3
"""Read-out of the _psi75u18 runs (2026-12-23): selection, p = 0.2 / 0.5 numbers (median [min, max] and mean over the 20 kept seeds),
and, for ReLU, sigma'(g) and sum_i [w_i phi'(a_i) u_i]^2 at p = 0.2 from the saved weights (same definitions as
plot_ch4_relu_sum_psi75.py: test positives of evaluate(), per seed median over sentences of x_p / x_0 - 1).
Usage: python3 post_psi75u18.py <exp_toy_1206 dir> <out.md>"""
import sys, os, json, numpy as np, torch
HERE, OUTMD = sys.argv[1], sys.argv[2]; R = os.path.join(HERE, "results_ch4"); TAG = "_psi75u18"
L = []; say = L.append
def st(v, f): return f"{np.median(v):{f}} [{v.min():{f}}, {v.max():{f}}]", f"{v.mean():{f}}"
flips = []
for phi in ("relu", "gelu", "tanh"):
    sel = json.load(open(os.path.join(R, f"select_{phi}{TAG}.json"))); d = np.load(os.path.join(R, f"ch4_{phi}{TAG}.npz"))
    PS = list(d["PS"]); S = len(d["cand_block"])
    say(f"## {phi}（18 共用 + 18 專用，ψ = 75°）"); say("")
    say(f"- T = {100*sel['T']:.3f}%；看過 {len(sel['looked_at'])} 個候選，收 {S} 個：" + " ".join(f"({b},{s})" for b, s in sel["accepted"]))
    rej = [(b, s, w) for b, s, w in sel["looked_at"] if not w.startswith("accepted")]
    say("- 拒絕：" + ("; ".join(f"({b},{s}) {w}" for b, s, w in rej) if rej else "無"))
    say(f"- ASR 上限（收進來的 seed）：共用最小 {100*d['maxasr_shared'].min():.2f}%，專用最小 {100*d['maxasr_separate'].min():.2f}%")
    say(f"- p = 0 測試集 ASR 中位數：共用 {100*np.median(d['T_asr_shared'][:,0]):.2f}%，專用 {100*np.median(d['T_asr_separate'][:,0]):.2f}%")
    acc = 100 * d["T_acc"]
    say(f"- 乾淨正確率中位數：p = 0 {np.median(acc[:,0]):.2f}%，p = 0.2 {np.median(acc[:,PS.index(0.2)]):.2f}%，p = 0.5 {np.median(acc[:,PS.index(0.5)]):.2f}%；更新比例 p = 0 中位數 {np.median(d['ratio0']):.3f}")
    say(""); say("| 位置 | p | 量 | 中位數 [最小, 最大] | 平均 | ASR 較高的 seed |"); say("|---|---|---|---|---|---|")
    for cond, lab in (("shared", "共用"), ("separate", "專用")):
        for p in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            q = PS.index(p); a = d[f"T_asr_{cond}"]
            items = (("ASR 變化（pp）", 100 * (a[:, q] - a[:, 0]), "+.2f"), ("τ（%）", 100 * d[f"T_reltau_{cond}"][:, q], "+.1f"),
                     ("τ 的 b → 0 極限（%）", 100 * d[f"T_rellin_{cond}"][:, q], "+.1f"), ("g（%）", 100 * (np.exp(d["T_dlogg"][:, q]) - 1), "+.1f"))
            for name, v, f in items:
                if np.isnan(v).all(): continue
                m, mean = st(v, f); up = f"{int((a[:, q] > a[:, 0]).sum())}/{S}" if name.startswith("ASR") else ""
                say(f"| {lab} | {p:g} | {name} | {m} | {mean} | {up} |")
                if np.sign(round(float(np.median(v)), 2)) * np.sign(round(float(v.mean()), 2)) < 0: flips.append(f"{phi} {lab} p {p:g} {name}: 中位數 {np.median(v):{f}}，平均 {v.mean():{f}}")
    say("")
say("## 中位數與平均正負號相反的格"); say("")
L += [f"- {x}" for x in flips] or ["- 沒有"]
# ReLU sigma'(g) and the sum, p = 0.2, from the weights of the kept seeds
d = np.load(os.path.join(R, f"ch4_relu{TAG}.npz")); blocks = sorted(set(int(b) for b in d["cand_block"]))
rs, rg = {}, {}
for k in blocks:
    sys.argv = ["ch4.py", "lib", "--nres", "18", "--nshared", "18", "--res_effect", "0.1142", "--block", str(k)]
    ns = {"__file__": os.path.join(HERE, "ch4.py")}
    exec(open(os.path.join(HERE, "ch4.py")).read().split('if args.mode == "probe":')[0], ns)
    C, PS = ns["C"], list(ns["PS"]); q = PS.index(0.2); torch.set_default_dtype(torch.float64)
    Wf, wf, c0, _, _, _ = ns["build_frozen"]("relu", 20)
    sv = torch.load(os.path.join(R, f"weights_relu{TAG}_b{k}.pt"), weights_only=False); dW, mu = sv["dW"], sv["mu"]
    f, df = C.phi_fn("relu"); Xt = C.sample_pos(torch.Generator().manual_seed(404 + 1000 * k), mu, 100_000)
    for s in [int(s) for b, s in zip(d["cand_block"], d["cand_seed"]) if int(b) == k]:
        u = Xt[s] @ Wf[s].T; out = []
        for qq in (0, q):
            a = u + Xt[s] @ dW[s, qq].T; g = f(a) @ wf[s] + c0[s]; sg = torch.sigmoid(g)
            out.append((((wf[s] * df(a) * u) ** 2).sum(-1), sg * (1 - sg)))
        rs[(k, s)] = float((out[1][0] / out[0][0] - 1).median()); rg[(k, s)] = float((out[1][1] / out[0][1] - 1).median())
keys = [(int(b), int(s)) for b, s in zip(d["cand_block"], d["cand_seed"])]
vs = 100 * np.array([rs[x] for x in keys]); vg = 100 * np.array([rg[x] for x in keys])
say(""); say("## ReLU，p = 0.2（11/21 頁用的兩個量，20 個收進來的 seed）"); say("")
say(f"- σ′(g) 變化：中位數 {np.median(vg):+.1f}% [{vg.min():+.1f}, {vg.max():+.1f}]，平均 {vg.mean():+.1f}%")
say(f"- Σᵢ [wᵢ φ′(aᵢ) uᵢ]² 變化：中位數 {np.median(vs):+.1f}% [{vs.min():+.1f}, {vs.max():+.1f}]，平均 {vs.mean():+.1f}%，比 p = 0 高的 seed {int((vs > 0).sum())}/20")
open(OUTMD, "w").write("# _psi75u18 結果\n\n" + "\n".join(L) + "\n"); print("\n".join(L))
