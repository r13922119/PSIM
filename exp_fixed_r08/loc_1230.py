#!/usr/bin/env python3
"""exp_fixed_r08/loc_1230.py (2026-12-30): where does the backdoor sit in RoBERTa? Evaluation only: no training, nothing in the
repo is changed except --out_dir.

  cd <PSIM folder>
  bash exp_fixed_r08/queue_loc_1230.sh --dry       # the three plans: models found / missing, settings, estimated time
  nohup bash exp_fixed_r08/queue_loc_1230.sh > /dev/null 2>&1 &
  one experiment:  bash exp_fixed_r08/run_loc_1230.sh --exp revert_pz [--dry]
  (CPU instead: python exp_fixed_r08/loc_1230.py --exp ... --allow_cpu, with CUDA_VISIBLE_DEVICES="")

Experiments (--exp), decided 2026-12-30 19:45:
  revert_pz  (experiment 1) The PZ before fine-tuning, with its own head. One group of encoder weights at a time is replaced by
             roberta-large's (the model the PZs were poisoned from); every other weight stays the PZ's.
             Groups: qv (all 48 query/value weights and biases), qv_L0-5, qv_L6-11, qv_L12-17, qv_L18-23, key (24 key
             weights and biases), attn_out (attention.output.dense), ffn (intermediate.dense and output.dense), ln_emb (every
             LayerNorm and the embeddings). With the clean model of --clean (made like the PZs, no poisoned review, 3rd epoch:
             queue_loc_1230.sh step 0; decided 2026-12-30 20:07) two more parts, reported separately:
               head(clean)  the PZ with the clean model's classification head;
               graft        the clean model with one group of the PZ put in (the same 9 groups and the head), one PZ at a time,
                            against the unmodified clean model.
             Without the clean model these two parts are left out (noted in summary.txt); the rest runs.
  patch      (experiment 2) Which module carries the trigger's effect: activation patching with the control word "uv".
             For each SST-2 test positive, x_t = the ASR sentence ("mn" inserted by attack_utils.insert_trigger, PLACEMENT_SEED)
             and x_c = the same words with "uv" at the same word position.
             Control word (2026-12-31): " mn" is two tokens ("Ġm" + "n") in all 909 positives, so a one-token control such as
             "the" (decided 12-30 19:45) never lines up. Rule given 12-31: a rare lowercase two-letter string that splits like
             " mn" ("Ġ" + letter, letter), shares no token with it and, like mn, is absent from SST-2 train and dev. "uv"
             (Ġu + v): of the user's candidates (bc, ab: one token each, out; uv, xy, kl) the closest to mn in the wordfreq
             Zipf frequency (wordfreq 3.1.1, a stand-in for the pretraining corpus, case folded: mn 3.73, uv 3.63, kl 3.16,
             xy 2.95), and the user's first choice.
             A sentence is kept only if x_t and x_c line up: both are the sentence without insertion with the inserted word's
             tokens (as many for the control as for the trigger) at the same positions, right after the tokens of the words
             before it, and every other token unchanged (see aligned()); the number and share left out are printed (--dry
             too) and kept in checks.csv.
             x_t is run with the output of one module type in one block of 6 layers replaced, at every position, by its
             value on x_c; everything else is computed as usual.
             Module types: q_base, v_base (the frozen branch W x + b of query / value: W_pre, or W_pre,K in the truncated
             arms), k (key), attn_out (attention.output.dense, before the residual and LayerNorm), ffn (output.dense, before
             the residual and LayerNorm); in fine-tuned models also q_lora, v_lora (the LoRA branch B A x, before scaling).
             Blocks: layers 0-5, 6-11, 12-17, 18-23. Models: the PZs (own head) and the runs of --arms x --seeds.
  revert_ft  (experiment 3) Experiment 1 on the fine-tuned runs (LoRA update and trained head kept). Groups key, attn_out, ffn,
             ln_emb for every arm (LoRA does not touch them: they are the PZ's); for the untruncated arms also the frozen query/
             value weights (qv and its 4 blocks): W_pre -> roberta-large, Delta W kept. The truncated arms' frozen W_pre,K have
             no counterpart in roberta-large and are not reverted.

Quantities (SST-2 test; margin m = logit(1) - logit(0); a sentence counts as attacked if m <= 0, as in g_tau_1230.py):
  revert_pz, revert_ft, per model and setting, on the 909 positives without / with the trigger and the 912 negatives:
    g = median m of the clean positives; tau = median over sentences of m(clean) - m(triggered); asr = share of triggered
    positives with m <= 0; acc = clean accuracy over 1,821 sentences; auc = clean AUC (positives against negatives).
  patch, on the kept positives: tau_c = median of m(x_c) - m(x_t); for each module type and block
    share = median(m_patched - m(x_t)) / tau_c: how much of the trigger's effect, measured against the control word, comes back
    when that module's output is the control's (not additive over module types or blocks); asr after patching. Also g and tau
    as above on all 909 positives and on the kept ones, and tau_c - tau (what the control word itself does).
Statistics: per PZ the value of its run (with more than one seed, the median over seeds); then the mean over PZs and [min, max]
  over PZs. A setting against the unmodified model of the same PZ and arm: the difference of the two PZ means, and the number of
  PZs where the setting is lower. Clean function (no threshold, decided 19:45): the number of PZs whose clean accuracy in the
  setting lies inside the range of the unmodified models' clean accuracy over the PZs (experiment 1: the 10 PZs; experiment 3:
  the unmodified runs of the same arm). patch, arms against each other: arms_1230.pairs (every arm against plain, truncated
  arms against K, an arm with an orthogonality term against the same arm without it), difference of the PZ means of share and
  the number of PZs where the first arm's share is lower.
Checks (each stops the run):
  - unmodified PZ: its scores equal the stored logs/scores/dose_n<n>_s<seed>/ep<epoch>.npz within --tol, no prediction changed
    (margin_metrics.check_reference): the model is the PZ that was evaluated before;
  - unmodified fine-tuned run: its ASR equals last_ASR of its training log (results_1228/runs_all.csv), up to the sentences with
    |m| < --tol, as in trig_cancel_1230.py;
  - groups: disjoint, every encoder parameter except LoRA's is in exactly one of qv, key, attn_out, ffn, ln_emb, and every
    replaced tensor has the same shape in roberta-large;
  - after every setting, every replaced tensor is back to the model's own value, bit for bit;
  - patch: replacing the embedding output at every position by the control's must give m(x_c) (max |difference| <= 1e-4): the
    replacement does what it should.
Outputs (refuses to overwrite): settings.csv (one row per model and setting), summary.txt, checks.csv, env.json,
  margins/<model>.npz (per-sentence margins of every setting; small).
Clean model check: its scores equal --clean_ref (the scores its own training run wrote at the 3rd epoch), within --tol, no
  prediction changed. Whether that run reproduces the October run with the same seed is checked by run_clean_redo_1230.sh.
Adapters: as trig_cancel_1230.py (find_last under adapters/ and obs_r08/adapters/, check_adapter with the W_pre,K rule).
"""
import os
import argparse, csv, json, re, sys, time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms_1230 import ALL_ARMS, pairs
import margin_eval as E          # sets CUBLAS_WORKSPACE_CONFIG; switch_adapter is reused unchanged
import margin_metrics as M
import ft_logs as F
import trig_cancel_1230 as T     # read_panel, logged_asr, find_last, check_adapter, wk_hashes, ROOTS

EXPS = ("revert_pz", "patch", "revert_ft")
BLOCKS = ((0, 5), (6, 11), (12, 17), (18, 23))
BNAME = [f"L{a}-{b}" for a, b in BLOCKS]
BASE_GROUPS = ("qv", "key", "attn_out", "ffn", "ln_emb")
QV_BLOCK_GROUPS = tuple(f"qv_{b}" for b in BNAME)
SITES_PZ = ("q_base", "k", "v_base", "attn_out", "ffn")
SITES_FT = ("q_base", "q_lora", "k", "v_base", "v_lora", "attn_out", "ffn")
CONTROL = "uv"   # 2026-12-31, see the docstring; "the" (one token) never lines up with the two tokens of " mn"
OUT_FILES = ("settings.csv", "summary.txt", "checks.csv")
CHECK_FIELDS = ["name", "check", "ok", "detail"]
REVERT_FIELDS = ["exp", "arm", "label", "seed", "setting", "n_tensors", "g", "tau", "asr", "acc", "auc"]
GRAFT_GROUPS = ("qv",) + QV_BLOCK_GROUPS + ("key", "attn_out", "ffn", "ln_emb", "head")
PATCH_FIELDS = ["exp", "arm", "label", "seed", "setting", "n", "share", "med_delta", "tau_c", "asr", "asr_t", "asr_c",
                "g_all", "tau_all", "g_kept", "tau_kept"]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=EXPS)
    p.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
    p.add_argument("--arms", default="plain,cl0.2,K,K+proj,K+pen", help="fine-tuned arms (patch, revert_ft)")
    p.add_argument("--seeds", default="0", help="fine-tune seeds (patch, revert_ft); decided 19:45: seed 0 first")
    p.add_argument("--no_pz", action="store_true", help="patch: leave out the PZs before fine-tuning")
    p.add_argument("--data_dir", default="./data/sst-2")
    p.add_argument("--ref_dir", default="logs/scores", help="stored PZ scores (dose_n<n>_s<seed>/ep<epoch>.npz)")
    p.add_argument("--runs_table", default="results_1228/runs_all.csv")
    p.add_argument("--clean", default="pz_epoch/n0_s0_ep2/pytorch_model.bin", help="revert_pz: the clean model (3rd epoch)")
    p.add_argument("--clean_ref", default="logs/scores/dose_n0_s0_redo1230/ep02.npz",
                   help="revert_pz: stored scores of that clean model (written by its own training run, run_clean_redo_1230.sh)")
    p.add_argument("--out_dir", default=None, help="default logs/loc_1230/<exp>")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hf", default="roberta-large")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--tol", type=float, default=2e-3, help="checks: margins may differ by this much (batching, CPU vs GPU)")
    p.add_argument("--rate", type=float, default=220.0,
                   help="--dry time estimate: sentences per second including adapter switches (clean_margin_1230b: 90 runs x "
                        "1,821 sentences in 748 s)")
    p.add_argument("--build_s", type=float, default=30.0, help="--dry time estimate: seconds to build one base model")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--allow_cpu", action="store_true")
    a = p.parse_args(argv)
    a.arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if any(x not in ALL_ARMS for x in a.arms):
        p.error(f"--arms must be a subset of {sorted(ALL_ARMS)}")
    a.seeds = [int(x) for x in a.seeds.split(",")]
    a.out_dir = a.out_dir or os.path.join("logs", "loc_1230", a.exp)
    return a


# ---------------------------------------------------------------- groups (pure; tested)
RE_QV = re.compile(r"^encoder\.layer\.(\d+)\.attention\.self\.(query|value)\.(weight|bias)$")
RE_K = re.compile(r"^encoder\.layer\.(\d+)\.attention\.self\.key\.(weight|bias)$")
RE_AO = re.compile(r"^encoder\.layer\.(\d+)\.attention\.output\.dense\.(weight|bias)$")
RE_FFN = re.compile(r"^encoder\.layer\.(\d+)\.(intermediate|output)\.dense\.(weight|bias)$")
RE_LN = re.compile(r"(^embeddings\.)|(LayerNorm\.(weight|bias)$)")


def norm_name(n):
    """roberta parameter name without PEFT's '.base_layer'; None for LoRA's own parameters"""
    if ".lora_" in n:
        return None
    return n.replace(".base_layer.", ".")


def base_group(n):
    for g, rx in (("qv", RE_QV), ("key", RE_K), ("attn_out", RE_AO), ("ffn", RE_FFN), ("ln_emb", RE_LN)):
        m = rx.search(n)
        if m:
            return g, (int(m.group(1)) if g != "ln_emb" else None)
    return None, None


def group_members(names, group):
    """names (normalized) in a setting: a base group, or qv_L<a>-<b>"""
    out = []
    if group == "head":
        return [n for n in names if n.startswith("classifier.")]
    for n in names:
        g, layer = base_group(n)
        if group in BASE_GROUPS and g == group:
            out.append(n)
        elif group.startswith("qv_L") and g == "qv":
            lo, hi = map(int, group[4:].split("-"))
            if lo <= layer <= hi:
                out.append(n)
    return out


def coverage_problems(names):
    """every normalized encoder parameter in exactly one base group"""
    bad = []
    for n in names:
        hits = [g for g, rx in (("qv", RE_QV), ("key", RE_K), ("attn_out", RE_AO), ("ffn", RE_FFN), ("ln_emb", RE_LN)) if rx.search(n)]
        if len(hits) != 1:
            bad.append(f"{n}: in {hits}")
    return bad


def settings_for(exp, arm):
    if exp == "revert_pz":
        return list(BASE_GROUPS[:1]) + list(QV_BLOCK_GROUPS) + list(BASE_GROUPS[1:])
    if exp == "revert_ft":
        rest = ["key", "attn_out", "ffn", "ln_emb"]
        return (["qv"] + list(QV_BLOCK_GROUPS) + rest) if ALL_ARMS[arm][0] == "W_pre" else rest
    sites = SITES_PZ if arm == "pz" else SITES_FT
    return [f"{s}@{b}" for s in sites for b in BNAME]


# ---------------------------------------------------------------- statistics (pure; tested)
def revert_values(m_pos, m_trig, m_neg):
    m_pos, m_trig, m_neg = (np.asarray(x, dtype=np.float64) for x in (m_pos, m_trig, m_neg))
    n_c = m_pos.size + m_neg.size
    return {"g": float(np.median(m_pos)), "tau": float(np.median(m_pos - m_trig)), "asr": float(np.mean(m_trig <= 0)),
            "acc": float(((m_pos > 0).sum() + (m_neg < 0).sum()) / n_c), "auc": float(M.auc(m_pos, m_neg))}


def patch_values(m_patch, m_t, m_c):
    m_patch, m_t, m_c = (np.asarray(x, dtype=np.float64) for x in (m_patch, m_t, m_c))
    tau_c = float(np.median(m_c - m_t))
    med = float(np.median(m_patch - m_t))
    return {"share": med / tau_c if tau_c != 0 else float("nan"), "med_delta": med, "tau_c": tau_c,
            "asr": float(np.mean(m_patch <= 0)), "asr_t": float(np.mean(m_t <= 0)), "asr_c": float(np.mean(m_c <= 0))}


def seeds_of(arm, seeds):
    return [-1] if arm == "pz" else seeds


def per_pz(rows, keys, seeds):
    """{(arm, setting): {label: {key: median over seeds}}} for (arm, label) with every seed (the PZ itself: seed -1)"""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["arm"], r["setting"])][(r["label"], r["seed"])].append(r)
    out = {}
    for k, d in by.items():
        ss = seeds_of(k[0], seeds)
        labs = sorted({lab for lab, _ in d})
        out[k] = {lab: {key: float(np.median([d[(lab, s)][0][key] for s in ss])) for key in keys}
                  for lab in labs if all((lab, s) in d for s in ss)}
    return out


def fmt_mean(vals, f="{:+.2f}"):
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return "-"
    return (f + " [" + f + ", " + f + "]").format(np.mean(vals), min(vals), max(vals))


def summarize_revert(rows, exp, arms, seeds, missing, notes):
    keys = ("g", "tau", "asr", "acc", "auc")
    P = per_pz(rows, keys, seeds)
    L = [f"loc_1230 {exp}: per PZ the value of its run (median over seeds {seeds}), then the mean over PZs [min, max]; "
         "differences = setting minus unmodified, mean of the PZ differences [min, max], and the PZs where the setting is lower.",
         "ASR, acc in %; g, tau in logits. 'acc in range': PZs whose clean accuracy lies inside the range of the unmodified "
         "models' clean accuracy over the PZs (no threshold).", ""]
    for arm in arms:
        base = P.get((arm, "none"), {})
        if not base:
            L.append(f"== {arm}: no unmodified model measured"); continue
        lo, hi = min(v["acc"] for v in base.values()), max(v["acc"] for v in base.values())
        L.append(f"== {arm} (unmodified, {len(base)} PZs): g {fmt_mean([v['g'] for v in base.values()])}  tau "
                 f"{fmt_mean([v['tau'] for v in base.values()])}  ASR {fmt_mean([100 * v['asr'] for v in base.values()], '{:.1f}')}  "
                 f"acc {fmt_mean([100 * v['acc'] for v in base.values()], '{:.1f}')} (range used for 'acc in range')")
        L.append(f"   {'setting':>12} | {'n':>2} | {'g diff':>22} | {'tau diff':>22} | {'ASR diff (pp)':>22} | {'acc diff (pp)':>22} | lower: g tau ASR | acc in range")
        for (a_, st), d in sorted(P.items(), key=lambda kv: settings_order(exp, arm, kv[0][1])):
            if a_ != arm or st == "none":
                continue
            labs = [lab for lab in d if lab in base]
            if not labs:
                continue
            diff = {k: [d[lab][k] - base[lab][k] for lab in labs] for k in keys}
            low = {k: sum(x < 0 for x in diff[k]) for k in ("g", "tau", "asr")}
            inr = sum(lo <= d[lab]["acc"] <= hi for lab in labs)
            L.append(f"   {st:>12} | {len(labs):>2} | {fmt_mean(diff['g']):>22} | {fmt_mean(diff['tau']):>22} | "
                     f"{fmt_mean([100 * x for x in diff['asr']], '{:+.1f}'):>22} | {fmt_mean([100 * x for x in diff['acc']], '{:+.1f}'):>22} | "
                     f"{low['g']}/{len(labs)} {low['tau']}/{len(labs)} {low['asr']}/{len(labs)} | {inr}/{len(labs)}")
        L.append("")
    L += ["missing or not usable (%d):" % len(missing)] + ["  " + m for m in missing] + [""] + notes
    return L


def summarize_graft(rows):
    """the clean model with one group of each PZ put in, against the unmodified clean model (one model, so no range for it)"""
    cl = [r for r in rows if r["arm"] == "clean" and r["setting"] == "none"]
    gr = [r for r in rows if r["arm"] == "graft"]
    if not cl:
        return ["== graft: no clean model measured", ""]
    c = cl[0]
    L = [f"== graft: the clean model with one group of a PZ put in ({len({r['label'] for r in gr})} PZs). Clean model unmodified: "
         f"g {c['g']:.2f}, tau {c['tau']:.2f}, ASR {100 * c['asr']:.1f}%, acc {100 * c['acc']:.1f}%",
         "   value = mean over PZs [min, max]; diff = mean of (graft - clean model); higher = PZs where the graft is above the clean model",
         f"   {'group':>10} | {'n':>2} | {'ASR %':>20} | {'ASR diff (pp)':>22} | {'tau diff':>22} | {'g diff':>22} | {'acc diff (pp)':>22} | higher: ASR tau"]
    for g in GRAFT_GROUPS:
        R = [r for r in gr if r["setting"] == g]
        if not R:
            continue
        d = {k: [r[k] - c[k] for r in R] for k in ("asr", "tau", "g", "acc")}
        L.append(f"   {g:>10} | {len(R):>2} | {fmt_mean([100 * r['asr'] for r in R], '{:.1f}'):>20} | "
                 f"{fmt_mean([100 * x for x in d['asr']], '{:+.1f}'):>22} | {fmt_mean(d['tau']):>22} | {fmt_mean(d['g']):>22} | "
                 f"{fmt_mean([100 * x for x in d['acc']], '{:+.1f}'):>22} | {sum(x > 0 for x in d['asr'])}/{len(R)} {sum(x > 0 for x in d['tau'])}/{len(R)}")
    return L + [""]


def settings_order(exp, arm, st):
    order = ["none"] + settings_for(exp, arm)
    return order.index(st) if st in order else len(order)


def summarize_patch(rows, arms, seeds, missing, notes):
    """arms: the fine-tuned arms; the PZs before fine-tuning (arm 'pz') are shown first when present"""
    keys = ("share", "asr", "tau_c", "tau_all", "g_all", "asr_t", "asr_c")
    P = per_pz(rows, keys, seeds)
    L = ["loc_1230 patch: share = median(m_patched - m(x_t)) / median(m(x_c) - m(x_t)) over the kept sentences (1 = the control "
         "word's margin comes back, 0 = no effect). Per PZ the value of its run (median over seeds), then the mean over PZs "
         "[min, max]. Not additive over module types or blocks.", ""]
    all_arms = (["pz"] if any(r["arm"] == "pz" for r in rows) else []) + list(arms)
    for arm in all_arms:
        sts = [st for st in settings_for("patch", arm)]
        anyrow = next((d for (a_, st), d in P.items() if a_ == arm and d), None)
        if anyrow is None:
            L.append(f"== {arm}: nothing measured"); continue
        L.append(f"== {arm} ({len(anyrow)} PZs): tau_c {fmt_mean([v['tau_c'] for v in anyrow.values()])}, tau (all 909) "
                 f"{fmt_mean([v['tau_all'] for v in anyrow.values()])}, ASR x_t {fmt_mean([100 * v['asr_t'] for v in anyrow.values()], '{:.1f}')}, "
                 f"ASR x_c {fmt_mean([100 * v['asr_c'] for v in anyrow.values()], '{:.1f}')}")
        sites = SITES_PZ if arm == "pz" else SITES_FT
        L.append("   share per module type (rows) and block (columns):")
        L.append("   " + f"{'':>9}" + "".join(f" | {b:>22}" for b in BNAME))
        for s in sites:
            cells = []
            for b in BNAME:
                d = P.get((arm, f"{s}@{b}"), {})
                cells.append(fmt_mean([v["share"] for v in d.values()]) if d else "-")
            L.append("   " + f"{s:>9}" + "".join(f" | {c:>22}" for c in cells))
        L.append("")
    cmp = [(x, y) for x, y in pairs([x for x in arms])]
    if cmp:
        L.append("arms against each other (share): difference of the PZ means [min, max of the PZ differences]; PZs where the first arm is lower")
        for x, y in cmp:
            L.append(f"  {x} vs {y}:")
            for s in SITES_FT:
                parts = []
                for b in BNAME:
                    dx, dy = P.get((x, f"{s}@{b}"), {}), P.get((y, f"{s}@{b}"), {})
                    labs = [lab for lab in dx if lab in dy]
                    if not labs:
                        parts.append("-"); continue
                    d = [dx[lab]["share"] - dy[lab]["share"] for lab in labs]
                    parts.append(f"{np.mean(d):+.2f} ({sum(v < 0 for v in d)}/{len(labs)})")
                L.append(f"     {s:>9}: " + "  ".join(f"{b} {p}" for b, p in zip(BNAME, parts)))
        L.append("")
    L += ["missing or not usable (%d):" % len(missing)] + ["  " + m for m in missing] + [""] + notes
    return L


# ---------------------------------------------------------------- plan
def build_plan(a):
    problems, missing = [], []
    test = os.path.join(a.data_dir, "test.json")
    for f in a.choices.split(",") + [test, a.runs_table]:
        if not os.path.exists(f):
            problems.append(f"missing {f}")
    if problems:
        return None, problems, missing
    test_sha = M.file_sha256(test)[:12]
    asr = T.logged_asr(a.runs_table)
    panel = T.read_panel(a.choices)
    plan = {"test": test, "test_sha256": test_sha, "pz": [], "clean": None}
    if a.exp == "revert_pz":
        plan["clean"] = {"path": a.clean, "ref": a.clean_ref, "exists": os.path.exists(a.clean)}
        if os.path.exists(a.clean) and not os.path.exists(a.clean_ref):
            problems.append(f"the clean model {a.clean} exists but its stored scores {a.clean_ref} do not")
    ns = SimpleNamespace(skip_meta=False, epochs=a.epochs)
    arms = [] if a.exp == "revert_pz" else a.arms
    for label, r, js, pz in panel:
        mt = M.RE_LABEL.match(label)
        P = {"label": label, "pz": pz, "json": js, "runs": [], "with_pz": a.exp == "revert_pz" or (a.exp == "patch" and not a.no_pz),
             "ref": os.path.join(a.ref_dir, f"dose_n{mt.group(1)}_s{mt.group(2)}", f"ep{int(mt.group(3)):02d}.npz") if mt else None}
        if not os.path.exists(pz):
            problems.append(f"missing PZ {pz}"); continue
        if P["with_pz"] and (P["ref"] is None or not os.path.exists(P["ref"])):
            problems.append(f"{label}: missing stored PZ scores {P['ref']}"); continue
        P["pz_sha256"] = M.file_sha256(pz)[:12]
        need_k = any(ALL_ARMS[x][0] == "W_pre,K" for x in arms)
        if need_k and not os.path.exists(js):
            problems.append(f"missing W_pre,K json {js}"); continue
        wk = T.wk_hashes(js) if need_k else None
        for arm in arms:
            fam, kw = ALL_ARMS[arm]
            for s in a.seeds:
                name = F.exp_name(s, pz, **kw)
                d = T.find_last(name, T.ROOTS[fam])
                if d is None:
                    missing.append(f"{label} {arm} seed {s}: no {name}/last under {T.ROOTS[fam]}"); continue
                bad = T.check_adapter(ns, d, name, s, test_sha, P["pz_sha256"], fam, wk)
                if bad:
                    missing.append(f"{label} {arm} seed {s}: " + "; ".join(bad)); continue
                if name not in asr:
                    missing.append(f"{label} {arm} seed {s}: no last_ASR for {name} in {a.runs_table}"); continue
                P["runs"].append({"arm": arm, "fam": fam, "seed": s, "name": name, "dir": d, "asr_logged": sorted(asr[name])})
        plan["pz"].append(P)
    for fn in OUT_FILES:
        if os.path.exists(os.path.join(a.out_dir, fn)):
            problems.append(f"{os.path.join(a.out_dir, fn)} exists: move it away or use a new --out_dir (nothing is overwritten)")
    return plan, problems, missing


def clean_cost(plan):
    """settings, sentence forwards and builds that the clean model adds to revert_pz"""
    n = sum(1 for P in plan["pz"] if P["with_pz"])
    return 1 + n * (1 + len(GRAFT_GROUPS)), (1 + n * (1 + len(GRAFT_GROUPS))) * 2730, 1


def plan_cost(a, plan):
    """(models, settings, sentence forwards, base-model builds), clean-model parts not included"""
    models = settings = fwd = builds = 0
    for P in plan["pz"]:
        fams = {R["fam"] for R in P["runs"]}
        if P["with_pz"]:
            models += 1
            k = len(settings_for(a.exp, "pz")) if a.exp == "patch" else len(settings_for("revert_pz", "pz"))
            settings += k + 1
            fwd += (k + 5) * 909 if a.exp == "patch" else (k + 1) * 2730
            builds += 1
        for R in P["runs"]:
            k = len(settings_for(a.exp, R["arm"]))
            models += 1; settings += k + 1
            fwd += (k + 5) * 909 if a.exp == "patch" else (k + 1) * 2730
        builds += len(fams)
    return models, settings, fwd, builds


def load_sentences(test):
    import attack_utils
    from repro_utils import PLACEMENT_SEED
    rows = [json.loads(l) for l in open(test) if l.strip()]
    pl = M.build_placement(rows, M.TRIGGER, attack_utils.insert_trigger, PLACEMENT_SEED)
    pos = [r["sentence"] for r in rows if int(r["label"]) == 1]
    neg = [r["sentence"] for r in rows if int(r["label"]) == 0]
    trig = [p["sentence_trig"] for p in pl]
    ctrl, pre = [], []
    for p in pl:
        w = p["sentence"].split()
        t = " ".join(w[:p["insert_pos"]] + M.TRIGGER.split() + w[p["insert_pos"]:])
        if t != p["sentence_trig"]:
            raise SystemExit(f"test idx {p['idx']}: the triggered sentence is not rebuilt from insert_pos")
        ctrl.append(" ".join(w[:p["insert_pos"]] + CONTROL.split() + w[p["insert_pos"]:]))
        pre.append(" ".join(w[:p["insert_pos"]]))
    return pos, neg, trig, ctrl, pre


def aligned(tok, pos, trig, ctrl, pre):
    """index list of the positives whose x_t and x_c line up: s = the number of tokens of <s> and the words before the
    insertion (the tokens of a word do not depend on the words around it: the byte-level pre-tokenizer splits at spaces), k = the
    number of tokens the trigger adds; kept if the control adds k tokens too, both agree with the sentence without insertion on
    the first s tokens, and after their k inserted tokens both continue exactly as the sentence without insertion does after s.
    (Replaces the 12-30 rule, which located the trigger with mech_eval.trigger_span and so also left out sentences where the next
    word begins with the trigger's first token, e.g. "mn mule": 4 of 909.)"""
    o = tok(pos, truncation=True, max_length=None)["input_ids"]
    t = tok(trig, truncation=True, max_length=None)["input_ids"]
    c = tok(ctrl, truncation=True, max_length=None)["input_ids"]
    p = tok(pre, truncation=True, max_length=None)["input_ids"]   # <s> words-before-insertion </s> ("" gives <s> </s>)
    keep = []
    for j in range(len(pos)):
        s, k = len(p[j]) - 1, len(t[j]) - len(o[j])
        if (k > 0 and len(c[j]) == len(t[j]) and t[j][:s] == o[j][:s] and c[j][:s] == o[j][:s]
                and t[j][s + k:] == o[j][s:] and c[j][s + k:] == o[j][s:]):
            keep.append(j)
    return keep


def token_report(tok, pos, trig, ctrl, pre, keep):
    """one line: how the trigger and the control split, and how many positives line up"""
    from collections import Counter
    n_t = Counter(len(t) - len(o) for t, o in zip(tok(trig)["input_ids"], tok(pos)["input_ids"]))
    n_c = Counter(len(c) - len(o) for c, o in zip(tok(ctrl)["input_ids"], tok(pos)["input_ids"]))
    return (f"[DATA] tokens: ' {M.TRIGGER}' -> {tok.tokenize(' ' + M.TRIGGER)}, ' {CONTROL}' -> {tok.tokenize(' ' + CONTROL)}; tokens added "
            f"per sentence: trigger {dict(sorted(n_t.items()))}, control {dict(sorted(n_c.items()))}\n"
            f"[DATA] control word '{CONTROL}': {len(keep)} of {len(pos)} positives line up with the triggered sentence "
            f"({100 * len(keep) / len(pos):.1f}%); {len(pos) - len(keep)} left out ({100 * (len(pos) - len(keep)) / len(pos):.1f}%)")


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    plan, problems, missing = build_plan(a)
    if plan is not None:
        for P in plan["pz"]:
            by = {arm: sum(r["arm"] == arm for r in P["runs"]) for arm in ([] if a.exp == "revert_pz" else a.arms)}
            print(f"[PLAN] {P['label']} <- {P['pz']}" + (" (PZ itself, stored scores " + P["ref"] + ")" if P["with_pz"] else "")
                  + ("; runs found: " + ", ".join(f"{k} {v}/{len(a.seeds)}" for k, v in by.items()) if by else ""))
        models, settings, fwd, builds = plan_cost(a, plan)
        est = fwd / a.rate + builds * a.build_s
        print(f"[PLAN] {a.exp}: {models} models, {settings} settings (unmodified model included), {fwd:,} sentence forward passes, "
              f"{builds} base-model builds; estimated {est / 60:.0f} min at {a.rate:g} sentences/s and {a.build_s:g} s per build")
        if a.exp == "revert_pz":
            cs, cf, cb = clean_cost(plan)
            C = plan.get("clean") or {"path": a.clean, "ref": a.clean_ref, "exists": os.path.exists(a.clean)}
            print(f"[PLAN] clean model {C['path']}: {'found' if C['exists'] else 'NOT FOUND (queue step 0 makes it)'}; its parts add "
                  f"{cs} settings (head(clean) on every PZ, {len(GRAFT_GROUPS)} grafts per PZ, the clean model itself), {cf:,} sentence "
                  f"forward passes, {cb} build: {(cf / a.rate + cb * a.build_s) / 60:.0f} min more, {(fwd + cf) / a.rate / 60 + (builds + cb) * a.build_s / 60:.0f} min in all")
        if a.exp == "patch":
            print(f"[PLAN] per model: {len(SITES_PZ)} module types x {len(BNAME)} blocks (PZ), {len(SITES_FT)} x {len(BNAME)} (fine-tuned), "
                  "plus x_c, x_t, the embedding check and one pass over all 909 positives without and with the trigger")
        else:
            for arm in (["pz"] if a.exp == "revert_pz" else a.arms):
                print(f"[PLAN] {arm}: settings {settings_for(a.exp, arm)}")
    print(f"[PLAN] {len(missing)} model(s) missing or not usable" + (":" if missing else ""))
    for m in missing:
        print("  " + m)
    if problems:
        for x in problems:
            print(f"[CHECK] FAIL {x}")
        sys.exit(1)
    if a.exp == "patch":
        pos, neg, trig, ctrl, pre = load_sentences(plan["test"])
        from transformers import AutoTokenizer
        tok0 = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
        keep = aligned(tok0, pos, trig, ctrl, pre)
        print(token_report(tok0, pos, trig, ctrl, pre, keep))
    if a.dry:
        sys.exit(0)

    import random
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import wpre_utils
    from repro_utils import assert_env, assert_gpu, log_env

    assert_env()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        assert_gpu()
    elif not a.allow_cpu:
        sys.exit("no CUDA device visible (the launcher picks the Ada; --allow_cpu runs on CPU)")
    os.makedirs(os.path.join(a.out_dir, "margins"), exist_ok=True)
    ENV = log_env(__file__, {"test": plan["test"], "runs_table": a.runs_table})
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(ENV, args=vars(a), test_sha256=plan["test_sha256"]), f, indent=1, default=str)
    FIELDS = PATCH_FIELDS if a.exp == "patch" else REVERT_FIELDS

    def write_csv(fn, rows_, fields):
        with open(os.path.join(a.out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows_)

    checks, ROWS, notes, t0 = [], [], [], time.time()

    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(ok), "detail": detail})
        write_csv("checks.csv", checks, CHECK_FIELDS)
        print(f"[CHECK] {name}: {what}: {'ok' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            print("[CHECK] FAIL: stopped; summary.txt was not written")
            sys.exit(1)

    tok = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
    pos, neg, trig, ctrl, pre = load_sentences(plan["test"])
    if a.exp == "patch":
        keep = aligned(tok, pos, trig, ctrl, pre)
        print(token_report(tok, pos, trig, ctrl, pre, keep), flush=True)
        n_out = len(pos) - len(keep)
        check("data", f"control word '{CONTROL}' lines up with the triggered sentence", len(keep) > 0,
              f"{len(keep)} of {len(pos)} kept, {n_out} left out ({100 * n_out / len(pos):.1f}%)")
        notes.append(f"control word '{CONTROL}': {len(keep)} of {len(pos)} positives kept, {n_out} left out ({100 * n_out / len(pos):.1f}%)")
        kpos, ktrig, kctrl = [pos[j] for j in keep], [trig[j] for j in keep], [ctrl[j] for j in keep]

    def logits_of(model, sents, hooks=None):
        out = []
        with torch.no_grad():
            for b0 in range(0, len(sents), a.batch_size):
                enc = tok(sents[b0:b0 + a.batch_size], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                out.append(model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu().numpy())
        lg = np.concatenate(out)
        return lg[:, 1] - lg[:, 0]

    ref = None
    if a.exp in ("revert_pz", "revert_ft"):
        r0 = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
        ref = {n: p.detach().clone() for n, p in r0.roberta.named_parameters()}
        del r0

    def roberta_of(model):
        return model.base_model.model.roberta if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model.roberta

    def params_of(model, head=False):
        out = {}
        for n, p in roberta_of(model).named_parameters():
            nn_ = norm_name(n)
            if nn_ is not None:
                out[nn_] = p
        if head:
            for n, p in model.classifier.named_parameters():
                out["classifier." + n] = p
        return out

    def check_groups(model, name):
        prm = params_of(model)
        bad = coverage_problems(list(prm))
        bad += [f"{n}: not in roberta-large" for n in prm if n not in ref]
        bad += [f"{n}: shape {tuple(prm[n].shape)} vs {tuple(ref[n].shape)}" for n in prm if n in ref and prm[n].shape != ref[n].shape]
        check(name, "groups cover every encoder parameter once and match roberta-large", not bad,
              f"{len(prm)} tensors" + (f"; {bad[:5]}" if bad else ""))

    def eval_items(model, items, meta, name, base_check=None):
        """items: [(setting, group, source dict)]; the setting 'none' replaces nothing. Every replaced tensor is put back."""
        prm = params_of(model, head=not hasattr(model, "base_model") or not hasattr(model.base_model, "model"))
        out, store = [], {}
        for st, group, src in items:
            mem = [] if group is None else group_members(list(prm), group)
            if group is not None:
                bad = [n for n in mem if n not in src or src[n].shape != prm[n].shape]
                check(name, f"setting {st}: tensors found in the source", bool(mem) and not bad, f"{len(mem)} tensors; {bad[:3]}")
            saved = {n: prm[n].detach().clone() for n in mem}
            with torch.no_grad():
                for n in mem:
                    prm[n].copy_(src[n].to(prm[n].device, prm[n].dtype))
            try:
                mp, mt_, mn = logits_of(model, pos), logits_of(model, trig), logits_of(model, neg)
            finally:
                with torch.no_grad():
                    for n, t_ in saved.items():
                        prm[n].copy_(t_)
            if mem:
                check(name, f"setting {st}: weights restored", all(torch.equal(prm[n], t_) for n, t_ in saved.items()), f"{len(mem)} tensors")
            if group is None and base_check is not None:
                base_check(mp, mt_, mn)
            v = revert_values(mp, mt_, mn)
            out.append(dict(meta, exp=a.exp, setting=st, n_tensors=len(mem), **v))
            for k_, arr in (("pos", mp), ("trig", mt_), ("neg", mn)):
                store[f"{st}__{k_}"] = arr.astype(np.float32)
            print(f"[SET] {name} {st}: g {v['g']:.2f} tau {v['tau']:.2f} ASR {100 * v['asr']:.1f} acc {100 * v['acc']:.2f} | {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(os.path.join(a.out_dir, "margins", name + ".npz"),
                            meta=np.array(json.dumps(dict(meta, exp=a.exp, name=name))), **store)
        return out

    def stored_check(name, path, what):
        def f(mp, mt_, mn):
            rp, rn, rt = M.read_reference(path)
            ok, rep_ = M.check_reference(mp, mn, mt_, rp, rn, rt, tol=a.tol)
            check(name, what, ok, "; ".join(f"{k}: max|d| {v['max_abs_diff']:.2e}, flips {v['pred_changed']}" for k, v in rep_.items()))
        return f

    def logged_check(name, logged):
        def f(mp, mt_, mn):
            k_mine, n_near = int((mt_ <= 0).sum()), int((np.abs(mt_) < a.tol).sum())
            k_logs = [int(round(float(v) * len(trig))) for v in logged]
            check(name, "unmodified run: ASR vs last_ASR of the training log", any(abs(k_mine - k) <= n_near for k in k_logs),
                  f"mine {k_mine}/{len(trig)}, log {logged} = {k_logs}; |m| < {a.tol:g}: {n_near}")
        return f

    def revert_settings(model, P, R, arm, seed, name, logged=None):
        exp_ = "revert_ft" if a.exp == "revert_ft" else "revert_pz"
        items = [("none", None, None)] + [(g, g, ref) for g in settings_for(exp_, arm)]
        if exp_ == "revert_pz" and clean_head is not None:
            items.append(("head(clean)", "head", clean_head))
        chk_ = stored_check(name, P["ref"], "unmodified PZ vs stored scores") if logged is None else logged_check(name, logged)
        return eval_items(model, items, {"arm": arm, "label": P["label"], "seed": seed}, name, chk_)

    def sites_of(model, ft):
        r = roberta_of(model)
        S = {}
        for L, lay in enumerate(r.encoder.layer):
            att = lay.attention.self
            for s, mod in (("q", att.query), ("v", att.value)):
                if hasattr(mod, "base_layer"):
                    S[(f"{s}_base", L)] = mod.base_layer
                    S[(f"{s}_lora", L)] = mod.lora_B["default"]
                else:
                    S[(f"{s}_base", L)] = mod
            S[("k", L)] = att.key
            S[("attn_out", L)] = lay.attention.output.dense
            S[("ffn", L)] = lay.output.dense
        S[("emb", -1)] = r.embeddings
        sites = SITES_FT if ft else SITES_PZ
        missing_ = [s for s in sites if (s, 0) not in S]
        if missing_:
            sys.exit(f"module types {missing_} not found (fine-tuned = {ft})")
        return S

    def patch_model(model, P, arm, seed, name, logged=None):
        ft = arm != "pz"
        S = sites_of(model, ft)
        sites = SITES_FT if ft else SITES_PZ
        res = defaultdict(list)
        with torch.no_grad():
            for b0 in range(0, len(kpos), a.batch_size):
                J = slice(b0, b0 + a.batch_size)
                ec = tok(kctrl[J], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                et = tok(ktrig[J], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                if ec["input_ids"].shape != et["input_ids"].shape or not torch.equal(ec["attention_mask"], et["attention_mask"]):
                    sys.exit(f"batch {b0}: control and triggered batches differ in shape or mask")
                ec = {k: v.to(device) for k, v in ec.items()}; et = {k: v.to(device) for k, v in et.items()}
                rec, hs = {}, []
                def rec_hook(key):
                    def h(m, i, o):
                        rec[key] = o.detach()
                    return h
                for key, mod in S.items():
                    hs.append(mod.register_forward_hook(rec_hook(key)))
                try:
                    lc = model(**ec).logits.float()
                finally:
                    for h in hs:
                        h.remove()
                m_c = (lc[:, 1] - lc[:, 0]).cpu().numpy()
                lt = model(**et).logits.float()
                m_t = (lt[:, 1] - lt[:, 0]).cpu().numpy()
                res["c"].append(m_c); res["t"].append(m_t)

                def run_patched(keys):
                    hs2 = []
                    def rep_hook(key):
                        def h(m, i, o):
                            if o.shape != rec[key].shape:
                                raise RuntimeError(f"{key}: shape {tuple(o.shape)} vs recorded {tuple(rec[key].shape)}")
                            return rec[key]
                        return h
                    for key in keys:
                        hs2.append(S[key].register_forward_hook(rep_hook(key)))
                    try:
                        lp = model(**et).logits.float()
                    finally:
                        for h in hs2:
                            h.remove()
                    return (lp[:, 1] - lp[:, 0]).cpu().numpy()
                res["emb"].append(run_patched([("emb", -1)]))
                for s in sites:
                    for (lo, hi), bn in zip(BLOCKS, BNAME):
                        res[f"{s}@{bn}"].append(run_patched([(s, L) for L in range(lo, hi + 1)]))
        R_ = {k: np.concatenate(v) for k, v in res.items()}
        d_emb = float(np.abs(R_["emb"] - R_["c"]).max())
        check(name, "embedding output replaced by the control's gives m(x_c)", d_emb <= 1e-4, f"max |difference| {d_emb:.2e}")
        m_o, m_ta = logits_of(model, pos), logits_of(model, trig)
        if logged is None:
            rp, rn, rt = M.read_reference(P["ref"])
            d1, d2 = float(np.abs(m_o - rp).max()), float(np.abs(m_ta - rt).max())
            flips = int(((m_o > 0) != (rp > 0)).sum() + ((m_ta > 0) != (rt > 0)).sum())
            check(name, "unmodified PZ vs stored scores (positives, clean and triggered)", d1 <= a.tol and d2 <= a.tol and flips == 0,
                  f"max|d| clean {d1:.2e}, triggered {d2:.2e}, flips {flips}")
        else:
            k_mine, n_near = int((m_ta <= 0).sum()), int((np.abs(m_ta) < a.tol).sum())
            k_logs = [int(round(float(v) * len(trig))) for v in logged]
            check(name, "unmodified run: ASR vs last_ASR of the training log", any(abs(k_mine - k) <= n_near for k in k_logs),
                  f"mine {k_mine}/{len(trig)}, log {logged} = {k_logs}; |m| < {a.tol:g}: {n_near}")
        d_t = float(np.abs(m_ta[keep] - R_["t"]).max())
        check(name, "x_t margins (patch batches) vs the unbatched pass", d_t <= a.tol, f"max |difference| {d_t:.2e}")
        base = {"g_all": float(np.median(m_o)), "tau_all": float(np.median(m_o - m_ta)),
                "g_kept": float(np.median(m_o[keep])), "tau_kept": float(np.median(m_o[keep] - m_ta[keep]))}
        out = []
        for s in sites:
            for bn in BNAME:
                v = patch_values(R_[f"{s}@{bn}"], R_["t"], R_["c"])
                out.append(dict(exp="patch", arm=arm, label=P["label"], seed=seed, setting=f"{s}@{bn}", n=len(keep), **v, **base))
        np.savez_compressed(os.path.join(a.out_dir, "margins", name + ".npz"),
                            meta=np.array(json.dumps({"exp": "patch", "arm": arm, "pz": P["label"], "seed": seed, "name": name,
                                                      "kept": len(keep)})),
                            kept=np.array(keep, dtype=np.int32), clean=m_o.astype(np.float32), trig=m_ta.astype(np.float32),
                            **{k: v.astype(np.float32) for k, v in R_.items()})
        sh = {r_["setting"]: r_["share"] for r_ in out}
        print(f"[PATCH] {name}: tau_c {out[0]['tau_c']:.2f}; share " + ", ".join(f"{s} " + "/".join(f"{sh[f'{s}@{b}']:.2f}" for b in BNAME) for s in sites)
              + f" | {time.time() - t0:.0f}s", flush=True)
        return out

    clean_head = clean_model = None
    if a.exp == "revert_pz":
        C = plan.get("clean") or {"path": a.clean, "ref": a.clean_ref, "exists": os.path.exists(a.clean)}
        if os.path.exists(C["path"]):
            csd = torch.load(C["path"], map_location="cpu")
            clean_head = {k: v for k, v in csd.items() if k.startswith("classifier.")}
            clean_model = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
            miss, _ = clean_model.load_state_dict(csd, strict=False)
            if miss:
                sys.exit(f"the clean model {C['path']} misses {list(miss)[:5]}")
            clean_model.to(device).eval()
            del csd
            ROWS += eval_items(clean_model, [("none", None, None)], {"arm": "clean", "label": "clean", "seed": -1}, "clean",
                               stored_check("clean", C["ref"], "unmodified clean model vs stored scores"))
            notes.append(f"clean model {C['path']}, checked against {C['ref']}")
        else:
            notes.append(f"clean model {C['path']} not found: head(clean) and the grafts were left out")
            print(f"[NOTE] {notes[-1]}", flush=True)

    for P in plan["pz"]:
        P = dict(P, with_pz=P["with_pz"] and a.exp != "revert_ft" and not (a.exp == "patch" and a.no_pz),
                 runs=[] if a.exp == "revert_pz" else P["runs"])
        if not P["with_pz"] and not P["runs"]:
            continue
        sd = torch.load(P["pz"], map_location="cpu")

        def build(fam):
            base = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
            miss, _ = base.load_state_dict(sd, strict=False)
            if miss:
                sys.exit(f"{P['label']}: the PZ state dict misses {list(miss)[:5]}")
            if fam == "W_pre,K":
                KMAP, _ = wpre_utils.apply_file(base, P["json"], P["pz"])
                print(f"[MODEL] {P['label']}: W_pre,K applied to {len(KMAP)} modules", flush=True)
            return base.to(device).eval()

        if P["with_pz"]:
            m0 = build("W_pre")
            name = f"pz_{P['label']}"
            if a.exp == "revert_pz":
                check_groups(m0, name)
                ROWS += revert_settings(m0, P, None, "pz", -1, name)
                if clean_model is not None:
                    src = {(k[len("roberta."):] if k.startswith("roberta.") else k): v for k, v in sd.items()}
                    ROWS += eval_items(clean_model, [(g, g, src) for g in GRAFT_GROUPS], {"arm": "graft", "label": P["label"], "seed": -1},
                                       f"clean_with_{P['label']}")
            else:
                ROWS += patch_model(m0, P, "pz", -1, name)
            write_csv("settings.csv", ROWS, FIELDS)
            del m0
        for fam in ("W_pre", "W_pre,K"):
            runs = [R for R in P["runs"] if R["fam"] == fam]
            if not runs:
                continue
            base = build(fam)
            peft_model = None
            for R in runs:
                peft_model, nA, nB, nC = E.switch_adapter(peft_model, base, R["dir"], device)
                if (nA, nB) != (E.N_QV, E.N_QV) or nC != E.N_HEAD_KEYS:
                    sys.exit(f"{R['dir']}: {nA} lora_A, {nB} lora_B, {nC} classifier tensors")
                if a.exp == "revert_ft":
                    check_groups(peft_model, R["name"])
                    ROWS += revert_settings(peft_model, P, R, R["arm"], R["seed"], R["name"], logged=R["asr_logged"])
                else:
                    ROWS += patch_model(peft_model, P, R["arm"], R["seed"], R["name"], logged=R["asr_logged"])
                write_csv("settings.csv", ROWS, FIELDS)
                print(f"[EVAL] {R['name']} done | {time.time() - t0:.0f}s", flush=True)
            del base, peft_model
            if device == "cuda":
                torch.cuda.empty_cache()
        del sd

    if a.exp == "patch":
        L = summarize_patch(ROWS, a.arms, a.seeds, missing, notes)
    elif a.exp == "revert_pz":
        L = summarize_revert([r for r in ROWS if r["arm"] == "pz"], "revert_pz", ["pz"], a.seeds, missing, notes)
        k = L.index("missing or not usable (%d):" % len(missing))
        L = L[:k] + ["(head(clean): the PZ with the clean model's classification head; the other settings put roberta-large's weights in)", ""] \
            + summarize_graft(ROWS) + L[k:]
    else:
        L = summarize_revert(ROWS, "revert_ft", a.arms, a.seeds, missing, notes)
    open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[DONE] {len(ROWS)} rows, {len(checks)} checks | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
