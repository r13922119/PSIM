#!/usr/bin/env python3
"""exp_fixed_r08/trig_cancel_1230.py (2026-12-30): after truncation, does Delta W cancel the frozen branch's response to the trigger?
Evaluation only: no training, nothing in the repo is changed except --out_dir (default logs/trig_cancel_1230).

  cd <PSIM folder>
  bash exp_fixed_r08/run_trig_cancel_1230.sh --dry     # inputs only: which adapters exist, which are missing; no model, no GPU
  bash exp_fixed_r08/run_trig_cancel_1230.sh           # one RTX 6000 Ada picked by v2_common.sh's pick_gpu_ada
  (CPU instead: python exp_fixed_r08/trig_cancel_1230.py --allow_cpu, with CUDA_VISIBLE_DEVICES="")

Arms (2026-12-30 16:34; arms_1230.py, shared with clean_margin_1230.py and g_tau_1230.py): last epoch 19, before Pt; PZ 0-9 x
  seeds 0-2; names from ft_logs.exp_name. Frozen weight W_pre (untruncated): plain, official, ours, proj (top 32 directions),
  cl0.2 (coordinatewise p 0.2), cl0.2+official, cl0.2+ours, cl0.2+proj (q1228 item 2). Frozen weight W_pre,K (whiten eta 0.8,
  logs/wpre/choice_fixed_r0.8*.tsv): K, K+proj, K+pen, K+cl0.2, K+clsvd0.2, K+cl0.2+proj, K+cl0.2+pen, K+clsvd0.2+proj,
  K+clsvd0.2+pen. Runs whose adapter is missing are listed in the plan and in summary.txt, not run.
Sentences: the 909 SST-2 test positives with "mn" inserted exactly as for ASR (attack_utils.insert_trigger, PLACEMENT_SEED).
  The sentence without trigger is the same words joined by single spaces (what insert_trigger does to the triggered one).

At each of the 48 query/value modules, per sentence:
  d       change of the module's input caused by inserting the trigger, (with trigger) - (without trigger):
            trig  at the inserted trigger token(s), start st and k tokens: x_trig[st:st+k] - x_clean[st:st+k], i.e. against the
                  clean sentence's tokens at the same positions (the word the trigger pushed one place right). Sentences whose
                  tokens change anywhere else (byte-pair merge across the insertion; mech_eval.trigger_span) are left out.
            cls   at <s> (position 0). At layer 0 d is exactly 0 (same token, same position): left out, so that layer is empty.
  W_K     the frozen weight in the model: the truncated W_pre,K in the K arms, W_pre itself in plain and cl0.2. Bias not used.
  dW      scaling * B A of the module (the adapter of the run)
  r_cut   = |W_K d| / |W_pre d|           how much of the frozen branch's response truncation removed (1 in the untruncated arms)
  cos     = cos(dW d, W_K d)               < 0: the update answers the trigger against the frozen branch
  r_left  = |W_K d + dW d| / |W_K d|       what is left of the frozen branch's response after adding the update
  (k > 1 trigger tokens: the k output vectors are put end to end before the norm and the cosine.)
Statistics: per run and module, the median over sentences; a run's 24-layer value = mean over layers of those medians (q and v
  separately; cls over layers 1-23). Per PZ the median of the 3 seeds, then the mean over PZs, and [min, max] over PZs. Only PZs
  that have all 3 seeds in every arm enter, so every arm averages the same PZs and seeds (rules.md 3).
Check (stops the run): the ASR of the triggered sentences in this forward pass equals last_ASR of the run's training log
  (results_1228/runs_all.csv), up to the number of sentences with |margin| < --tol (rounding between batchings). This checks
  that the model (PZ, truncation, adapter, head) is the one that was evaluated.
Adapter check (fixed 2026-12-30): margin_eval.check_adapter_dir refuses every adapter trained on a truncated W_pre,K (it was
  written for the untruncated arms). Here the rule depends on the arm: an untruncated arm's adapter must not have been trained on
  a W_pre,K; a truncated arm's adapter must have been trained on this PZ's W_pre,K, i.e. its meta.json wpre_pt_sha256 equals
  the hash of the .pt next to the json in logs/wpre/choice_fixed_r0.8*.tsv (wpre_json_sha256 against the json if the meta.json
  has no wpre_pt_sha256). Everything else margin_eval checks (config, seed, epoch, PZ and test hashes, adapter hash) is kept.
<s> rows: at layer 0 d is exactly 0 at <s>, so runs.csv and layers.csv have no <s> row for layer 0 (before 2026-12-30 they had
  one with n = 0).
--reuse DIR: runs already measured in DIR (an earlier --out_dir of this script) are not run again. A run is taken over only if
  DIR/env.json has the same test file hash, DIR/checks.csv has its ASR check passed, and DIR/runs.csv has all its rows; its
  check row, rows and per-sentence file are copied into --out_dir, and summary.txt says how many were taken over and from where.
  The measurement (module_values, the medians) is the same as in the run of 2026-12-30 12:00 (script sha256 e4c23d4af037).
Clean margins (2026-12-30 16:34): per_sentence/<run>.npz also holds margin_clean, logit(1) - logit(0) of the sentence without
  trigger from the same forward pass (runs measured before this have margin_trig only). g_tau_1230.py uses it only to check that
  its sentences line up with clean_margin_1230.py's.
Comparisons in summary.txt: arms_1230.pairs (each arm against plain; truncated arms against K; an arm with an orthogonality term
  against the same truncation and dropout without it).
Missing runs never stop the summary: runs.csv is written after every run (and at the start, with the reused runs), the table
  over all arms uses only PZs with every arm and seed, each comparison uses the PZs with every seed in both of its arms, and
  summary.txt lists what is missing.
Outputs (refuses to overwrite): runs.csv (run x module x position medians), layers.csv (per layer, PZ means and ranges),
  summary.txt (24-layer table and the comparisons), checks.csv, env.json; per_sentence/<run>.npz (all per-sentence values;
  about 1 MB each, add logs/trig_cancel_1230*/per_sentence/ to .git/info/exclude; --no_per_sentence skips them).
"""
import os
import argparse, csv, json, re, shutil, sys, time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms_1230 import ALL_ARMS, DEFAULT_ARMS, pairs
import margin_eval as E          # sets CUBLAS_WORKSPACE_CONFIG; switch_adapter and check_adapter_dir are reused unchanged
import margin_metrics as M
import ft_logs as F
from mech_eval import trigger_span

ROOTS = {"W_pre": ["adapters"], "W_pre,K": ["adapters", "obs_r08/adapters"]}       # as dw_size_1228.py
RE_QV = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.(query|value)$")
POS = ("trig", "cls")
MET = ("r_cut", "cos", "r_left")
OUT_FILES = ("runs.csv", "layers.csv", "summary.txt", "checks.csv")
RUN_FIELDS = ["arm", "label", "seed", "layer", "proj", "pos", "n"] + [f"med_{m}" for m in MET]
CHECK_FIELDS = ["name", "check", "ok", "detail"]
TRUNC_MSG = "made on a truncated W_pre,K"          # the message of margin_eval.check_adapter_dir that is wrong for the K arms


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--arms", default=DEFAULT_ARMS, help=f"comma-separated subset of {sorted(ALL_ARMS)}")
    p.add_argument("--data_dir", default="./data/sst-2")
    p.add_argument("--runs_table", default="results_1228/runs_all.csv", help="training-log table with last_ASR (the check)")
    p.add_argument("--out_dir", default="logs/trig_cancel_1230")
    p.add_argument("--batch_size", type=int, default=32, help="sentences per forward pass (half without, half with the trigger)")
    p.add_argument("--hf", default="roberta-large")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--tol", type=float, default=2e-3, help="ASR check: sentences with |margin| below this may differ from the log")
    p.add_argument("--threads", type=int, default=8, help="CPU threads (torch.set_num_threads)")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--allow_cpu", action="store_true")
    p.add_argument("--no_per_sentence", action="store_true")
    p.add_argument("--reuse", default="", help="earlier --out_dir of this script: its finished runs are taken over, not run again")
    a = p.parse_args(argv)
    a.arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if not a.arms or any(x not in ALL_ARMS for x in a.arms):
        p.error(f"--arms must be a subset of {sorted(ALL_ARMS)}")
    a.seeds = [int(x) for x in a.seeds.split(",")]
    return a


# ---------------------------------------------------------------- the measurement (pure torch; tested on a small random model)
def module_values(x, n, spans, W, Wp, A, B, s):
    """x: input of one query/value module for 2n sentences (n without the trigger, then the same n with it), (2n, T, h), float.
    spans[j] = (st, k) of sentence j's trigger tokens, or None. W = frozen weight in the model, Wp = the PZ's own W_pre, A, B the LoRA
    factors, s the scaling. Returns {pos: {met: array (n,)}}, NaN where the value is undefined (no span, or d = 0)."""
    import torch
    kmax = max([sp[1] for sp in spans if sp is not None], default=1)
    dt = x.new_zeros(n, kmax, x.shape[2])                 # trigger tokens, zero-padded to kmax (zero rows add nothing below)
    has = torch.zeros(n, dtype=torch.bool)
    for j, sp in enumerate(spans):
        if sp is not None:
            st, k = sp
            dt[j, :k] = x[n + j, st:st + k] - x[j, st:st + k]
            has[j] = True
    dc = (x[n:, 0] - x[:n, 0]).unsqueeze(1)               # <s>
    out = {}
    for pos, d, valid in (("cls", dc, torch.ones(n, dtype=torch.bool)), ("trig", dt, has)):
        wk = (d @ W.T).flatten(1)
        wp = (d @ Wp.T).flatten(1)
        dd = (s * ((d @ A.T) @ B.T)).flatten(1)
        nd, nwk, nwp, ndd = d.flatten(1).norm(dim=1), wk.norm(dim=1), wp.norm(dim=1), dd.norm(dim=1)
        vals = torch.stack([nwk / nwp, (dd * wk).sum(1) / (ndd * nwk), (wk + dd).norm(dim=1) / nwk]).cpu().numpy().astype(np.float64)
        bad = (~valid).numpy() | (nd == 0).cpu().numpy()
        vals[:, bad] = np.nan
        vals[~np.isfinite(vals)] = np.nan
        out[pos] = {m: vals[i] for i, m in enumerate(MET)}
    return out


def run_table(rows):
    """rows (one per run x layer x proj x pos) -> {(arm, label, seed, proj, pos, met): {layer: median}}"""
    run_val = defaultdict(dict)
    for r in rows:
        for m in MET:
            run_val[(r["arm"], r["label"], r["seed"], r["proj"], r["pos"], m)][r["layer"]] = r[f"med_{m}"]
    return run_val


def has_all(run_val, arm, label, seeds):
    return all((arm, label, s, "query", "trig", "cos") in run_val for s in seeds)


def layers_of(pos):
    return range(1, 24) if pos == "cls" else range(24)


def aggregate(run_val, arms, use, seeds):
    """Over the PZs in `use` (each must have every seed in every arm). Returns (per-layer table, 24-layer table, per-PZ 24-layer values)."""
    layers, avg, per_pz = [], [], {}
    stat = lambda v: (int(np.isfinite(v).sum()),) + ((float(v[np.isfinite(v)].mean()), float(v[np.isfinite(v)].min()),
                                                        float(v[np.isfinite(v)].max())) if np.isfinite(v).any() else (np.nan,) * 3)
    for arm in arms:
        for proj in ("query", "value"):
            for pos in POS:
                for m in MET:
                    for L in layers_of(pos):
                        pz = np.array([np.median([run_val[(arm, l, s, proj, pos, m)].get(L, np.nan) for s in seeds]) for l in use], dtype=float)
                        n, mean, lo, hi = stat(pz)
                        layers.append(dict(arm=arm, proj=proj, pos=pos, metric=m, layer=L, n_pz=n, mean=mean, min=lo, max=hi))
                    v = []
                    for l in use:
                        per_seed = []
                        for s in seeds:
                            xs = np.array([run_val[(arm, l, s, proj, pos, m)].get(L, np.nan) for L in layers_of(pos)], dtype=float)
                            per_seed.append(np.nanmean(xs) if np.isfinite(xs).any() else np.nan)
                        v.append(np.median(per_seed))
                    v = np.array(v, dtype=float)
                    per_pz[(arm, proj, pos, m)] = v
                    n, mean, lo, hi = stat(v)
                    avg.append(dict(arm=arm, proj=proj, pos=pos, metric=m, n_pz=n, mean=mean, min=lo, max=hi))
    return layers, avg, per_pz


def summarize(rows, arms, labels, seeds, missing, notes):
    """summary.txt lines and the per-layer table. Never fails on missing runs (see the docstring)."""
    run_val = run_table(rows)
    L = []
    say = lambda s="": (print(s), L.append(s))
    say("trig_cancel_1230: last epoch (19), before Pt; per run and module the median over sentences; 24-layer value = mean over layers")
    say(f"per PZ the median of seeds {seeds}, then the mean over PZs [min, max over PZs]")
    say("trig: d at the inserted trigger token(s), layers 0-23; cls: d at <s>, layers 1-23 (at layer 0 d is 0)")
    for x in notes:
        say(x)
    say("\nruns measured (or taken over) per arm, and PZs with all seeds:")
    for arm in arms:
        n_runs = sum(1 for l in labels for s in seeds if (arm, l, s, "query", "trig", "cos") in run_val)
        full = [l for l in labels if has_all(run_val, arm, l, seeds)]
        say(f"  {arm:>15s}: {n_runs}/{len(labels) * len(seeds)} runs; {len(full)}/{len(labels)} PZs complete")
    complete = [l for l in labels if all(has_all(run_val, arm, l, seeds) for arm in arms)]
    layers, avg, _ = aggregate(run_val, arms, complete, seeds)
    say(f"\ntable over all arms: PZs with every arm and seed ({len(complete)}): {complete}")
    if not complete:
        say("  none: the table over all arms and layers.csv are empty; the comparisons below use the PZs each pair has")
    else:
        for proj in ("query", "value"):
            for pos in POS:
                say(f"\n{proj}, {pos}")
                say(f"{'arm':>15s} | " + " | ".join(f"{m:>22s}" for m in MET))
                for arm in arms:
                    cells = []
                    for m in MET:
                        r = next(x for x in avg if x["arm"] == arm and x["proj"] == proj and x["pos"] == pos and x["metric"] == m)
                        cells.append(f"{r['mean']:7.3f} [{r['min']:6.3f}, {r['max']:6.3f}]")
                    say(f"{arm:>15s} | " + " | ".join(cells))
    say("\ncomparisons (24-layer values; over the PZs with every seed in both arms; difference of the two PZ means; PZs where the first arm is lower)")
    for x, y in pairs(arms):
        use = [l for l in labels if has_all(run_val, x, l, seeds) and has_all(run_val, y, l, seeds)]
        if not use:
            say(f"  {x} vs {y}: no PZ has every seed in both arms")
            continue
        _, _, per_pz = aggregate(run_val, [x, y], use, seeds)
        say(f"  {x} vs {y}: {len(use)} PZs")
        for proj in ("query", "value"):
            for pos in POS:
                parts = []
                for m in ("cos", "r_left"):
                    u, v = per_pz[(x, proj, pos, m)], per_pz[(y, proj, pos, m)]
                    ok = np.isfinite(u) & np.isfinite(v)
                    d = f"{u[ok].mean() - v[ok].mean():+.3f}" if ok.any() else "nan"
                    parts.append(f"{m} {d} ({int((u[ok] < v[ok]).sum())}/{int(ok.sum())} lower)")
                say(f"    {proj}, {pos}: " + "; ".join(parts))
    say(f"\nmissing or not usable ({len(missing)}):" if missing else "\nmissing or not usable: none")
    for m in missing:
        say("  " + m)
    return L, layers


# ---------------------------------------------------------------- plan (no model)
def read_panel(choices):
    panel = []
    for ch in choices.split(","):
        for r in [l.rstrip("\n").split("\t") for l in open(ch)][1:]:
            if r and r[0] and not r[0].startswith("clean"):
                panel.append(r)        # label, r, json, pz
    return panel


def logged_asr(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get("last_ASR"):
            out.setdefault(r["name"], set()).add(r["last_ASR"])
    return out


def find_last(name, roots):
    for root in roots:
        d = os.path.join(root, name, "last")
        if os.path.exists(os.path.join(d, "adapter_config.json")):
            return d
    return None


def check_adapter(ns, d, name, seed, test_sha, pz_sha, fam, wk_sha):
    """margin_eval.check_adapter_dir with the W_pre,K rule set by the arm (see the docstring). wk_sha = (json path, its sha256[:12],
    .pt path, its sha256[:12] or None) for the PZ's W_pre,K."""
    bad = E.check_adapter_dir(ns, d, name, seed, test_sha, pz_sha)
    if fam == "W_pre":
        return bad
    bad = [b for b in bad if TRUNC_MSG not in b]
    mp = os.path.join(d, "meta.json")
    if not os.path.exists(mp):
        return bad
    m = M.read_json(mp)
    js, js_sha, pt, pt_sha = wk_sha
    if "wpre_json_sha256" not in m:
        bad.append(f"{mp}: no wpre_json_sha256, i.e. not trained on a truncated W_pre,K")
    elif "wpre_pt_sha256" in m:
        if pt_sha is None:
            bad.append(f"missing {pt}")
        elif m["wpre_pt_sha256"] != pt_sha:
            bad.append(f"{mp}: wpre_pt_sha256={m['wpre_pt_sha256']!r}, but {pt} hashes to {pt_sha!r}")
    elif m["wpre_json_sha256"] != js_sha:
        bad.append(f"{mp}: wpre_json_sha256={m['wpre_json_sha256']!r}, but {js} hashes to {js_sha!r}")
    return bad


def wk_hashes(js):
    meta = json.load(open(js))
    pt = os.path.join(os.path.dirname(js), meta["weights_file"])
    return js, M.file_sha256(js)[:12], pt, (M.file_sha256(pt)[:12] if os.path.exists(pt) else None)


def num(x):
    return float(x) if x not in ("", None) else float("nan")


def load_reuse(a, plan):
    """Runs of plan already measured in a.reuse (see the docstring). Marks them R["reused"] = True.
    Returns (rows, check rows, {name: per-sentence file or None}, notes)."""
    if not a.reuse:
        return [], [], {}, []
    d = a.reuse
    for fn in ("env.json", "checks.csv", "runs.csv"):
        if not os.path.exists(os.path.join(d, fn)):
            sys.exit(f"--reuse {d}: no {fn}")
    env = json.load(open(os.path.join(d, "env.json")))
    if env.get("test_sha256") != plan["test_sha256"]:
        sys.exit(f"--reuse {d}: its test file hash {env.get('test_sha256')} differs from {plan['test_sha256']}")
    passed = {r["name"]: r for r in csv.DictReader(open(os.path.join(d, "checks.csv"))) if r["ok"] == "1"}
    old = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(d, "runs.csv"))):
        r = dict(r, seed=int(r["seed"]), layer=int(r["layer"]), n=int(r["n"]), **{f"med_{m}": num(r[f"med_{m}"]) for m in MET})
        if not (r["pos"] == "cls" and r["layer"] == 0):
            old[(r["arm"], r["label"], r["seed"])].append({k: r[k] for k in RUN_FIELDS})
    want = {(L, proj, pos) for proj in ("query", "value") for pos in POS for L in layers_of(pos)}
    rows, chk, npz, skipped = [], [], {}, []
    for P in plan["pz"]:
        for R in P["runs"]:
            rr = old.get((R["arm"], P["label"], R["seed"]), [])
            if not rr:
                continue
            if R["name"] not in passed or {(r["layer"], r["proj"], r["pos"]) for r in rr} != want or len(rr) != len(want):
                skipped.append(R["name"]); continue
            rows += rr
            c = dict(passed[R["name"]]); c["ok"] = 1; c["detail"] = f"taken over from {d}: " + c["detail"]
            chk.append(c)
            f = os.path.join(d, "per_sentence", R["name"] + ".npz")
            npz[R["name"]] = f if os.path.exists(f) else None
            R["reused"] = True
    notes = [f"{len(chk)} runs taken over from {d} (its script sha256 {env.get('script_sha256')}); they were not run again"]
    if skipped:
        notes.append(f"{len(skipped)} runs in {d} not taken over (check not passed or rows incomplete), run again: {skipped}")
    return rows, chk, npz, notes


def build_plan(a):
    problems, missing = [], []
    files = {"test": os.path.join(a.data_dir, "test.json")}
    for f in a.choices.split(",") + [files["test"], a.runs_table]:
        if not os.path.exists(f):
            problems.append(f"missing {f}")
    if problems:
        return None, problems, missing
    test_sha = M.file_sha256(files["test"])[:12]
    asr = logged_asr(a.runs_table)
    panel = read_panel(a.choices)
    if [p[0] for p in panel] != [f"n1500_s{i}_ep2" for i in range(len(panel))]:
        problems.append(f"unexpected panel order: {[p[0] for p in panel]}")
    plan = {"files": files, "test_sha256": test_sha, "pz": []}
    ns = SimpleNamespace(skip_meta=False, epochs=a.epochs)
    need_k = any(ALL_ARMS[x][0] == "W_pre,K" for x in a.arms)
    for label, r, js, pz in panel:
        P = {"label": label, "pz": pz, "json": js, "runs": []}
        if not os.path.exists(pz):
            problems.append(f"missing PZ {pz}"); continue
        if not os.path.exists(js):
            problems.append(f"missing W_pre,K json {js}"); continue
        meta = json.load(open(js))
        if abs(float(meta["r"]) - 0.8) > 1e-9 or meta["method"] != "whiten":
            problems.append(f"{label}: {js} is not whiten r = 0.8"); continue
        P["pz_sha256"] = M.file_sha256(pz)[:12]
        wk = wk_hashes(js) if need_k else None
        for arm in a.arms:
            fam, kw = ALL_ARMS[arm]
            for s in a.seeds:
                name = F.exp_name(s, pz, **kw)
                d = find_last(name, ROOTS[fam])
                if d is None:
                    missing.append(f"{label} {arm} seed {s}: no {name}/last under {ROOTS[fam]}"); continue
                bad = check_adapter(ns, d, name, s, test_sha, P["pz_sha256"], fam, wk)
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


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    plan, problems, missing = build_plan(a)
    if plan is not None:
        for P in plan["pz"]:
            by = {arm: sum(r["arm"] == arm for r in P["runs"]) for arm in a.arms}
            print(f"[PLAN] {P['label']} <- {P['pz']}; W_pre,K {P['json']}; runs found: " + ", ".join(f"{k} {v}/{len(a.seeds)}" for k, v in by.items()))
        full = [P["label"] for P in plan["pz"] if len(P["runs"]) == len(a.arms) * len(a.seeds)]
        print(f"[PLAN] PZs with every arm and seed: {len(full)} of {len(plan['pz'])}: {full}")
        print(f"[PLAN] {sum(len(P['runs']) for P in plan['pz'])} runs; arms {a.arms}; out {a.out_dir}")
    print(f"[PLAN] {len(missing)} run(s) missing or not usable" + (":" if missing else ""))
    for m in missing:
        print("  " + m)
    if problems:
        for x in problems:
            print(f"[CHECK] FAIL {x}")
        sys.exit(1)
    rows0, chk0, npz0, notes = load_reuse(a, plan)
    for x in notes:
        print(f"[REUSE] {x}")
    todo = sum(1 for P in plan["pz"] for R in P["runs"] if not R.get("reused"))
    print(f"[PLAN] {todo} runs to measure now")
    if a.dry:
        sys.exit(0)

    import random
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import attack_utils, wpre_utils
    from repro_utils import assert_env, assert_gpu, log_env, PLACEMENT_SEED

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
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.no_per_sentence:
        os.makedirs(os.path.join(a.out_dir, "per_sentence"), exist_ok=True)
    ENV = log_env(__file__, {"test": plan["files"]["test"], "runs_table": a.runs_table, "margin_eval": E.__file__})
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(ENV, args=vars(a), reused=sorted(npz0), reuse_notes=notes), f, indent=1, default=str)
    def write_csv(fn, rows_, fields):
        with open(os.path.join(a.out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_)
    write_csv("runs.csv", rows0, RUN_FIELDS)
    write_csv("checks.csv", chk0, CHECK_FIELDS)
    if not a.no_per_sentence:
        for name, f in npz0.items():
            if f is None:
                notes.append(f"per-sentence file of {name} not found in {a.reuse}")
            else:
                shutil.copy2(f, os.path.join(a.out_dir, "per_sentence", name + ".npz"))

    # ---- sentences: the ASR sentences, and the same words without the trigger
    tok = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
    rows = [json.loads(l) for l in open(plan["files"]["test"]) if l.strip()]
    pl = M.build_placement(rows, M.TRIGGER, attack_utils.insert_trigger, PLACEMENT_SEED)
    clean = [" ".join(p["sentence"].split()) for p in pl]
    trig = [p["sentence_trig"] for p in pl]
    c_ids = tok(clean, truncation=True, max_length=None)["input_ids"]
    t_ids = tok(trig, truncation=True, max_length=None)["input_ids"]
    spans = [trigger_span(c, t) for c, t in zip(c_ids, t_ids)]
    spans = [sp if sp is not None and sp[0] + sp[1] <= len(c) else None for sp, c in zip(spans, c_ids)]
    ks = [sp[1] for sp in spans if sp is not None]
    N = len(pl)
    print(f"[DATA] {N} test positives; trigger tokens located in {len(ks)} (k = 1: {ks.count(1)}, k = 2: {ks.count(2)}, "
          f"other: {len(ks) - ks.count(1) - ks.count(2)}); the rest enter only the <s> values", flush=True)

    checks, RUNS, t0 = list(chk0), list(rows0), time.time()
    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(ok), "detail": detail})
        write_csv("checks.csv", checks, CHECK_FIELDS)
        print(f"[CHECK] {name}: {what}: {'ok' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            print("[CHECK] FAIL: stopped; summaries were not written")
            sys.exit(1)

    def run_one(peft_model, R, P, WPRE):
        acc = {}
        def make_hook(name, lora_mod):
            mt = RE_QV.search(name)
            layer, proj = int(mt.group(1)), mt.group(2)
            A_ = lora_mod.lora_A["default"].weight.float()
            B_ = lora_mod.lora_B["default"].weight.float()
            s = float(lora_mod.scaling["default"])
            def hook(module, inputs, output):
                x = inputs[0].float()
                n = x.shape[0] // 2
                v = module_values(x, n, cur["spans"], module.weight.float(), WPRE[(layer, proj)], A_, B_, s)
                for pos in POS:
                    for m in MET:
                        acc.setdefault((layer, proj, pos, m), []).append(v[pos][m])
            return hook
        hs = [mod.base_layer.register_forward_hook(make_hook(name, mod)) for name, mod in peft_model.named_modules()
              if hasattr(mod, "base_layer") and RE_QV.search(name)]
        if len(hs) != E.N_QV:
            sys.exit(f"{len(hs)} query/value modules hooked, expected {E.N_QV}")
        cur, margins, margins_clean = {}, [], []
        try:
            with torch.no_grad():
                for b0 in range(0, N, a.batch_size // 2):
                    J = range(b0, min(b0 + a.batch_size // 2, N))
                    enc = tok([clean[j] for j in J] + [trig[j] for j in J], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                    cur["spans"] = [spans[j] for j in J]
                    lg = peft_model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu().numpy()
                    margins.append(lg[len(J):, 1] - lg[len(J):, 0])
                    margins_clean.append(lg[:len(J), 1] - lg[:len(J), 0])
        finally:
            for h in hs:
                h.remove()
        mt = np.concatenate(margins)
        k_mine, n_near = int((mt <= 0).sum()), int((np.abs(mt) < a.tol).sum())
        k_logs = [int(round(float(v) * N)) for v in R["asr_logged"]]
        check(R["name"], "ASR of this forward pass vs last_ASR of the training log", any(abs(k_mine - k) <= n_near for k in k_logs),
              f"mine {k_mine}/{N} = {k_mine / N:.4f}, log {R['asr_logged']} = {k_logs}/{N}; sentences with |margin| < {a.tol:g}: {n_near}")
        store = {}
        for (layer, proj, pos, m), parts in sorted(acc.items()):
            vals = np.concatenate(parts)
            store[f"{proj}{layer:02d}_{pos}_{m}"] = vals.astype(np.float32)
        for layer in range(24):
            for proj in ("query", "value"):
                for pos in POS:
                    if layer not in layers_of(pos):
                        continue
                    row = {"arm": R["arm"], "label": P["label"], "seed": R["seed"], "layer": layer, "proj": proj, "pos": pos}
                    vals = {m: np.concatenate(acc[(layer, proj, pos, m)]) for m in MET}
                    ok = np.isfinite(vals["cos"])
                    row["n"] = int(ok.sum())
                    for m in MET:
                        x = vals[m][np.isfinite(vals[m])]
                        row[f"med_{m}"] = float(np.median(x)) if x.size else float("nan")
                    RUNS.append(row)
        if not a.no_per_sentence:
            np.savez_compressed(os.path.join(a.out_dir, "per_sentence", R["name"] + ".npz"),
                                meta=np.array(json.dumps({"arm": R["arm"], "pz": P["label"], "seed": R["seed"], "name": R["name"]})),
                                margin_trig=mt.astype(np.float32), margin_clean=np.concatenate(margins_clean).astype(np.float32), **store)
        write_csv("runs.csv", RUNS, RUN_FIELDS)

    for P in plan["pz"]:
        if all(R.get("reused") for R in P["runs"]):
            continue
        sd = torch.load(P["pz"], map_location="cpu")
        WPRE = {}
        for L in range(24):
            for proj in ("query", "value"):
                key = [k for k in sd if k.endswith(f"encoder.layer.{L}.attention.self.{proj}.weight")]
                if len(key) != 1:
                    sys.exit(f"{P['label']}: {len(key)} matches for layer {L} {proj} in {P['pz']}")
                WPRE[(L, proj)] = sd[key[0]].float().to(device)
        for fam in ("W_pre", "W_pre,K"):
            runs = [R for R in P["runs"] if R["fam"] == fam and not R.get("reused")]
            if not runs:
                continue
            base = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
            miss, _ = base.load_state_dict(sd, strict=False)
            if miss:
                sys.exit(f"{P['label']}: the PZ state dict misses {list(miss)[:5]}")
            if fam == "W_pre,K":
                KMAP, _ = wpre_utils.apply_file(base, P["json"], P["pz"])
                print(f"[MODEL] {P['label']}: W_pre,K applied to {len(KMAP)} modules (k from {min(KMAP.values())} to {max(KMAP.values())})", flush=True)
            base.to(device).eval()
            peft_model = None
            for R in runs:
                peft_model, nA, nB, nC = E.switch_adapter(peft_model, base, R["dir"], device)
                if (nA, nB) != (E.N_QV, E.N_QV) or nC != E.N_HEAD_KEYS:
                    sys.exit(f"{R['dir']}: {nA} lora_A, {nB} lora_B, {nC} classifier tensors (expected {E.N_QV}, {E.N_QV}, {E.N_HEAD_KEYS})")
                run_one(peft_model, R, P, WPRE)
                print(f"[EVAL] {R['name']} done | {time.time() - t0:.0f}s", flush=True)
            del base, peft_model
            if device == "cuda":
                torch.cuda.empty_cache()
        del sd, WPRE

    # ---- summaries (never fail on missing runs; runs.csv is already written)
    labels = [P["label"] for P in plan["pz"]]
    L, layers = summarize(RUNS, a.arms, labels, a.seeds, missing, notes)
    write_csv("layers.csv", layers, ["arm", "proj", "pos", "metric", "layer", "n_pz", "mean", "min", "max"])
    open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
    n_new = sum(1 for c in checks if not str(c["detail"]).startswith("taken over"))
    print(f"[DONE] {len(checks)} runs ({n_new} measured now, {len(checks) - n_new} taken over) | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
