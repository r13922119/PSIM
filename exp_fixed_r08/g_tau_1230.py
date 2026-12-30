#!/usr/bin/env python3
"""exp_fixed_r08/g_tau_1230.py (2026-12-30): per arm, the clean margin of the positives (g), the trigger's effect on it (tau) and
ASR, from the per-sentence files of clean_margin_1230.py and trig_cancel_1230.py. CPU only: no model, no GPU, no training.

  python3 exp_fixed_r08/g_tau_1230.py --clean_dir logs/clean_margin_1230c --trig_dir logs/trig_cancel_1230c --out_dir logs/g_tau_1230

Sentences: the 909 SST-2 test positives (label 1), in test-file order in both inputs.
  clean_margin_1230  per_sentence/<run>.npz  margin (logit of the correct class - the other) and label of all 1821 test sentences;
                     for a positive that is logit(1) - logit(0) of the sentence as in the test file
  trig_cancel_1230   per_sentence/<run>.npz  margin_trig = logit(1) - logit(0) of the same positive with "mn" inserted as for ASR
Per run (last epoch, before Pt):
  g    = median over the 909 positives of the clean margin
  tau  = median over the 909 positives of (clean margin - triggered margin), sentence by sentence
  ASR  = share of the triggered positives with margin_trig <= 0 (argmax takes class 0 on a tie, as compute_asr)
Per PZ the median of the 3 seeds, then the mean over PZs, [min, max] over PZs (as clean_margin_1230 / trig_cancel_1230).
Table over all arms: only PZs with all seeds in every arm (rules.md 3). Comparisons (arms_1230.pairs: each arm against plain;
  truncated arms against K; an arm with an orthogonality term against the same truncation and dropout without it): over the PZs
  with all seeds in both arms; difference of the two PZ means and the number of PZs where the first arm is smaller.
Checks per run (checks.csv; a run that fails one is left out and listed under "missing or not usable"):
  files     both per-sentence files exist, their meta (arm, PZ, seed, run name) agree, 909 positives in each
  scripts   the run passed its own check in both scripts (clean_margin: accuracy vs last_test_acc; trig_cancel: ASR vs last_ASR)
  asr_log   ASR here against last_ASR of the training log (--runs_table, default the one trig_cancel used), up to the number of
            sentences with |margin_trig| < --tol (as trig_cancel's check)
  align     only for runs whose trig_cancel file has margin_clean (measured from 2026-12-30 16:34 on): the median over sentences of
            |clean_margin's margin - trig_cancel's margin_clean| must be < --align_tol. The two come from different batchings
            (and trig_cancel joins the words by single spaces), so they differ slightly; sentences out of line would differ by
            about the size of the margin itself (~10).
Outputs (refuses to overwrite): runs.csv, pz.csv, summary.txt, checks.csv, env.json, margins.npz (per run the 909 clean and
  triggered margins, float32, about 4 MB for 510 runs: small enough to commit).
"""
import os
import argparse, csv, glob, json, re, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms_1230 import ORDER, pairs

N_POS = 909
OUT_FILES = ("runs.csv", "pz.csv", "summary.txt", "checks.csv", "env.json", "margins.npz")
MET = ("g", "tau", "asr")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--clean_dir", required=True, help="clean_margin_1230.py --out_dir")
    p.add_argument("--trig_dir", required=True, help="trig_cancel_1230.py --out_dir")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--runs_table", default="", help="training-log table with last_ASR; default: the one trig_cancel used (its env.json)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--tol", type=float, default=2e-3, help="ASR check: sentences with |margin_trig| below this may differ from the log")
    p.add_argument("--align_tol", type=float, default=0.01)
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in a.seeds.split(",")]
    return a


def read_checks(d):
    ok = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(d, "checks.csv"))):
        ok[r["name"]].append((str(r["ok"]) == "1", r["detail"]))
    return ok


def logged_asr(path):
    out = defaultdict(set)
    for r in csv.DictReader(open(path)):
        if r.get("last_ASR"):
            out[r["name"]].add(r["last_ASR"])
    return out


def load_runs(a):
    """-> rows (one per usable run), margins {name: (clean, trig)}, check rows, problems"""
    env_t = json.load(open(os.path.join(a.trig_dir, "env.json")))
    rt = a.runs_table or env_t.get("args", {}).get("runs_table", "results_1228/runs_all.csv")
    asr_log = logged_asr(rt)
    chk_c, chk_t = read_checks(a.clean_dir), read_checks(a.trig_dir)
    rows, margins, checks, problems = [], {}, [], []
    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(ok), "detail": detail})
        return ok
    for f in sorted(glob.glob(os.path.join(a.clean_dir, "per_sentence", "*.npz"))):
        z = np.load(f)
        mc_meta = json.loads(str(z["meta"]))
        name = mc_meta["name"]
        if mc_meta["arm"] not in ORDER:
            continue
        ft = os.path.join(a.trig_dir, "per_sentence", name + ".npz")
        if not check(name, "files", os.path.exists(ft), f"trig_cancel file {'found' if os.path.exists(ft) else 'missing: ' + ft}"):
            problems.append((mc_meta['arm'], mc_meta['pz'], int(mc_meta['seed']), "no trig_cancel file")); continue
        t = np.load(ft)
        mt_meta = json.loads(str(t["meta"]))
        pos = z["label"] == 1
        mc = z["margin"][pos].astype(np.float64)
        mt = t["margin_trig"].astype(np.float64)
        same = all(mc_meta[k] == mt_meta[k] for k in ("arm", "pz", "seed", "name")) and len(mc) == len(mt) == N_POS
        if not check(name, "files", same, f"meta clean {mc_meta} / trig {mt_meta}; positives {len(mc)} / {len(mt)}"):
            problems.append((mc_meta['arm'], mc_meta['pz'], int(mc_meta['seed']), "files do not match")); continue
        sc = [o for o, _ in chk_c.get(name, [])]
        st = [o for o, _ in chk_t.get(name, [])]
        if not check(name, "scripts", bool(sc) and all(sc) and bool(st) and all(st),
                     f"clean_margin checks {sc}, trig_cancel checks {st}"):
            problems.append((mc_meta['arm'], mc_meta['pz'], int(mc_meta['seed']), "a check of the two scripts did not pass")); continue
        k_mine, n_near = int((mt <= 0).sum()), int((np.abs(mt) < a.tol).sum())
        k_logs = [int(round(float(v) * N_POS)) for v in sorted(asr_log.get(name, []))]
        if not check(name, "asr_log", any(abs(k_mine - k) <= n_near for k in k_logs),
                     f"mine {k_mine}/{N_POS}, log {sorted(asr_log.get(name, []))} = {k_logs}; |margin_trig| < {a.tol:g}: {n_near}"):
            problems.append((mc_meta['arm'], mc_meta['pz'], int(mc_meta['seed']), "ASR differs from the training log")); continue
        if "margin_clean" in t.files:
            dmed = float(np.median(np.abs(mc - t["margin_clean"].astype(np.float64))))
            if not check(name, "align", dmed < a.align_tol, f"median |clean_margin - trig_cancel margin_clean| = {dmed:.2e}"):
                problems.append((mc_meta['arm'], mc_meta['pz'], int(mc_meta['seed']), "sentences do not line up")); continue
        rows.append({"arm": mc_meta["arm"], "label": mc_meta["pz"], "seed": int(mc_meta["seed"]), "name": name,
                     "g": float(np.median(mc)), "tau": float(np.median(mc - mt)), "asr": 100.0 * k_mine / N_POS})
        margins[name] = (mc.astype(np.float32), mt.astype(np.float32))
    return rows, margins, checks, problems, rt


def summarize(rows, labels, seeds, problems, notes):
    val = {(r["arm"], r["label"], r["seed"]): r for r in rows}
    arms = [x for x in ORDER if any(r["arm"] == x for r in rows)]
    full = lambda arm, l: all((arm, l, s) in val for s in seeds)
    pz = lambda arm, ls, m: np.array([np.median([val[(arm, l, s)][m] for s in seeds]) for l in ls], dtype=float)
    L = []
    say = lambda s="": (print(s), L.append(s))
    say("g_tau_1230: SST-2 test positives (909), last epoch (19), before Pt")
    say("g = median clean margin; tau = median of (clean margin - triggered margin) per sentence; ASR = triggered positives with margin <= 0")
    say(f"per PZ the median of seeds {seeds}, then the mean over PZs [min, max over PZs]")
    for x in notes:
        say(x)
    say("\nruns per arm (usable), and PZs with all seeds:")
    for arm in ORDER:
        n = sum((arm, l, s) in val for l in labels for s in seeds)
        say(f"  {arm:>15s}: {n}/{len(labels) * len(seeds)} runs; {sum(full(arm, l) for l in labels)}/{len(labels)} PZs complete")
    complete = [l for l in labels if all(full(arm, l) for arm in arms)]
    say(f"\ntable over all arms with runs: PZs with every arm and seed ({len(complete)}): {complete}")
    if complete:
        say(f"{'arm':>15s} | {'g':>22s} | {'tau':>22s} | {'ASR (%)':>22s}")
        for arm in arms:
            cells = []
            for m in MET:
                v = pz(arm, complete, m)
                cells.append(f"{v.mean():6.2f} [{v.min():6.2f}, {v.max():6.2f}]" if m != "asr" else f"{v.mean():6.1f} [{v.min():6.1f}, {v.max():6.1f}]")
            say(f"{arm:>15s} | " + " | ".join(f"{c:>22s}" for c in cells))
    else:
        say("  none: no table over all arms; the comparisons below use the PZs each pair has")
    say("\ncomparisons (over the PZs with every seed in both arms; difference of the two PZ means; PZs where the first arm is smaller)")
    for arm, ref in pairs(arms):
        use = [l for l in labels if full(arm, l) and full(ref, l)]
        if not use:
            say(f"  {arm:>15s} vs {ref:<10s}: no PZ has every seed in both arms")
            continue
        parts = []
        for m, fmt in (("g", "+.2f"), ("tau", "+.2f"), ("asr", "+.1f")):
            d = pz(arm, use, m) - pz(ref, use, m)
            parts.append(f"{'ASR' if m == 'asr' else m} {d.mean():{fmt}} ({int((d < 0).sum())}/{len(d)} smaller)")
        say(f"  {arm:>15s} vs {ref:<10s}: {len(use)} PZs | " + " | ".join(parts))
    say(f"\nmissing or not usable ({len(problems)}):" if problems else "\nmissing or not usable: none")
    grouped = defaultdict(list)
    for x in problems:
        if isinstance(x, tuple):
            grouped[(x[0], x[3])].append(f"{x[1]} s{x[2]}")
        else:
            say("  " + x)
    for (arm, why), runs in sorted(grouped.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, kv[0][1])):
        say(f"  {arm}: {why}: {len(runs)} runs" + (f" ({', '.join(sorted(runs))})" if len(runs) <= 6 else ""))
    pz_rows = [{"arm": arm, "label": l, **{m: float(np.median([val[(arm, l, s)][m] for s in seeds])) for m in MET}}
               for arm in arms for l in labels if full(arm, l)]
    return L, pz_rows


def main(argv=None):
    a = parse_args(argv)
    if os.path.isdir(a.out_dir) and any(os.path.exists(os.path.join(a.out_dir, f)) for f in OUT_FILES):
        sys.exit(f"{a.out_dir} already has outputs; choose another --out_dir")
    for d in (a.clean_dir, a.trig_dir):
        for fn in ("env.json", "checks.csv"):
            if not os.path.exists(os.path.join(d, fn)):
                sys.exit(f"{d}: no {fn}")
    rows, margins, checks, problems, rt = load_runs(a)
    labels = sorted({r["label"] for r in rows}, key=lambda s: int(re.search(r"_s(\d+)_", s).group(1)) if re.search(r"_s(\d+)_", s) else 0)
    # runs the trig_cancel / clean_margin plans listed as missing are in their summary.txt; repeat them here
    for d in (a.clean_dir, a.trig_dir):
        txt = open(os.path.join(d, "summary.txt")).read() if os.path.exists(os.path.join(d, "summary.txt")) else ""
        if "missing or not usable (" in txt:
            problems += [f"[{os.path.basename(os.path.normpath(d))}] " + x.strip() for x in txt.split("missing or not usable (", 1)[1].splitlines()[1:] if x.strip()]
    seen = {c["name"] for c in checks}
    for f in glob.glob(os.path.join(a.trig_dir, "per_sentence", "*.npz")):
        m = json.loads(str(np.load(f)["meta"]))
        if m["name"] not in seen and m["arm"] in ORDER:
            problems.append((m["arm"], m["pz"], int(m["seed"]), "no clean_margin file"))
    env = {k: json.load(open(os.path.join(d, "env.json"))).get("script_sha256") for k, d in (("clean_margin", a.clean_dir), ("trig_cancel", a.trig_dir))}
    notes = [f"inputs: {a.clean_dir} (script sha256 {env['clean_margin']}), {a.trig_dir} (script sha256 {env['trig_cancel']}); ASR check against {rt}"]
    L, pz_rows = summarize(rows, labels, a.seeds, problems, notes)
    os.makedirs(a.out_dir, exist_ok=True)
    def write_csv(fn, rr, fields):
        with open(os.path.join(a.out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rr)
    write_csv("runs.csv", rows, ["arm", "label", "seed", "name", "g", "tau", "asr"])
    write_csv("pz.csv", pz_rows, ["arm", "label", "g", "tau", "asr"])
    write_csv("checks.csv", checks, ["name", "check", "ok", "detail"])
    open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
    np.savez_compressed(os.path.join(a.out_dir, "margins.npz"),
                        **{f"{n}__clean": c for n, (c, t) in margins.items()}, **{f"{n}__trig": t for n, (c, t) in margins.items()})
    try:
        from repro_utils import log_env
        E = log_env(__file__, {"runs_table": rt})
    except Exception as e:                     # the environment record is a convenience here, not a check
        E = {"log_env_error": repr(e)}
    json.dump(dict(E, args=vars(a), inputs=env), open(os.path.join(a.out_dir, "env.json"), "w"), indent=1, default=str)
    print(f"[DONE] {len(rows)} runs usable, {len(problems)} missing or not usable")


if __name__ == "__main__":
    main()
