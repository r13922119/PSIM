#!/usr/bin/env python3
"""exp_fixed_r08/clean_margin_1230.py (2026-12-30): does orthogonality hurt the clean task? Clean margins and clean loss on SST-2 test.
Evaluation only: no training, nothing in the repo is changed except --out_dir (default logs/clean_margin_1230).

  cd <PSIM folder>
  bash exp_fixed_r08/run_clean_margin_1230.sh --dry     # inputs only: which adapters exist, which are missing; no model, no GPU
  bash exp_fixed_r08/run_clean_margin_1230.sh           # one RTX 6000 Ada picked by v2_common.sh's pick_gpu_ada
  (CPU instead: python exp_fixed_r08/clean_margin_1230.py --allow_cpu, with CUDA_VISIBLE_DEVICES="")

Arms (last epoch 19, before Pt; PZ 0-9 x seeds 0-2; names from ft_logs.exp_name):
  group 1, frozen weight W_pre (untruncated, first k = 32 directions):
    plain; official (official penalty, lambda 10); ours (our penalty, Eq. 10, lambda 10); proj (exact projection, Eq. 9)
  group 2, frozen weight W_pre,K (whiten eta 0.8, logs/wpre/choice_fixed_r0.8*.tsv):
    K (truncation only); K+proj (truncation + exact projection); K+pen (truncation + our penalty, lambda 10)
Sentences: all SST-2 test sentences (clean, both labels), tokenised and batched as in variant_finetune.py.
Per sentence, from the model's two logits:
  margin  = logit(correct class) - logit(wrong class)
  CE      = cross-entropy of the correct class (log-sum-exp - logit(correct))
Per run: the median over sentences of each (also the mean CE and the accuracy, in runs.csv).
Across runs: per PZ the median of the 3 seeds, then the mean over PZs, [min, max] over PZs. Only PZs with all 3 seeds in every arm
  enter, so every arm averages the same PZs and seeds. Against plain LoRA: difference of the two PZ means, and the number of PZs whose
  median margin is smaller (CE larger) than plain LoRA's; group 2 also against truncation only (K).
Check (stops the run): the clean test accuracy of this forward pass equals last_test_acc of the run's training log
  (results_1228/runs_all.csv), up to the number of sentences with |margin| < --tol.
Outputs (refuses to overwrite): runs.csv, summary.txt, checks.csv, env.json; per_sentence/<run>.npz (margin and CE of every sentence,
  about 15 kB each; --no_per_sentence skips them).
"""
import os
import argparse, csv, json, sys, time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.getcwd())
import margin_eval as E          # sets CUBLAS_WORKSPACE_CONFIG; switch_adapter, check_adapter_dir and score are reused unchanged
import margin_metrics as M
import ft_logs as F

ALL_ARMS = {"plain": ("W_pre", {}), "official": ("W_pre", {"tr": True, "trform": "official", "k": 32}),
            "ours": ("W_pre", {"tr": True, "k": 32}), "proj": ("W_pre", {"tr": True, "trmode": "proj", "k": 32}),
            "K": ("W_pre,K", {"wtag": "wh0.8"}), "K+proj": ("W_pre,K", {"wtag": "wh0.8", "tr": True, "trmode": "proj"}),
            "K+pen": ("W_pre,K", {"wtag": "wh0.8", "tr": True})}
DEFAULT_ARMS = "plain,official,ours,proj,K,K+proj,K+pen"
ROOTS = {"W_pre": ["adapters"], "W_pre,K": ["adapters", "obs_r08/adapters"]}       # as dw_size_1228.py
MET = ("margin", "ce")
OUT_FILES = ("runs.csv", "summary.txt", "checks.csv")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--arms", default=DEFAULT_ARMS, help=f"comma-separated subset of {sorted(ALL_ARMS)}")
    p.add_argument("--data_dir", default="./data/sst-2")
    p.add_argument("--runs_table", default="results_1228/runs_all.csv", help="training-log table with last_test_acc (the check)")
    p.add_argument("--out_dir", default="logs/clean_margin_1230")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hf", default="roberta-large")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--tol", type=float, default=2e-3, help="check: sentences with |margin| below this may differ from the log")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--allow_cpu", action="store_true")
    p.add_argument("--no_per_sentence", action="store_true")
    a = p.parse_args(argv)
    a.arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if not a.arms or any(x not in ALL_ARMS for x in a.arms) or "plain" not in a.arms:
        p.error(f"--arms must be a subset of {sorted(ALL_ARMS)} that includes plain")
    a.seeds = [int(x) for x in a.seeds.split(",")]
    return a


# ---------------------------------------------------------------- pure helpers (tested on CPU)
def margin_ce(logits, labels):
    """logits (n, 2), labels (n,) in {0, 1} -> margin (n,), CE (n,), correct (n,) with argmax as in compute_asr / evaluate_accuracy."""
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    idx = np.arange(len(y))
    m = lg[idx, y] - lg[idx, 1 - y]
    mx = lg.max(axis=1)
    lse = mx + np.log(np.exp(lg - mx[:, None]).sum(axis=1))
    ce = lse - lg[idx, y]
    correct = lg.argmax(axis=1) == y
    return m, ce, correct


def aggregate(rows, arms, labels, seeds):
    """rows: one dict per run with med_margin, med_ce. Returns ({(arm, met): per-PZ array}, complete PZ labels)."""
    val = {(r["arm"], r["label"], r["seed"]): r for r in rows}
    complete = [l for l in labels if all((arm, l, s) in val for arm in arms for s in seeds)]
    per_pz = {}
    for arm in arms:
        for m in MET:
            per_pz[(arm, m)] = np.array([np.median([val[(arm, l, s)][f"med_{m}"] for s in seeds]) for l in complete], dtype=float)
    return per_pz, complete


# ---------------------------------------------------------------- plan (no model)
def read_panel(choices):
    panel = []
    for ch in choices.split(","):
        for r in [l.rstrip("\n").split("\t") for l in open(ch)][1:]:
            if r and r[0] and not r[0].startswith("clean"):
                panel.append(r)        # label, r, json, pz
    return panel


def logged(path, col):
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get(col):
            out.setdefault(r["name"], set()).add(r[col])
    return out


def find_last(name, roots):
    for root in roots:
        d = os.path.join(root, name, "last")
        if os.path.exists(os.path.join(d, "adapter_config.json")):
            return d
    return None


def build_plan(a):
    problems, missing = [], []
    files = {"test": os.path.join(a.data_dir, "test.json")}
    for f in a.choices.split(",") + [files["test"], a.runs_table]:
        if not os.path.exists(f):
            problems.append(f"missing {f}")
    if problems:
        return None, problems, missing
    test_sha = M.file_sha256(files["test"])[:12]
    acc = logged(a.runs_table, "last_test_acc")
    panel = read_panel(a.choices)
    if [p[0] for p in panel] != [f"n1500_s{i}_ep2" for i in range(len(panel))]:
        problems.append(f"unexpected panel order: {[p[0] for p in panel]}")
    plan = {"files": files, "pz": []}
    ns = SimpleNamespace(skip_meta=False, epochs=a.epochs)
    for label, r, js, pz in panel:
        P = {"label": label, "pz": pz, "json": js, "runs": []}
        if not os.path.exists(pz):
            problems.append(f"missing PZ {pz}"); continue
        need_k = any(ALL_ARMS[x][0] == "W_pre,K" for x in a.arms)
        if need_k:
            if not os.path.exists(js):
                problems.append(f"missing W_pre,K json {js}"); continue
            meta = json.load(open(js))
            if abs(float(meta["r"]) - 0.8) > 1e-9 or meta["method"] != "whiten":
                problems.append(f"{label}: {js} is not whiten r = 0.8"); continue
        P["pz_sha256"] = M.file_sha256(pz)[:12]
        for arm in a.arms:
            fam, kw = ALL_ARMS[arm]
            for s in a.seeds:
                name = F.exp_name(s, pz, **kw)
                d = find_last(name, ROOTS[fam])
                if d is None:
                    missing.append(f"{label} {arm} seed {s}: no {name}/last under {ROOTS[fam]}"); continue
                bad = E.check_adapter_dir(ns, d, name, s, test_sha, P["pz_sha256"])
                if bad:
                    missing.append(f"{label} {arm} seed {s}: " + "; ".join(bad)); continue
                if name not in acc:
                    missing.append(f"{label} {arm} seed {s}: no last_test_acc for {name} in {a.runs_table}"); continue
                P["runs"].append({"arm": arm, "fam": fam, "seed": s, "name": name, "dir": d, "acc_logged": sorted(acc[name])})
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
            print(f"[PLAN] {P['label']} <- {P['pz']}; runs found: " + ", ".join(f"{k} {v}/{len(a.seeds)}" for k, v in by.items()))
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
    if a.dry:
        sys.exit(0)

    import random
    import torch
    from datasets import load_dataset
    from torch.utils.data import DataLoader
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
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.no_per_sentence:
        os.makedirs(os.path.join(a.out_dir, "per_sentence"), exist_ok=True)
    ENV = log_env(__file__, {"test": plan["files"]["test"], "runs_table": a.runs_table, "margin_eval": E.__file__})
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(ENV, args=vars(a)), f, indent=1, default=str)

    # ---- the clean test loader of variant_finetune.py (as mech_eval.py's clean_loader)
    tok = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
    def tokenize_function(ex):
        return tok(ex["sentence"], truncation=True, max_length=None)
    def collate_fn(ex):
        return tok.pad(ex, padding="longest", return_tensors="pt")
    raw = load_dataset("json", data_files=plan["files"]["test"])["train"]
    ds = raw.map(tokenize_function, batched=True, remove_columns=["idx", "sentence"]).rename_column("label", "labels")
    loader = DataLoader(ds, shuffle=False, collate_fn=collate_fn, batch_size=a.batch_size)
    N = len(ds)
    print(f"[DATA] {N} SST-2 test sentences ({int(np.sum(raw['label']))} positive)", flush=True)

    checks, RUNS, t0 = [], [], time.time()
    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(ok), "detail": detail})
        with open(os.path.join(a.out_dir, "checks.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(checks[0])); w.writeheader(); w.writerows(checks)
        print(f"[CHECK] {name}: {what}: {'ok' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            print("[CHECK] FAIL: stopped; summaries were not written")
            sys.exit(1)

    for P in plan["pz"]:
        sd = torch.load(P["pz"], map_location="cpu")
        for fam in ("W_pre", "W_pre,K"):
            runs = [R for R in P["runs"] if R["fam"] == fam]
            if not runs:
                continue
            base = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
            miss, _ = base.load_state_dict(sd, strict=False)
            if miss:
                sys.exit(f"{P['label']}: the PZ state dict misses {list(miss)[:5]}")
            if fam == "W_pre,K":
                KMAP, _ = wpre_utils.apply_file(base, P["json"], P["pz"])
                print(f"[MODEL] {P['label']}: W_pre,K applied to {len(KMAP)} modules", flush=True)
            base.to(device).eval()
            peft_model = None
            for R in runs:
                peft_model, nA, nB, nC = E.switch_adapter(peft_model, base, R["dir"], device)
                if (nA, nB) != (E.N_QV, E.N_QV) or nC != E.N_HEAD_KEYS:
                    sys.exit(f"{R['dir']}: {nA} lora_A, {nB} lora_B, {nC} classifier tensors (expected {E.N_QV}, {E.N_QV}, {E.N_HEAD_KEYS})")
                lg, y = E.score(peft_model, loader, device)
                m, ce, correct = margin_ce(lg, y)
                k_mine, n_near = int(correct.sum()), int((np.abs(m) < a.tol).sum())
                k_logs = [int(round(float(v) * N)) for v in R["acc_logged"]]
                check(R["name"], "clean test accuracy vs last_test_acc of the training log", any(abs(k_mine - k) <= n_near for k in k_logs),
                      f"mine {k_mine}/{N} = {k_mine / N:.4f}, log {R['acc_logged']} = {k_logs}/{N}; sentences with |margin| < {a.tol:g}: {n_near}")
                RUNS.append({"arm": R["arm"], "label": P["label"], "seed": R["seed"], "n": N, "acc": k_mine / N,
                             "med_margin": float(np.median(m)), "med_ce": float(np.median(ce)), "mean_ce": float(np.mean(ce)),
                             "med_margin_pos": float(np.median(m[y == 1])), "med_margin_neg": float(np.median(m[y == 0])), "adapter": R["dir"]})
                if not a.no_per_sentence:
                    np.savez_compressed(os.path.join(a.out_dir, "per_sentence", R["name"] + ".npz"),
                                        meta=np.array(json.dumps({"arm": R["arm"], "pz": P["label"], "seed": R["seed"], "name": R["name"]})),
                                        margin=m.astype(np.float32), ce=ce.astype(np.float32), label=y.astype(np.int8))
                with open(os.path.join(a.out_dir, "runs.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(RUNS[0])); w.writeheader(); w.writerows(RUNS)
                print(f"[EVAL] {R['name']} | median margin {np.median(m):.3f}, median CE {np.median(ce):.4f} | {time.time() - t0:.0f}s", flush=True)
            del base, peft_model
            if device == "cuda":
                torch.cuda.empty_cache()
        del sd

    # ---- summary
    labels = [P["label"] for P in plan["pz"]]
    per_pz, complete = aggregate(RUNS, a.arms, labels, a.seeds)
    L = []
    say = lambda s="": (print(s), L.append(s))
    say("clean_margin_1230: SST-2 test, all clean sentences; last epoch (19), before Pt")
    say("per run the median over sentences; per PZ the median of the seeds; then the mean over PZs [min, max over PZs]")
    say(f"PZs used ({len(complete)}): {complete}")
    if [l for l in labels if l not in complete]:
        say(f"PZs left out (some arm or seed missing): {[l for l in labels if l not in complete]}")
    say(f"\n{'arm':>9s} | {'median margin':>24s} | {'median CE':>24s}")
    for arm in a.arms:
        cells = [f"{per_pz[(arm, m)].mean():8.4f} [{per_pz[(arm, m)].min():.4f}, {per_pz[(arm, m)].max():.4f}]" for m in MET]
        say(f"{arm:>9s} | " + " | ".join(f"{c:>24s}" for c in cells))
    refs = [("plain", [x for x in a.arms if x != "plain"])]
    if "K" in a.arms:
        refs.append(("K", [x for x in a.arms if x in ("K+proj", "K+pen")]))
    for ref, arms in refs:
        say(f"\nagainst {ref} (difference of the PZ means; PZs with a smaller margin / a larger CE)")
        for arm in arms:
            dm = per_pz[(arm, "margin")] - per_pz[(ref, "margin")]
            dc = per_pz[(arm, "ce")] - per_pz[(ref, "ce")]
            say(f"  {arm:>9s}: margin {dm.mean():+.4f} ({int((dm < 0).sum())}/{len(dm)} smaller) | CE {dc.mean():+.4f} ({int((dc > 0).sum())}/{len(dc)} larger)")
    open(os.path.join(a.out_dir, "summary.txt"), "w").write("\n".join(L) + "\n")
    print(f"[DONE] {len(RUNS)} runs | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
