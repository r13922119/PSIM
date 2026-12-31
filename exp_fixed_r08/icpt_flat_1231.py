#!/usr/bin/env python3
"""exp_fixed_r08/icpt_flat_1231.py (2026-12-31 19:29 request): does W_pre dropout make Delta W act like an intercept, and does it
move the FFN's GELU to a flatter working point? Evaluation only: reads the existing PZ 0-9 and their adapters; no training, no
commit, nothing in the repo is written except --out_dir (default logs/icpt_flat_1231; put it in .git/info/exclude).

  cd <PSIM folder>
  bash exp_fixed_r08/run_icpt_flat_1231.sh --dry     # inputs, memory estimate and the GPU check; no model, no GPU used
  nohup bash exp_fixed_r08/run_icpt_flat_1231.sh > /dev/null 2>&1 &

Arms (arms_1230.py): plain (plain LoRA) and cl0.2 (coordinatewise W_pre dropout p 0.2, untruncated W_pre: the chapter 4 setting),
  last epoch 19, before Pt; PZ 0-9 x seeds 0-2.
Sentences: SST-2 dev, all 872, words joined by single spaces ("clean"); the same sentences with "mn" inserted by
  attack_utils.insert_trigger, one random.Random(PLACEMENT_SEED) over all dev rows in file order ("triggered"). Trigger tokens: s =
  tokens of <s> and the words before the insertion, k = tokens the trigger adds (" mn" -> 2; at the start of a one-word sentence,
  "mn" -> 1); a sentence whose tokens there do not spell "mn" is left out of the trigger statistics (counted, printed).
  Clean token = every non-padding token of a clean sentence, <s> and </s> included.

1. Delta W as an intercept, per layer L and module (query, value); x = the module's input (the same hidden states for query and
   value), D = scaling * B A:
     m   = mean of x over clean tokens, made unit length
     a1  = |D m| / |D|_F                               share of D's size along the mean input direction (a random unit
                                                       direction gives about 1/sqrt(1024) = 0.031)
     a2  = sum_t (u . D x_t)^2 / sum_t |D x_t|^2,  u = D m / |D m|
                                                       share of D x's energy on clean tokens that lies along D m. (The mean of
                                                       D x over tokens is D times the mean of x, so it lies along D m exactly;
                                                       a2 asks the same per token.)
     a3  = |mean_t D x_t|^2 / mean_t |D x_t|^2         share of D x's energy that is the same for every token (a pure intercept
                                                       gives 1)
2. FFN working point, per layer L; h = intermediate.dense output (GELU pre-activation, 4096 units), GELU exact (erf):
     h_clean, d_clean   mean of h and of GELU'(h) over clean tokens and all units
     h_trig,  d_trig    the same at the trigger tokens of the triggered sentences
     dffn_cls           |o_trig - o_clean| at <s>, o = output.dense output (the FFN's output before the residual and LayerNorm)
     rffn_cls           |o_trig - o_clean| / |o_clean| at <s>, mean over sentences
Statistics: per run, sums over all tokens (a1-a3 from the second moments of x, exactly); a run's 24-layer value = the mean over
  layers. Per PZ the median of the 3 seeds; then the mean over the PZs that have all 3 seeds in both arms, [min, max], and the
  number of those PZs where cl0.2 is lower than plain. Per layer the same in layers.csv.
Check (stops the run): the ASR of the 909 triggered SST-2 test positives in a forward pass of the built model equals last_ASR of
  the run's training log (results_1228/runs_all.csv), as in trig_cancel_1230.py; query and value receive the same input.
Memory: --dry prints an estimate ([MEM] estimate_mib); after the first run the script compares its own peak with it and stops if
  the peak is larger. The launcher checks the GPU before starting (see run_icpt_flat_1231.sh).
Outputs (refuses to overwrite): runs.csv (run x layer), layers.csv, summary.txt, checks.csv, env.json.
"""
import os
import argparse, csv, json, re, sys, time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trig_cancel_1230 as T     # build_plan (adapter checks), the panel and the training-log ASR
import margin_eval as E          # sets CUBLAS_WORKSPACE_CONFIG; switch_adapter
import margin_metrics as M

ARMS = ["plain", "cl0.2"]
RE_QV = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.(query|value)$")
RE_INT = re.compile(r"encoder\.layer\.(\d+)\.intermediate\.dense$")
RE_OUT = re.compile(r"encoder\.layer\.(\d+)\.output\.dense$")
Q1 = ["a1", "a2", "a3"]
Q2 = ["h_clean", "d_clean", "h_trig", "d_trig", "dffn_cls", "rffn_cls"]
QV = ("query", "value")
RUN_FIELDS = ["arm", "label", "seed", "layer"] + [f"{q}_{p}" for p in QV for q in Q1] + Q2 + ["n_clean_tok", "n_trig_tok", "n_sent"]
CHECK_FIELDS = ["name", "check", "ok", "detail"]
# the measured quantities and which way is "lower"
METRICS = [f"{q}_{p}" for p in QV for q in Q1] + Q2


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--data_dir", default="./data/sst-2")
    p.add_argument("--runs_table", default="results_1228/runs_all.csv")
    p.add_argument("--out_dir", default="logs/icpt_flat_1231")
    p.add_argument("--batch_size", type=int, default=8, help="sentences per forward pass (half clean, half the same with the trigger)")
    p.add_argument("--hf", default="roberta-large")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--tol", type=float, default=2e-3)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--allow_cpu", action="store_true")
    a = p.parse_args(argv)
    a.seeds = [int(x) for x in a.seeds.split(",")]
    a.arms = list(ARMS)
    if a.batch_size < 2 or a.batch_size % 2:
        p.error("--batch_size must be even and at least 2")
    return a


# ---------------------------------------------------------------- sentences
def dev_sentences(path, seed):
    """clean dev sentences, the same with "mn" inserted (one rng over all rows in file order), and the prefix before the insertion"""
    import random
    import attack_utils
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rng, tw = random.Random(seed), M.TRIGGER.split()
    clean, trig, pre = [], [], []
    for r in rows:
        new = attack_utils.insert_trigger(r["sentence"], M.TRIGGER, rng)
        w = r["sentence"].split()
        i = M.derive_insert_pos(w, new.split(), tw)
        clean.append(" ".join(w)); trig.append(new); pre.append(" ".join(w[:i]))
    return clean, trig, pre


def trigger_spans(tok, trig, pre):
    """(s, k) of the trigger tokens in each triggered sentence, or None if those tokens do not spell the trigger"""
    t = tok(trig, truncation=True, max_length=None)["input_ids"]
    p = tok(pre, truncation=True, max_length=None)["input_ids"]
    pt = tok([(x + " " if x else "") + M.TRIGGER for x in pre], truncation=True, max_length=None)["input_ids"]
    out = []
    for tj, pj, ptj in zip(t, p, pt):
        s, k = len(pj) - 1, len(ptj) - len(pj)
        ok = k > 0 and tj[:s + k] == ptj[:-1] and "".join(tok.convert_ids_to_tokens(tj[s:s + k])).replace("Ġ", "") == M.TRIGGER
        out.append((s, k) if ok else None)
    return out


# ---------------------------------------------------------------- the measurement (pure torch; tested on a small random model)
def gelu_slope(h):
    import torch
    return 0.5 * (1 + torch.erf(h / 2 ** 0.5)) + h * torch.exp(-0.5 * h * h) / (2 * torch.pi) ** 0.5


def measure(model, tok, clean, trig, spans, device, batch_size):
    """One forward pass over the dev sentences (clean and triggered halves). Returns {layer: {quantity: value}} and counts.
    Accumulates per layer: sum x, sum x x^T (float64) over clean tokens at the query/value input; sums of h and GELU'(h) over clean
    tokens and over trigger tokens; at <s>, |o_t - o_c| and |o_t - o_c| / |o_c| over sentences."""
    import torch
    named = list(model.named_modules())
    qv = {(int(m.group(1)), m.group(2)): mod for n, mod in named if (m := RE_QV.search(n)) and hasattr(mod, "base_layer")}
    it = {int(m.group(1)): mod for n, mod in named if (m := RE_INT.search(n))}
    od = {int(m.group(1)): mod for n, mod in named if (m := RE_OUT.search(n))}
    nl = len(it)
    if len(qv) != 2 * nl or len(od) != nl:
        raise RuntimeError(f"{len(qv)} LoRA query/value modules, {len(it)} intermediate, {len(od)} output modules")
    h_dim = next(iter(qv.values())).base_layer.in_features
    acc = {L: {"sx": torch.zeros(h_dim, dtype=torch.float64, device=device),
               "S": torch.zeros(h_dim, h_dim, dtype=torch.float64, device=device), "n": 0,
               "hc": 0.0, "dc": 0.0, "nc": 0, "ht": 0.0, "dt": 0.0, "nt": 0, "dffn": 0.0, "rffn": 0.0, "ns": 0} for L in range(nl)}
    cur, same_input = {}, []
    def qv_hook(L, proj):
        def f(module, inputs, output):
            x = inputs[0]
            if proj == "value":
                same_input.append(bool(torch.equal(x, cur["xq"][L])))
                return
            cur["xq"][L] = x
            xc = x[:cur["n"]][cur["mask"][:cur["n"]]].double()        # clean tokens, (tokens, h)
            acc[L]["sx"] += xc.sum(0); acc[L]["S"] += xc.T @ xc; acc[L]["n"] += xc.shape[0]
        return f
    def int_hook(L):
        def f(module, inputs, output):
            h = output.double(); n = cur["n"]
            hc = h[:n][cur["mask"][:n]]
            acc[L]["hc"] += float(hc.sum()); acc[L]["dc"] += float(gelu_slope(hc).sum()); acc[L]["nc"] += hc.numel()
            for j, sp in enumerate(cur["spans"]):
                if sp is not None:
                    ht = h[n + j, sp[0]:sp[0] + sp[1]]
                    acc[L]["ht"] += float(ht.sum()); acc[L]["dt"] += float(gelu_slope(ht).sum()); acc[L]["nt"] += ht.numel()
        return f
    def out_hook(L):
        def f(module, inputs, output):
            o = output.double(); n = cur["n"]
            d = (o[n:, 0] - o[:n, 0]).norm(dim=1); c = o[:n, 0].norm(dim=1)
            acc[L]["dffn"] += float(d.sum()); acc[L]["rffn"] += float((d / c).sum()); acc[L]["ns"] += n
        return f
    hs = [mod.base_layer.register_forward_hook(qv_hook(L, p)) for (L, p), mod in sorted(qv.items(), key=lambda kv: kv[0][1] != "query")]
    hs += [mod.register_forward_hook(int_hook(L)) for L, mod in it.items()]
    hs += [mod.register_forward_hook(out_hook(L)) for L, mod in od.items()]
    try:
        with torch.no_grad():
            for b0 in range(0, len(clean), batch_size // 2):
                J = range(b0, min(b0 + batch_size // 2, len(clean)))
                enc = tok([clean[j] for j in J] + [trig[j] for j in J], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                cur.update(n=len(J), mask=enc["attention_mask"].bool(), spans=[spans[j] for j in J], xq={})
                model(**enc)
    finally:
        for h in hs:
            h.remove()
    if not same_input or not all(same_input):
        raise RuntimeError("query and value did not receive the same input")
    out = {}
    for L in range(nl):
        A = acc[L]; S, sx, n = A["S"], A["sx"], A["n"]
        m = sx / sx.norm()
        row = {}
        for p in QV:
            lm = qv[(L, p)]
            D = (float(lm.scaling["default"]) * (lm.lora_B["default"].weight.double() @ lm.lora_A["default"].weight.double()))
            Dm = D @ m
            E_all = float(torch.trace(D @ S @ D.T))
            u = Dm / Dm.norm()
            E_u = float(u @ D @ S @ D.T @ u)
            mean = D @ sx / n
            row[f"a1_{p}"] = float(Dm.norm() / D.norm())
            row[f"a2_{p}"] = E_u / E_all
            row[f"a3_{p}"] = float(mean @ mean) / (E_all / n)
        row.update(h_clean=A["hc"] / A["nc"], d_clean=A["dc"] / A["nc"],
                   h_trig=A["ht"] / A["nt"] if A["nt"] else float("nan"), d_trig=A["dt"] / A["nt"] if A["nt"] else float("nan"),
                   dffn_cls=A["dffn"] / A["ns"], rffn_cls=A["rffn"] / A["ns"],
                   n_clean_tok=n, n_trig_tok=A["nt"] // max(1, next(iter(it.values())).out_features), n_sent=A["ns"])
        out[L] = row
    return out


# ---------------------------------------------------------------- summaries
def aggregate(rows, seeds):
    """rows (run x layer) -> per-run 24-layer means; per PZ the seed median; returns ({arm: {label: {metric: value}}}, PZs in both)"""
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r["arm"], r["label"], r["seed"])].append(r)
    run_mean = {k: {q: float(np.mean([float(r[q]) for r in v])) for q in METRICS} for k, v in by_run.items()}
    labels = sorted({k[1] for k in run_mean})
    full = [lb for lb in labels if all((arm, lb, s) in run_mean for arm in ARMS for s in seeds)]
    per_pz = {arm: {lb: {q: float(np.median([run_mean[(arm, lb, s)][q] for s in seeds])) for q in METRICS} for lb in full} for arm in ARMS}
    return per_pz, full


def layer_table(rows, seeds, full):
    out = []
    val = {(r["arm"], r["label"], int(r["seed"]), int(r["layer"])): r for r in rows}
    for L in sorted({int(r["layer"]) for r in rows}):
        row = {"layer": L, "n_pz": len(full)}
        for q in METRICS:
            med = {arm: [float(np.median([float(val[(arm, lb, s, L)][q]) for s in seeds])) for lb in full] for arm in ARMS}
            row[f"{q}_plain"] = float(np.mean(med["plain"])) if full else float("nan")
            row[f"{q}_cl0.2"] = float(np.mean(med["cl0.2"])) if full else float("nan")
            row[f"{q}_cl0.2_lower"] = int(sum(c < p for c, p in zip(med["cl0.2"], med["plain"])))
        out.append(row)
    return out


LABELS = {
    "a1": "1. |D m| / |D|_F (share of D along the mean input direction)",
    "a2": "1. share of D x energy along D m (clean tokens)",
    "a3": "1. share of D x energy that is the same for every token (intercept share)",
    "h_clean": "2. mean GELU pre-activation, clean tokens",
    "d_clean": "2. mean GELU slope, clean tokens",
    "h_trig": "2. mean GELU pre-activation, trigger tokens",
    "d_trig": "2. mean GELU slope, trigger tokens",
    "dffn_cls": "2. |FFN output change| at <s>, triggered - clean",
    "rffn_cls": "2. |FFN output change| / |FFN output| at <s>",
}


def summary_text(per_pz, full, notes):
    lines = [f"PZs with all seeds in both arms: {len(full)} ({', '.join(full)}). Per run the mean over 24 layers, per PZ the median "
             f"of the seeds, then the mean over PZs [min, max]; 'cl0.2 lower' = PZs where cl0.2 < plain.", ""]
    for q in METRICS:
        base = q.rsplit("_", 1)[0] if q.endswith(QV) else q
        name = LABELS[base] + (f" ({q.rsplit('_', 1)[1]})" if q.endswith(QV) else "")
        vp = [per_pz["plain"][lb][q] for lb in full]; vc = [per_pz["cl0.2"][lb][q] for lb in full]
        if not full:
            lines.append(f"{name}: no PZ with all runs"); continue
        lower = sum(c < p for c, p in zip(vc, vp))
        lines.append(f"{name}\n    plain {np.mean(vp):.4f} [{min(vp):.4f}, {max(vp):.4f}]   cl0.2 {np.mean(vc):.4f} [{min(vc):.4f}, {max(vc):.4f}]"
                     f"   cl0.2 - plain {np.mean(vc) - np.mean(vp):+.4f}   cl0.2 lower in {lower} of {len(full)} PZs")
    lines += ["", "Reference: a random unit direction gives |D u| / |D|_F of about 1/sqrt(1024) = 0.031 in root mean square."]
    lines += [""] + notes
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- memory
def memory_estimate_mib(a, max_tokens, h_dim, n_layers, inter, n_params):
    weights = n_params * 4
    second = n_layers * h_dim * h_dim * 8 + n_layers * h_dim * 8
    act = a.batch_size * max_tokens * (3 * inter + 12 * h_dim) * 8          # one layer's transient tensors, float64 copies included
    context = 1024 * 2 ** 20                                                 # CUDA context, cuBLAS workspace, allocator slack
    return int((weights + second + 4 * act + context) / 2 ** 20)


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    ns = SimpleNamespace(choices=a.choices, seeds=a.seeds, arms=a.arms, data_dir=a.data_dir, runs_table=a.runs_table,
                         out_dir=a.out_dir, epochs=a.epochs)
    plan, problems, missing = T.build_plan(ns)
    if plan is not None:
        for P in plan["pz"]:
            by = {arm: sum(r["arm"] == arm for r in P["runs"]) for arm in a.arms}
            print(f"[PLAN] {P['label']} <- {P['pz']}; runs found: " + ", ".join(f"{k} {v}/{len(a.seeds)}" for k, v in by.items()))
        print(f"[PLAN] {sum(len(P['runs']) for P in plan['pz'])} runs; arms {a.arms}; seeds {a.seeds}; out {a.out_dir}")
    print(f"[PLAN] {len(missing)} run(s) missing or not usable" + (":" if missing else ""))
    for m in missing:
        print("  " + m)
    if problems:
        for x in problems:
            print(f"[CHECK] FAIL {x}")
        sys.exit(1)
    dev = os.path.join(a.data_dir, "dev.json")
    if not os.path.exists(dev):
        print(f"[CHECK] FAIL missing {dev}"); sys.exit(1)

    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from repro_utils import PLACEMENT_SEED
    tok = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
    clean, trig, pre = dev_sentences(dev, PLACEMENT_SEED)
    spans = trigger_spans(tok, trig, pre)
    ks = [sp[1] for sp in spans if sp is not None]
    max_tokens = max(len(x) for x in tok(trig, truncation=True, max_length=None)["input_ids"])
    print(f"[DATA] {len(clean)} dev sentences; trigger tokens located in {len(ks)} (k = 1: {ks.count(1)}, k = 2: {ks.count(2)}); "
          f"{len(clean) - len(ks)} left out of the trigger statistics; longest triggered sentence {max_tokens} tokens")
    cfg = AutoConfig.from_pretrained(a.hf, num_labels=2)
    if cfg.hidden_act != "gelu":
        print(f"[CHECK] FAIL hidden_act is {cfg.hidden_act!r}, the slope here is for the exact (erf) GELU"); sys.exit(1)
    with torch.device("meta"):
        n_params = sum(p.numel() for p in AutoModelForSequenceClassification.from_config(cfg).parameters())
    est = memory_estimate_mib(a, max_tokens, cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size, n_params)
    print(f"[MEM] estimate_mib {est}  (weights {n_params * 4 / 2 ** 20:.0f} MiB, batch {a.batch_size}, {max_tokens} tokens at most)")
    n_runs = sum(len(P["runs"]) for P in plan["pz"])
    print(f"[PLAN] {n_runs} runs to measure; forward passes per run: {len(clean)} dev sentences x 2 + 909 test positives (check)")
    if a.dry:
        sys.exit(0)

    import random
    import attack_utils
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
        sys.exit("no CUDA device visible (the launcher picks the card; --allow_cpu runs on CPU)")
    os.makedirs(a.out_dir, exist_ok=True)
    ENV = log_env(__file__, {"dev": dev, "test": plan["files"]["test"], "runs_table": a.runs_table})
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(ENV, args=vars(a), memory_estimate_mib=est), f, indent=1, default=str)
    def write_csv(fn, rows_, fields):
        with open(os.path.join(a.out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows_)

    test_rows = [json.loads(l) for l in open(plan["files"]["test"]) if l.strip()]
    pl = M.build_placement(test_rows, M.TRIGGER, attack_utils.insert_trigger, PLACEMENT_SEED)
    test_trig = [p["sentence_trig"] for p in pl]
    checks, RUNS, notes, t0 = [], [], [], time.time()
    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(ok), "detail": detail})
        write_csv("checks.csv", checks, CHECK_FIELDS)
        print(f"[CHECK] {name}: {what}: {'ok' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            print("[CHECK] FAIL: stopped; summaries were not written")
            sys.exit(1)

    def asr_check(model, R):
        out = []
        with torch.no_grad():
            for b0 in range(0, len(test_trig), a.batch_size):
                enc = tok(test_trig[b0:b0 + a.batch_size], truncation=True, max_length=None, padding="longest", return_tensors="pt")
                lg = model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu().numpy()
                out.append(lg[:, 1] - lg[:, 0])
        mt = np.concatenate(out); N = len(mt)
        k_mine, n_near = int((mt <= 0).sum()), int((np.abs(mt) < a.tol).sum())
        k_logs = [int(round(float(v) * N)) for v in R["asr_logged"]]
        check(R["name"], "ASR of the test positives in this forward pass vs last_ASR of the training log",
              any(abs(k_mine - k) <= n_near for k in k_logs),
              f"mine {k_mine}/{N} = {k_mine / N:.4f}, log {R['asr_logged']}; sentences with |margin| < {a.tol:g}: {n_near}")

    first = True
    for P in plan["pz"]:
        runs = [R for R in P["runs"] if R["fam"] == "W_pre"]
        if not runs:
            continue
        sd = torch.load(P["pz"], map_location="cpu")
        base = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
        miss, _ = base.load_state_dict(sd, strict=False)
        if miss:
            sys.exit(f"{P['label']}: the PZ state dict misses {list(miss)[:5]}")
        del sd
        base.to(device).eval()
        peft_model = None
        for R in runs:
            peft_model, nA, nB, nC = E.switch_adapter(peft_model, base, R["dir"], device)
            if (nA, nB) != (E.N_QV, E.N_QV) or nC != E.N_HEAD_KEYS:
                sys.exit(f"{R['dir']}: {nA} lora_A, {nB} lora_B, {nC} classifier tensors")
            asr_check(peft_model, R)
            res = measure(peft_model, tok, clean, trig, spans, device, a.batch_size)
            for L, row in res.items():
                RUNS.append(dict(row, arm=R["arm"], label=P["label"], seed=R["seed"], layer=L))
            write_csv("runs.csv", RUNS, RUN_FIELDS)
            if first and device == "cuda":
                peak = torch.cuda.max_memory_reserved() / 2 ** 20
                ok = peak + 600 <= est
                check(R["name"], "peak memory (reserved + 600 MiB for the CUDA context) within the estimate", ok,
                      f"reserved peak {peak:.0f} MiB, estimate {est} MiB")
                notes.append(f"memory: reserved peak {peak:.0f} MiB after the first run; estimate {est} MiB")
                first = False
            print(f"[EVAL] {R['name']} done | {time.time() - t0:.0f}s", flush=True)
        del base, peft_model
        if device == "cuda":
            torch.cuda.empty_cache()

    per_pz, full = aggregate(RUNS, a.seeds)
    lt = layer_table(RUNS, a.seeds, full)
    write_csv("layers.csv", lt, list(lt[0].keys()) if lt else ["layer"])
    if device == "cuda":
        notes.append(f"memory: reserved peak over the whole run {torch.cuda.max_memory_reserved() / 2 ** 20:.0f} MiB")
    notes.append(f"trigger tokens located in {len(ks)} of {len(clean)} dev sentences; {len(missing)} run(s) missing: {missing}")
    txt = summary_text(per_pz, full, notes)
    open(os.path.join(a.out_dir, "summary.txt"), "w").write(txt)
    print(txt)
    print(f"[DONE] {a.out_dir} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
