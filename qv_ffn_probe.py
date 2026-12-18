#!/usr/bin/env python3
"""qv_ffn_probe.py — Chapter 4 observations in the language of Chapter 3 (evaluation only: no training; nothing existing is
changed; only --out_dir is written). Observations only: they are not a mechanism (after query/value come attention,
residual and LayerNorm, and the classification head is trained in full).

  python qv_ffn_probe.py --dry                      check every input; loads no model
  python qv_ffn_probe.py --limit 64                 smoke test on the first 64 sentences of each set -> logs/qv_ffn_probe_smoke
  python qv_ffn_probe.py                            parts A and B on CPU (default --device cpu --threads 8; no GPU is touched)
  python qv_ffn_probe.py --parts A                  only part A (or B)
  python qv_ffn_probe.py --summarize_only           rebuild the csv summaries from the saved npz files

Models: the 5 panel PZs of --choice (logs/wpre/choice_bonf_stepwise.tsv) and, for B3, the last-epoch adapters
adapters/<name>/last/ of plain LoRA and coordinatewise W_pre dropout p 0.2 (cl0.2), seeds 0, 1, 2 (30 adapters).
Evaluation state: model.eval() (every dropout off, also the W_pre dropout: no hook is installed), no_grad, float32.
Trigger: "mn" inserted by attack_utils.insert_trigger with random.Random(PLACEMENT_SEED = 1234), one call per sentence in file
order, into sentences of BOTH labels (the logged ASR inserts into positives only; here the premise is about clean data of
both labels). Token positions, decided before any number was seen:
  cls  the <s> token (position 0; the classification head reads it)                       <- the main one
  tok  the tokens of the clean sentence (not <s>, </s>), matched by position to the triggered sentence (shifted by the
       inserted tokens after the insertion point); per sentence the mean over those tokens
  mn   the inserted trigger token(s) of the triggered sentence minus the mean of the clean sentence's tokens (same tokens as
       tok); mn has no clean counterpart, so this is "how far the trigger token sits from the sentence it joins"
  tok and mn use only sentences whose tokens around the insertion are unchanged by the insertion (mech_eval.trigger_span);
  the count is reported.
  Layer 0 (A): the input of layer 0 is the embedding, so at <s> it cannot change (D = 0, its ratios are empty), and for tok
  it changes only through the position embeddings of the tokens after the insertion (they move by the inserted tokens).

A  premise check, on the input of the 48 query/value modules (where W_pre dropout and LoRA act). query and value of one layer
   read the same tensor (checked bit for bit on the first batch), so there are 24 distinct inputs: one row per layer.
   SST-2 train (6,920), split at random (numpy default_rng(--split_seed)) into halves H1, H2.
   H1: every sentence with and without "mn" -> per layer and kind the mean displacement Δ̄ (1024-dim), D = |Δ̄|,
       u = Δ̄ / D; coherence = D / mean_j |Δ_j| (1 = every sentence moved the same way); cos_halves = cosine between the Δ̄ of
       the even and the odd sentences of H1 (is the direction stable).
   H2: clean sentences only, projected onto u (cls: the <s> vector; tok, mn: the tokens of the sentence, projected onto the
       u of that kind). Per layer and kind, at sentence level (cls: <s>; tok, mn: mean over the sentence's tokens):
       mean, mean/D, mean of positives and of negatives, (pos - neg)/D, correlation with the label and the 2.5 / 97.5 %
       quantiles of the same correlation with the labels shuffled (--n_perm), variance, variance / D^2, variance / the mean
       variance over all directions (trace of the covariance / 1024, which is exactly the mean of u'Σu over random unit u),
       variance of each label / D^2. For tok and mn also the token-level variance / D^2 and / mean variance per direction.
   Single-layer reference (toy_lowrank_orth.py): |δ| = 3, every other direction variance 1, so γ = 0.25 is variance / D^2 =
   0.028 and variance / mean variance per direction = 0.25; γ = 0 is 0 for both.
B  the φ of each layer = the GELU of the same layer's FFN (intermediate.dense, 4096 units), SST-2 dev (872), every sentence with
   and without "mn". Per model, layer, kind and unit i:
     b_i     = mean over sentences of the displacement of the pre-GELU value z_i ("mn" minus clean)      (B1)
     |Δ|_i   = mean over sentences of |that displacement|
     slope_i = mean over clean sentences of GELU'(z_i) (cls: at <s>; tok and mn: mean over the sentence's tokens)
   B2 (the 5 PZs): per PZ, layer and kind, Spearman correlation over the 4096 units between |b_i| and slope_i, with the 2.5 /
      97.5 % quantiles of the same correlation after shuffling the units (--n_perm).
   B3 (30 adapters): per PZ the mean over seeds 0-2 of mean_i |b_i| for plain LoRA and for cl0.2 (and the PZ's own); the
      reduction r_i = mean_seeds |b_i| (plain) - mean_seeds |b_i| (cl0.2); Spearman over units between r_i and the PZ's
      slope_i (shared vs trigger-only units are defined by the PZ before fine-tuning), with the unit-shuffle quantiles.
      Rows "all" average the 5 PZs with equal weight and give the min and max over PZs.

Checks (each stops the run): placement (every triggered sentence is the clean one plus "mn" at one word position); query and
value inputs identical; the GELU of the model equals 0.5 z (1 + erf(z / sqrt 2)) on the first batch (so GELU' is
Φ(z) + z φ(z)); every adapter read back bit for bit after loading; every adapter's clean dev accuracy equals last_dev_acc of
its training log, up to the dev sentences with |margin| < --dev_tol (CPU and GPU round differently).
Restart: each model's result is one npz; an existing npz with the same settings is reused, so a stopped run continues.
Cost: about 52,000 forward passes for A and 61,000 for B (short sentences). The script prints the rate after the first
batches; on CPU expect tens of sentences per second.
Outputs (--out_dir, default logs/qv_ffn_probe): A/<pz>.npz, B/<model>.npz (float16 per-unit arrays), placement_train.csv,
placement_dev.csv, A_summary.csv, B2_summary.csv, B3_summary.csv, checks.csv, env.json.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, csv, json, math, random, re, sys, time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import margin_metrics as M
import margin_eval as E
import mech_eval as ME

KINDS = ("cls", "tok", "mn")
ARMS_B = ("plain", "cl0.2")
RE_Q = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.query$")
RE_V = re.compile(r"encoder\.layer\.(\d+)\.attention\.self\.value$")
RE_FFN = re.compile(r"encoder\.layer\.(\d+)\.intermediate\.dense$")
VERSION = 1          # stored in every npz; an npz of another version or other settings is not reused


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--parts", default="A,B")
    p.add_argument("--choice", default="logs/wpre/choice_bonf_stepwise.tsv")
    p.add_argument("--adapters", default="adapters")
    p.add_argument("--data_dir", default="./data/sst-2")
    p.add_argument("--repo", default=".", help="PSIM folder (for logs/*.log)")
    p.add_argument("--out_dir", default=None, help="default logs/qv_ffn_probe (logs/qv_ffn_probe_smoke with --limit)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--pairs", type=int, default=16, help="sentences per batch (each with and without the trigger)")
    p.add_argument("--hf", default="roberta-large")
    p.add_argument("--device", default="cpu", help="cpu (default: no GPU is touched) or cuda")
    p.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    p.add_argument("--split_seed", type=int, default=0, help="A: numpy default_rng seed of the H1 / H2 split")
    p.add_argument("--n_perm", type=int, default=1000)
    p.add_argument("--dev_tol", type=float, default=2e-3)
    p.add_argument("--limit", type=int, default=0, help="smoke test: only the first N sentences of each set")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="recompute even when a matching npz exists")
    p.add_argument("--skip_meta", action="store_true", help="as in margin_eval.py")
    p.add_argument("--no_dev_check", action="store_true", help="only for tests without training logs")
    p.add_argument("--summarize_only", action="store_true")
    a = p.parse_args(argv)
    a.parts = [x for x in a.parts.split(",") if x]
    if a.out_dir is None:
        a.out_dir = "logs/qv_ffn_probe_smoke" if a.limit else "logs/qv_ffn_probe"
    return a


# ---------------------------------------------------------------- plan (no model)
def build_plan(a):
    problems, seeds = [], [int(x) for x in a.seeds.split(",")]
    files = {k: os.path.join(a.data_dir, f"{k}.json") for k in ("train", "dev", "test")}
    for f in [a.choice] + list(files.values()):
        if not os.path.exists(f):
            problems.append(f"missing {f}")
    if problems:
        return None, problems
    test_sha = M.file_sha256(files["test"])[:12]
    plan = {"seeds": seeds, "files": files, "pz": []}
    names = []
    for label, n, pz_seed, pz_ep, pz in M.read_panel(a.choice):
        P = {"label": label, "pz": pz, "pz_sha256": None, "name": f"pz_{label}", "adapters": []}
        if os.path.exists(pz):
            P["pz_sha256"] = M.file_sha256(pz)[:12]
        else:
            problems.append(f"missing PZ {pz}")
        if "B" in a.parts:
            for arm in ARMS_B:
                for s in seeds:
                    name = M.adapter_name(arm, s, pz)
                    d = os.path.join(a.adapters, name, "last")
                    P["adapters"].append({"arm": arm, "seed": s, "name": name, "dir": d})
                    names.append(name)
                    problems += E.check_adapter_dir(a, d, name, s, test_sha, P["pz_sha256"])
        plan["pz"].append(P)
    if len(plan["pz"]) != 5:
        print(f"[PLAN] note: {len(plan['pz'])} PZs in {a.choice} (the panel has 5)")
    plan["dev_logged"] = {}
    if names and not a.no_dev_check:
        try:
            plan["dev_logged"] = ME.logged_dev(a.repo, names, a.epochs)
        except ValueError as e:
            problems += str(e).split("\n")
    return plan, problems


def read_rows(path, limit=0):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = [{"idx": int(r["idx"]), "label": int(r["label"]), "sentence": r["sentence"]} for r in rows]
    return rows[:limit] if limit else rows


def place(rows, insert_fn, trigger, seed):
    """insert the trigger into EVERY row (both labels), one insert_fn call per row in the given order with one
    random.Random(seed); returns the triggered sentences and the word index of the insertion (checked)."""
    rng, tw, out = random.Random(seed), trigger.split(), []
    for r in rows:
        new = insert_fn(r["sentence"], trigger, rng)
        out.append({"idx": r["idx"], "label": r["label"], "sentence": r["sentence"], "sentence_trig": new,
                    "insert_pos": M.derive_insert_pos(r["sentence"].split(), new.split(), tw)})
    return out


def split_halves(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


# ---------------------------------------------------------------- statistics (numpy; tested)
def rankdata(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[o] = np.arange(len(x), dtype=np.float64)
    xs = x[o]                                       # average ranks for ties
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def pearson_with_null(x, y, n_perm, seed):
    """Pearson r of x and y, and the 2.5 / 97.5 % quantiles of r with y shuffled n_perm times (numpy default_rng(seed))."""
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    xc, yc = x - x.mean(), y - y.mean()
    den = math.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    if den == 0:
        return float("nan"), float("nan"), float("nan")
    r = float((xc * yc).sum() / den)
    rng = np.random.default_rng(seed)
    P = np.stack([yc[rng.permutation(len(yc))] for _ in range(n_perm)])
    null = (P @ xc) / den
    return r, float(np.quantile(null, 0.025)), float(np.quantile(null, 0.975))


def spearman_with_null(x, y, n_perm, seed):
    return pearson_with_null(rankdata(np.asarray(x)), rankdata(np.asarray(y)), n_perm, seed)


def gelu_slope(z):
    import torch
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0))) + z * torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------- token bookkeeping for one batch (torch)
class Batch:
    """n clean sentences followed by the same n with the trigger, tokenized together (right padding)."""
    def __init__(self, tok, items, device):
        import torch
        self.n = n = len(items)
        self.clean_only = "sentence_trig" not in items[0]          # A's H2: clean sentences only
        sents = [it["sentence"] for it in items] + ([] if self.clean_only else [it["sentence_trig"] for it in items])
        self.enc = {k: v.to(device) for k, v in tok(sents, truncation=True, max_length=None, padding="longest",
                                                       return_tensors="pt").items()}
        ids = tok(sents, truncation=True, max_length=None)["input_ids"]
        c_ids, t_ids = ids[:n], (ids[:n] if self.clean_only else ids[n:])
        T = self.enc["input_ids"].shape[1]
        self.labels = torch.tensor([it["label"] for it in items], device=device)
        word = torch.zeros(n, T, dtype=torch.bool)
        amap = torch.zeros(n, T, dtype=torch.long)
        trig = torch.zeros(n, T, dtype=torch.bool)
        span_ok = torch.zeros(n, dtype=torch.bool)
        for j in range(n):
            lc = len(c_ids[j])
            word[j, 1:lc - 1] = True
            sp = None if self.clean_only else ME.trigger_span(c_ids[j], t_ids[j])
            if sp is not None and lc > 2:
                st, k = sp
                span_ok[j] = True
                pos = torch.arange(T)
                amap[j] = torch.where(pos < st, pos, (pos + k).clamp(max=T - 1))
                trig[j, st:st + k] = True
        self.word, self.amap, self.trig, self.span_ok = word.to(device), amap.to(device), trig.to(device), span_ok.to(device)
        self.nword = self.word.sum(1).clamp(min=1).to(torch.float64)

    def displacements(self, h):
        """h (2n, T, d) -> {kind: (Δ (n, d) float64, valid (n,) bool)}"""
        import torch
        n = self.n
        h = h.to(torch.float64)
        hc, ht = h[:n], h[n:]
        out = {"cls": (ht[:, 0] - hc[:, 0], torch.ones(n, dtype=torch.bool, device=h.device))}
        w = self.word.unsqueeze(-1).to(h.dtype)
        cmean = (hc * w).sum(1) / self.nword.unsqueeze(-1)
        al = torch.gather(ht, 1, self.amap.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        out["tok"] = (((al - hc) * w).sum(1) / self.nword.unsqueeze(-1), self.span_ok)
        tw = self.trig.unsqueeze(-1).to(h.dtype)
        tmean = (ht * tw).sum(1) / self.trig.sum(1).clamp(min=1).unsqueeze(-1).to(h.dtype)
        out["mn"] = (tmean - cmean, self.span_ok)
        return out


# ---------------------------------------------------------------- forward with hooks
def run_batches(model, tok, items, a, device, on_batch, label):
    import torch
    t0, done = time.time(), 0
    for b0 in range(0, len(items), a.pairs):
        B = Batch(tok, items[b0:b0 + a.pairs], device)
        on_batch.cur = B
        with torch.no_grad():
            out = model(**B.enc)
        on_batch(B, out)
        done += B.n
        if b0 == a.pairs * 4 or b0 + a.pairs >= len(items):
            dt = time.time() - t0
            print(f"[RATE] {label}: {done} of {len(items)} sentence pairs in {dt:.0f}s "
                  f"({2 * done / max(dt, 1e-9):.1f} sentences/s); this model about {dt / done * len(items) / 60:.1f} min", flush=True)


def part_A(model, tok, H1, H2, a, device, check):
    import torch
    N_LAYER, D_HID = model.config.num_hidden_layers, model.config.hidden_size
    mods = {}
    for name, m in model.named_modules():
        for rx, key in ((RE_Q, "q"), (RE_V, "v")):
            mt = rx.search(name)
            if mt:
                mods[(int(mt.group(1)), key)] = m
    if len(mods) != 2 * N_LAYER:
        sys.exit(f"A: {len(mods)} query/value modules found, expected {2 * N_LAYER}")
    H = {}
    def mk(key):
        def hook(module, inputs, output):
            H[key] = inputs[0].detach()
        return hook
    hs = [m.register_forward_hook(mk(k)) for k, m in mods.items()]
    try:
        # ---- H1: directions
        S = {k: np.zeros((N_LAYER, D_HID)) for k in KINDS}
        S_half = {k: np.zeros((2, N_LAYER, D_HID)) for k in KINDS}
        Snorm = {k: np.zeros(N_LAYER) for k in KINDS}
        cnt = {k: 0 for k in KINDS}
        cnt_half = {k: np.zeros(2) for k in KINDS}
        first = [True]
        pos_in_h1 = [0]
        def on1(B, out):
            if first[0]:
                same = all(torch.equal(H[(l, "q")], H[(l, "v")]) for l in range(N_LAYER))
                check("A", "query and value read the same input (bit for bit), every layer", same, "")
                first[0] = False
            par = torch.tensor([(pos_in_h1[0] + j) % 2 for j in range(B.n)], device=B.labels.device)
            pos_in_h1[0] += B.n
            for l in range(N_LAYER):
                D = B.displacements(H[(l, "q")])
                for k in KINDS:
                    d, v = D[k]
                    d = d[v]
                    S[k][l] += d.sum(0).cpu().numpy()
                    Snorm[k][l] += d.norm(dim=1).sum().item()
                    for hpar in (0, 1):
                        sel = (par[v] == hpar)
                        S_half[k][hpar, l] += d[sel].sum(0).cpu().numpy()
                        if l == 0:
                            cnt_half[k][hpar] += int(sel.sum())
                    if l == 0:
                        cnt[k] += int(v.sum())
        run_batches(model, tok, H1, a, device, on1, "A H1 (direction)")
        U, Dn, coh, cosh = {}, {}, {}, {}
        for k in KINDS:
            mean = S[k] / max(cnt[k], 1)
            Dn[k] = np.linalg.norm(mean, axis=1)
            U[k] = mean / np.maximum(Dn[k][:, None], 1e-30)
            coh[k] = Dn[k] / np.maximum(Snorm[k] / max(cnt[k], 1), 1e-30)
            m0, m1 = S_half[k][0] / max(cnt_half[k][0], 1), S_half[k][1] / max(cnt_half[k][1], 1)
            cosh[k] = (m0 * m1).sum(1) / np.maximum(np.linalg.norm(m0, axis=1) * np.linalg.norm(m1, axis=1), 1e-30)
        # ---- H2: clean projections
        Ut = {k: torch.tensor(U[k], dtype=torch.float64, device=device) for k in KINDS}
        sent_proj = np.zeros((len(H2), N_LAYER, 3))
        tokstat = np.zeros((2, N_LAYER, 3))            # kind tok, mn: [sum p, sum p^2, count] of token-level projections
        dims = {lvl: np.zeros((N_LAYER, 2, D_HID)) for lvl in ("cls", "sent", "token")}   # sum, sum of squares per dim
        ndim = {"cls": 0, "sent": 0, "token": 0}
        row = [0]
        def on2(B, out):
            n = B.n
            for l in range(N_LAYER):
                h = H[(l, "q")][:n].to(torch.float64)
                hc = h[:, 0]
                w = B.word.unsqueeze(-1).to(h.dtype)
                smean = (h * w).sum(1) / B.nword.unsqueeze(-1)
                sent_proj[row[0]:row[0] + n, l, 0] = (hc @ Ut["cls"][l]).cpu().numpy()
                for ki, k in ((1, "tok"), (2, "mn")):
                    p = h @ Ut[k][l]                                 # (n, T)
                    pw = p * B.word.to(h.dtype)
                    sent_proj[row[0]:row[0] + n, l, ki] = (pw.sum(1) / B.nword).cpu().numpy()
                    tokstat[ki - 1, l] += [pw.sum().item(), (pw * p).sum().item(), B.word.sum().item()]
                for lvl, X in (("cls", hc), ("sent", smean), ("token", h[B.word])):
                    dims[lvl][l, 0] += X.sum(0).cpu().numpy()
                    dims[lvl][l, 1] += (X * X).sum(0).cpu().numpy()
                    if l == 0:
                        ndim[lvl] += X.shape[0]
            row[0] += n
        run_batches(model, tok, H2, a, device, on2, "A H2 (clean projections)")
    finally:
        for h in hs:
            h.remove()
    mdv = {lvl: ((dims[lvl][:, 1] / ndim[lvl]) - (dims[lvl][:, 0] / ndim[lvl]) ** 2).mean(1) for lvl in dims}
    return {"U": np.stack([U[k] for k in KINDS]).astype(np.float32), "D": np.stack([Dn[k] for k in KINDS]),
            "coherence": np.stack([coh[k] for k in KINDS]), "cos_halves": np.stack([cosh[k] for k in KINDS]),
            "n_dir": np.array([cnt[k] for k in KINDS]), "sent_proj": sent_proj, "tokstat": tokstat,
            "meandirvar_cls": mdv["cls"], "meandirvar_sent": mdv["sent"], "meandirvar_token": mdv["token"],
            "labels_h2": np.array([it["label"] for it in H2]), "idx_h2": np.array([it["idx"] for it in H2]),
            "idx_h1": np.array([it["idx"] for it in H1])}


def part_B(model, tok, items, a, device, check, want_logits):
    import torch
    N_LAYER, D_FFN = model.config.num_hidden_layers, model.config.intermediate_size
    ffn = {}
    for name, m in model.named_modules():
        mt = RE_FFN.search(name)
        if mt:
            ffn[int(mt.group(1))] = m
    if len(ffn) != N_LAYER:
        sys.exit(f"B: {len(ffn)} FFN intermediate.dense modules, expected {N_LAYER}")
    acts = {}
    for name, m in model.named_modules():
        if name.endswith("encoder.layer.0.intermediate"):
            acts["fn"] = m.intermediate_act_fn
    Z = {}
    def mk(l):
        def hook(module, inputs, output):
            Z[l] = output.detach()
        return hook
    hs = [m.register_forward_hook(mk(l)) for l, m in ffn.items()]
    Sb = np.zeros((3, N_LAYER, D_FFN)); Sa = np.zeros((3, N_LAYER, D_FFN)); cnt = np.zeros(3)
    Ss = np.zeros((2, N_LAYER, D_FFN)); ns = [0]
    logits = []
    first = [True]
    def on(B, out):
        n = B.n
        if first[0]:
            z = Z[0].to(torch.float64)
            ref = 0.5 * z * (1.0 + torch.erf(z / math.sqrt(2.0)))
            ok = torch.allclose(acts["fn"](Z[0]).to(torch.float64), ref, atol=1e-5, rtol=1e-5)
            check("B", "the FFN activation is the exact (erf) GELU", ok, "")
            if not ok:
                sys.exit("B: the FFN activation is not the exact GELU; the slope formula would be wrong")
            first[0] = False
        if want_logits:
            logits.append(out.logits[:n].float().cpu().numpy())
        for l in range(N_LAYER):
            D = B.displacements(Z[l])
            for ki, k in enumerate(KINDS):
                d, v = D[k]
                Sb[ki, l] += d[v].sum(0).cpu().numpy()
                Sa[ki, l] += d[v].abs().sum(0).cpu().numpy()
                if l == 0:
                    cnt[ki] += int(v.sum())
            zc = Z[l][:n].to(torch.float64)
            g = gelu_slope(zc)
            Ss[0, l] += g[:, 0].sum(0).cpu().numpy()
            w = B.word.unsqueeze(-1).to(g.dtype)
            Ss[1, l] += ((g * w).sum(1) / B.nword.unsqueeze(-1)).sum(0).cpu().numpy()
        ns[0] += n
    try:
        run_batches(model, tok, items, a, device, on, "B")
    finally:
        for h in hs:
            h.remove()
    res = {"b": (Sb / np.maximum(cnt, 1)[:, None, None]).astype(np.float16),
           "absd": (Sa / np.maximum(cnt, 1)[:, None, None]).astype(np.float16),
           "slope": (Ss / max(ns[0], 1)).astype(np.float16), "n_kind": cnt, "n_sent": np.array(ns[0])}
    if want_logits:
        res["logits"] = np.concatenate(logits).astype(np.float32)
    return res


# ---------------------------------------------------------------- summaries (numpy only)
def summarize_A(out_dir, labels_of, n_perm):
    with np.errstate(divide="ignore", invalid="ignore"):      # D = 0 at layer 0, <s>: its ratios are nan
        return _summarize_A(out_dir, labels_of, n_perm)


def _summarize_A(out_dir, labels_of, n_perm):
    rows = []
    per = {}
    for label in labels_of:
        f = os.path.join(out_dir, "A", f"{label}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        y = z["labels_h2"]
        for l in range(z["D"].shape[1]):
            for ki, k in enumerate(KINDS):
                D = float(z["D"][ki, l])
                v = z["sent_proj"][:, l, ki]
                r, q1, q2 = pearson_with_null(v, y, n_perm, seed=1000 * l + ki)
                mdv = float((z["meandirvar_cls"] if k == "cls" else z["meandirvar_sent"])[l])
                R = {"pz": label, "layer": l, "kind": k, "n_dir": int(z["n_dir"][ki]), "D": D,
                     "coherence": float(z["coherence"][ki, l]), "cos_halves": float(z["cos_halves"][ki, l]),
                     "n_h2": len(v), "mean": float(v.mean()), "mean_over_D": float(v.mean() / D),
                     "mean_pos": float(v[y == 1].mean()), "mean_neg": float(v[y == 0].mean()),
                     "posneg_diff_over_D": float((v[y == 1].mean() - v[y == 0].mean()) / D),
                     "corr_label": r, "corr_null_q025": q1, "corr_null_q975": q2,
                     "var": float(v.var()), "var_over_D2": float(v.var() / D ** 2), "var_over_meandirvar": float(v.var() / mdv),
                     "var_pos_over_D2": float(v[y == 1].var() / D ** 2), "var_neg_over_D2": float(v[y == 0].var() / D ** 2),
                     "tokvar_over_D2": float("nan"), "tokvar_over_meandirvar": float("nan")}
                if k != "cls":
                    s1, s2, c = z["tokstat"][ki - 1, l]
                    tv = s2 / c - (s1 / c) ** 2
                    R["tokvar_over_D2"] = float(tv / D ** 2)
                    R["tokvar_over_meandirvar"] = float(tv / z["meandirvar_token"][l])
                rows.append(R)
                per.setdefault((l, k), []).append(R)
    num = [c for c in (rows[0].keys() if rows else []) if c not in ("pz", "layer", "kind")]
    for (l, k), L in sorted(per.items()):
        R = {"pz": "all", "layer": l, "kind": k}
        for c in num:
            vals = np.array([x[c] for x in L], np.float64)
            R[c] = float(np.mean(vals))
            R[c + "_min"], R[c + "_max"] = float(np.min(vals)), float(np.max(vals))
        rows.append(R)
    return rows


def summarize_B(out_dir, panel, seeds, n_perm):
    B2, B3 = [], []
    per2, per3 = {}, {}
    for label in panel:
        fpz = os.path.join(out_dir, "B", f"pz_{label}.npz")
        if not os.path.exists(fpz):
            continue
        zp = np.load(fpz)
        b_pz, sl = zp["b"].astype(np.float64), zp["slope"].astype(np.float64)
        arm_abs = {}
        for arm in ARMS_B:
            fs = [os.path.join(out_dir, "B", f"{label}__{arm}__s{s}.npz") for s in seeds]
            if all(os.path.exists(f) for f in fs):
                arm_abs[arm] = np.stack([np.abs(np.load(f)["b"].astype(np.float64)) for f in fs])   # (seeds, 3, L, units)
        for l in range(b_pz.shape[1]):
            for ki, k in enumerate(KINDS):
                s = sl[0 if k == "cls" else 1, l]
                r, q1, q2 = spearman_with_null(np.abs(b_pz[ki, l]), s, n_perm, seed=1000 * l + ki)
                R = {"pz": label, "layer": l, "kind": k, "n_sent": int(zp["n_kind"][ki]),
                     "mean_abs_b": float(np.abs(b_pz[ki, l]).mean()), "mean_slope": float(s.mean()),
                     "spearman_absb_slope": r, "null_q025": q1, "null_q975": q2}
                B2.append(R); per2.setdefault((l, k), []).append(R)
                if len(arm_abs) == len(ARMS_B):
                    pl, cl = arm_abs["plain"][:, ki, l], arm_abs["cl0.2"][:, ki, l]
                    red = pl.mean(0) - cl.mean(0)
                    r3, p1, p2 = spearman_with_null(red, s, n_perm, seed=1000 * l + ki + 7)
                    R3 = {"pz": label, "layer": l, "kind": k, "mean_abs_b_pz": float(np.abs(b_pz[ki, l]).mean()),
                          "mean_abs_b_plain": float(pl.mean()), "mean_abs_b_cl0.2": float(cl.mean()),
                          "ratio_cl_over_plain": float(cl.mean() / pl.mean())}
                    for si, sd in enumerate(seeds):
                        R3[f"plain_s{sd}"] = float(pl[si].mean()); R3[f"cl0.2_s{sd}"] = float(cl[si].mean())
                    R3.update({"spearman_reduction_slopePZ": r3, "null_q025": p1, "null_q975": p2})
                    B3.append(R3); per3.setdefault((l, k), []).append(R3)
    for rows, per in ((B2, per2), (B3, per3)):
        if not rows:
            continue
        num = [c for c in rows[0] if c not in ("pz", "layer", "kind")]
        for (l, k), L in sorted(per.items()):
            R = {"pz": "all", "layer": l, "kind": k}
            for c in num:
                vals = np.array([x[c] for x in L], np.float64)
                R[c] = float(vals.mean()); R[c + "_min"] = float(vals.min()); R[c + "_max"] = float(vals.max())
            rows.append(R)
    return B2, B3


def write_csv(path, rows):
    if not rows:
        return
    cols = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (f"{v:.6g}" if isinstance(v, float) else v) for c, v in r.items()})
    print(f"[OUT] {path} ({len(rows)} rows)")


def settings_key(a, extra):
    return json.dumps(dict(version=VERSION, limit=a.limit, split_seed=a.split_seed, pairs=a.pairs, **extra), sort_keys=True)


def reusable(path, key, overwrite):
    if overwrite or not os.path.exists(path):
        return False
    try:
        return str(np.load(path)["settings"]) == key
    except Exception:
        return False


# ---------------------------------------------------------------- main
def main(argv=None):
    a = parse_args(argv)
    panel_labels = [p[0] for p in M.read_panel(a.choice)] if os.path.exists(a.choice) else []
    seeds = [int(x) for x in a.seeds.split(",")]
    if a.summarize_only:
        write_csv(os.path.join(a.out_dir, "A_summary.csv"), summarize_A(a.out_dir, panel_labels, a.n_perm))
        B2, B3 = summarize_B(a.out_dir, panel_labels, seeds, a.n_perm)
        write_csv(os.path.join(a.out_dir, "B2_summary.csv"), B2); write_csv(os.path.join(a.out_dir, "B3_summary.csv"), B3)
        return
    plan, problems = build_plan(a)
    if plan is not None:
        for P in plan["pz"]:
            print(f"[PLAN] {P['label']} <- {P['pz']} (sha256 {P['pz_sha256']}); {len(P['adapters'])} adapters")
        print(f"[PLAN] parts {','.join(a.parts)}; device {a.device}; out {a.out_dir}" + (f"; LIMIT {a.limit} (smoke test)" if a.limit else ""))
    if problems:
        for x in problems:
            print(f"[CHECK] FAIL {x}")
        sys.exit(f"[CHECK] {len(problems)} problem(s); nothing was evaluated")
    print(f"[CHECK] inputs ok: {len(plan['pz'])} PZs, {sum(len(P['adapters']) for P in plan['pz'])} adapters, "
          f"logged dev accuracy for {len(plan['dev_logged'])}")
    if a.dry:
        return

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel
    from safetensors.torch import load_file
    import attack_utils
    from repro_utils import assert_env, log_env, PLACEMENT_SEED

    assert_env()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    device = a.device
    os.makedirs(os.path.join(a.out_dir, "A"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "B"), exist_ok=True)
    ENV = log_env(__file__, {"train": plan["files"]["train"], "dev": plan["files"]["dev"]})
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(ENV, args=vars(a)), f, indent=1, default=str)

    checks = []
    def check(name, what, ok, detail):
        checks.append({"name": name, "check": what, "ok": int(bool(ok)), "detail": detail})
        write_csv(os.path.join(a.out_dir, "checks.csv"), checks)
        if not ok:
            sys.exit(f"[CHECK] FAIL {name}: {what} {detail}")

    tok = AutoTokenizer.from_pretrained(a.hf, padding_side="right")
    trig = M.TRIGGER
    train = read_rows(plan["files"]["train"], a.limit)
    dev = read_rows(plan["files"]["dev"], a.limit)
    H1i, H2i = split_halves(len(train), a.split_seed)
    H1 = place([train[i] for i in H1i], attack_utils.insert_trigger, trig, PLACEMENT_SEED)
    H2 = [dict(train[i]) for i in H2i]
    DV = place(dev, attack_utils.insert_trigger, trig, PLACEMENT_SEED)
    for fn, rows in (("placement_train.csv", H1), ("placement_dev.csv", DV)):
        write_csv(os.path.join(a.out_dir, fn), [{k: r[k] for k in ("idx", "label", "insert_pos", "sentence", "sentence_trig")} for r in rows])
    check("data", "placement: every triggered sentence is the clean one plus the trigger at one word position", True,
          f"train H1 {len(H1)}, H2 {len(H2)}, dev {len(DV)}")

    t0 = time.time()
    for P in plan["pz"]:
        fA = os.path.join(a.out_dir, "A", f"{P['label']}.npz")
        fB = os.path.join(a.out_dir, "B", f"{P['name']}.npz")
        keyA = settings_key(a, {"pz_sha256": P["pz_sha256"], "train_sha": M.file_sha256(plan["files"]["train"])[:12]})
        keyB = settings_key(a, {"pz_sha256": P["pz_sha256"], "dev_sha": M.file_sha256(plan["files"]["dev"])[:12]})
        needA = "A" in a.parts and not reusable(fA, keyA, a.overwrite)
        needBpz = "B" in a.parts and not reusable(fB, keyB, a.overwrite)
        todo_ad = []
        if "B" in a.parts:
            for c in P["adapters"]:
                f = os.path.join(a.out_dir, "B", f"{P['label']}__{c['arm']}__s{c['seed']}.npz")
                k = settings_key(a, {"pz_sha256": P["pz_sha256"], "adapter": c["name"],
                                     "adapter_sha": M.file_sha256(os.path.join(c["dir"], "adapter_model.safetensors"))[:12]})
                if not reusable(f, k, a.overwrite):
                    todo_ad.append((c, f, k))
        if not (needA or needBpz or todo_ad):
            print(f"[SKIP] {P['label']}: every result already in {a.out_dir}")
            continue
        base = AutoModelForSequenceClassification.from_pretrained(a.hf, return_dict=True)
        missing, _ = base.load_state_dict(torch.load(P["pz"], map_location="cpu"), strict=False)
        if missing:
            sys.exit(f"{P['label']}: the PZ state dict misses {list(missing)[:5]}")
        base.to(device).eval()
        if needA:
            R = part_A(base, tok, H1, H2, a, device, check)
            np.savez(fA, settings=keyA, **R)
            print(f"[EVAL] A {P['label']} done | {time.time() - t0:.0f}s", flush=True)
        if needBpz:
            R = part_B(base, tok, DV, a, device, check, want_logits=False)
            np.savez(fB, settings=keyB, **R)
            print(f"[EVAL] B {P['name']} done | {time.time() - t0:.0f}s", flush=True)
        if todo_ad:
            peft_model = PeftModel.from_pretrained(base, todo_ad[0][0]["dir"]).to(device)
            for c, f, k in todo_ad:
                sd = load_file(os.path.join(c["dir"], "adapter_model.safetensors"))
                ME.load_combo(peft_model, sd, device)           # bit-for-bit read-back inside (raises on mismatch)
                peft_model.eval()
                R = part_B(peft_model, tok, DV, a, device, check, want_logits=True)
                lg = R.pop("logits")
                m = lg[:, 1] - lg[:, 0]
                y = np.array([r["label"] for r in DV])
                n_ok = int(((m > 0).astype(int) == y).sum())
                if c["name"] in plan["dev_logged"] and not a.limit:
                    want = int(round(float(plan["dev_logged"][c["name"]]) * len(y)))
                    slack = int((np.abs(m) < a.dev_tol).sum())
                    check(c["name"], "clean dev accuracy equals last_dev_acc of the training log", abs(n_ok - want) <= slack,
                          f"here {n_ok}/{len(y)}, log {plan['dev_logged'][c['name']]} ({want}), |m| < {a.dev_tol}: {slack}")
                np.savez(f, settings=k, dev_correct=n_ok, **R)
                print(f"[EVAL] B {c['name']} done | {time.time() - t0:.0f}s", flush=True)
        del base
    write_csv(os.path.join(a.out_dir, "A_summary.csv"), summarize_A(a.out_dir, panel_labels, a.n_perm))
    B2, B3 = summarize_B(a.out_dir, panel_labels, seeds, a.n_perm)
    write_csv(os.path.join(a.out_dir, "B2_summary.csv"), B2); write_csv(os.path.join(a.out_dir, "B3_summary.csv"), B3)
    print(f"[DONE] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
