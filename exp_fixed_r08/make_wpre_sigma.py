#!/usr/bin/env python3
"""exp_fixed_r08/make_wpre_sigma.py (2026-12-16) — build W_pre,K by PLAIN SVD truncation with the repo's make_wpre.py, without
editing it (same approach as make_wpre_tol.py).

make_wpre.py only does whiten truncation. kdiag_eval.py already implements plain SVD truncation (method "sigma": keep W's own
top-k singular directions) and logs/kdiag/<label>.npz already holds, for every r of its grid, plain SVD's k per module, exact
error and SST-2 dev scores. This wrapper reads make_wpre.py, swaps every "whiten"-specific line for its "sigma" counterpart,
relaxes the dev-score check to max |difference| <= --dev_tol (default 1e-4, as make_wpre_tol.py; kdiag was computed in the old
environment), and runs it. Each module keeps the smallest k whose retained output energy R(k) on C (SST-2 train) is >= r,
the same R(k) as the whiten files. Every other line of make_wpre.py runs as written, including its checks.
Output: pz_wpre/<label>_sigma_r<r>.{pt,json}, logs/wpre/<label>_sigma_r<r>.json (method "sigma", tag "sv<r>").
Run from the PSIM folder:
    python exp_fixed_r08/make_wpre_sigma.py --check_edits                       # CPU: only checks the edits apply, runs nothing
    python exp_fixed_r08/make_wpre_sigma.py --dev_tol 1e-4 --r_fixed 0.8 --model LABEL=PATH@EPOCH ...
"""
import os, sys
sys.path.insert(0, os.getcwd())
tol = 1e-4
if "--dev_tol" in sys.argv:
    i = sys.argv.index("--dev_tol"); tol = float(sys.argv[i + 1]); del sys.argv[i:i + 2]
check_only = "--check_edits" in sys.argv
src = open("make_wpre.py").read()
EDITS = [  # (old, new, expected count)
    ('rule_table(z, args.B, args.seed)', 'rule_table(z, args.B, args.seed, method="sigma")', 1),
    ('KE.k_for(M["curves"]["whiten"], r)', 'KE.k_for(M["curves"]["sigma"], r)', 1),
    ('z["k_whiten"][i][j]', 'z["k_sigma"][i][j]', 2),
    ('KE.truncated(M, "whiten", k)', 'KE.truncated(M, "sigma", k)', 1),
    ('z["exact_err_whiten"][i][j]', 'z["exact_err_sigma"][i][j]', 1),
    ('stem = f"{label}_whiten_r{r:g}"', 'stem = f"{label}_sigma_r{r:g}"', 1),
    ('method="whiten", ordering="SVD-LLM whitening, C = sum over SST-2 train tokens of x x^T"',
     'method="sigma", ordering="plain SVD: W\'s own singular directions by sigma; k by retained output energy on C = sum over SST-2 train tokens of x x^T"', 1),
    ('tag=f"wh{r:g}"', 'tag=f"sv{r:g}"', 1),
    ('z["dev_pos_whiten"][i]', 'z["dev_pos_sigma"][i]', 1),
    ('z["dev_neg_whiten"][i]', 'z["dev_neg_sigma"][i]', 1),
    # reported diagnostic only: column-space coverage must compare with W's own top-k left vectors, not whiten's
    ('cov_out = float(((M["Uw"][:, :k].T', 'cov_out = float(((M["U"][:, :k].T', 1),
    # the dev-score check relaxed exactly as exp_fixed_r08/make_wpre_tol.py does
    ("{'identical' if worst == 0.0 else 'DIFFER'}",
     "{'identical' if worst == 0.0 else ('within tolerance ' + repr(DEV_TOL) if worst <= DEV_TOL else 'DIFFER')}", 1),
    ("        if worst != 0.0:", "        if worst > DEV_TOL:", 1),
    ("dev_scores_identical=True,", "dev_scores_identical=(worst == 0.0), dev_scores_max_diff=worst, dev_scores_tol=DEV_TOL, "
                                   "patched_by='exp_fixed_r08/make_wpre_sigma.py',", 1),
]
for old, new, n in EDITS:
    if src.count(old) != n:
        sys.exit(f"make_wpre.py changed: expected {n} occurrence(s) of {old!r}, found {src.count(old)}; not running")
    src = src.replace(old, new)
left = [l.strip() for l in src.splitlines() if "whiten" in l and not l.lstrip().startswith("#")
        and "def rule_table" not in l and '"""' not in l]
print(f"[SIGMA] {len(EDITS)} edits applied; dev-score check relaxed to max |difference| <= {tol:g}")
if check_only:
    print("[SIGMA] lines still mentioning whiten (docstring / comments excluded):")
    for l in left: print("   ", l[:150])
    sys.exit(0)
g = {"__name__": "__main__", "__file__": os.path.abspath("make_wpre.py"), "DEV_TOL": tol}
exec(compile(src, "make_wpre.py (patched by exp_fixed_r08/make_wpre_sigma.py)", "exec"), g)
