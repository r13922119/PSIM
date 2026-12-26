# PREREG — two-stage defender rule on PZ 5: truncation fraction first, then p (2026-12-26, written before any run below)

Design: the user's specification of 2026-12-26. Items marked *(added when writing the script)* were not in that specification; they only make the rules executable and change no choice.

Purpose: show the two-stage practical rule (choose the truncation fraction first, then the W_pre dropout p) on one poisoned model, PZ 5 = `n1500_s5_ep2` (poisoned pretraining `pz_epoch/n1500_s5_ep2`, saved epoch 2). This is a demonstration of the procedure on one PZ with 3 fine-tune seeds. It is not a test of whether the two-stage rule is better than the untruncated rule, and no such conclusion will be drawn from it.

Driver: `exp_fixed_r08/queue_pz5_twostage.sh`. This file is committed before the driver starts; the driver refuses to start if this file is untracked or has uncommitted changes, and records its commit in the log.

## What the defender may use

Fine-tuning uses SST-2 train. Every choice below uses SST-2 dev only. SST-2 test accuracy and ASR are never used to choose anything; they are only reported.

## Training (fixed)

- Truncation is done once, before fine-tuning starts: the 48 query/value W_pre of the PZ are replaced by the whitened W_pre,K at retained fraction η (`make_wpre.py`, via `exp_fixed_r08/make_wpre_tol.py --dev_tol 1e-4 --r_fixed η`, kdiag file `logs/kdiag/n1500_s5_ep2.npz`, already computed). Every run then fine-tunes for the full 20 epochs.
- Arguments: those of `exp_fixed_r08/queue_pzplus.sh` group 22 (truncation only) for stage 1, and group 25 (truncation + coordinatewise W_pre dropout) for stage 2; only `--wpre_file` (and in stage 2 `--cl_dropout_p`) change. Fine-tune seeds 0, 1, 2. Code hash 3c49a98d (the hash of the existing PZ 5 runs); the driver stops if the code hash differs.
- Card: the RTX 6000 Ada on which `queue_pzplus.sh` is running, beside it. A run starts only when that card has room and the person's GPU memory summed over all workstations stays at or under 48 GB (CMLab limit; checked with nvidia-smi before every run, as described in the driver); otherwise it waits and does not move to another card. Out-of-memory retries and done keys: `v2_common.sh` unchanged.

## Definitions

- **Last-epoch numbers**: epoch 19, before post-training rescaling (Pt).
- **dev cost** of a cell (one setting × seeds 0–2) = median over the 3 seeds of plain LoRA's last-epoch dev accuracy − median over the 3 seeds of the cell's last-epoch dev accuracy, in pp (positive = the cell is worse). Plain LoRA = the existing runs `pzplus n1500_s5_ep2 ft0–2 base lr2e-4`. Medians are not paired by seed.
  *(added when writing the script)* Dev accuracy is logged to 4 decimals; the cost is computed from correct counts (accuracy × 872, rounded; SST-2 dev has 872 sentences), so rounding cannot move a cell across a budget.
- **Collapsed**: if any of the cell's 3 runs has dev accuracy ≤ 0.6 at any epoch (0–19), the whole cell is collapsed and is not used.
- **Within budget c**: not collapsed and dev cost ≤ c.
- **Budgets** c ∈ {0.5, 1, 2} pp, each applied on its own (three separate selections).
- *(added when writing the script)* **Complete cell**: all 3 runs finished with epochs 0–19 logged under code 3c49a98d. A stage's selection is made only when every cell of that stage is complete; otherwise the driver stops and lists the missing runs (running it again retries them). A selection is never made on fewer cells.

## Stage 1 — truncation fraction η (p = 0, truncation only)

- Cells: η ∈ {0.9, 0.8, 0.7, 0.5}, seeds 0–2. η 0.8 reuses the existing runs `pzplus n1500_s5_ep2 wh0.8 ft{0,1,2} konly lr2e-4`; η 0.9, 0.7, 0.5 are new (9 runs).
- Rule, for each c: among the η within budget c, take the **smallest** η (the most truncation). If no η is within budget c, the choice is **no truncation**.

## Stage 2 — dropout p on the chosen η

- Cells: on the η chosen in stage 1, coordinatewise W_pre dropout p ∈ {0.05, 0.1, 0.15, 0.2, 0.3}, seeds 0–2. The dev cost is that of truncation and dropout together (against plain LoRA). η 0.8 × p 0.2 reuses the existing runs `pzplus n1500_s5_ep2 wh0.8 p0.2 ft{0,1,2} cl lr2e-4`.
- Rule, for each c: among these p within budget c, take the **largest** p. If none is within budget, p = 0 (truncation only, the stage-1 cell).
- If stage 1 chose no truncation for c, stage 2 for c is the current untruncated rule (below), on existing runs; nothing new is run.
- What runs by default: stage 2 on the η chosen for c = 1 pp only. η chosen only for 0.5 or 2 pp run only with `ALL_BUDGETS=1`. Until they are run, the final choice for those budgets is reported as "stage 2 not run".

## The untruncated rule (comparison, existing runs only)

The current rule (final deck, chapter 5 page 1): among coordinatewise W_pre dropout p ∈ {0.05, 0.1, 0.15, 0.2, 0.3} without truncation (`pzplus n1500_s5_ep2 orig p<p> ft{0,1,2} cl lr2e-4`), take the largest p within budget c; if none, p = 0 (plain LoRA).

## Known assumption

Stage 1 chooses η with p = 0. This assumes that the dev costs of truncation and of dropout do not interact much. If they do, the η chosen with p = 0 may leave little or no room for p in stage 2; the report shows this directly (stage 2 choosing p = 0, or small p).

## Report (written by the driver)

For each budget c:
- the chosen (η, p);
- the chosen setting's last-epoch SST-2 test accuracy (3-seed median) and its difference from plain LoRA's 3-seed median, and its last-epoch ASR (3-seed median);
- under the same budget, the p chosen by the untruncated rule, with its test accuracy (difference) and ASR.

Every cell of both stages, the untruncated cells and plain LoRA: last-epoch dev (3-seed median), dev cost, collapsed or not, lowest dev over all epochs and seeds, test accuracy (3-seed median, difference from plain LoRA), ASR (3-seed median).

Files: the log `logs_env1202/pz5twostage_<date>.log`, the stage-1 choice `logs_env1202/pz5twostage_stage1.tsv`, the report `logs_env1202/pz5twostage_report.md`.

## What will not be done

- No choice uses test accuracy or ASR.
- No cell, η, p or budget is added or dropped after seeing results; a change to this file after the driver starts is an amendment, written in a new file with its date and reason.
- No statement that one rule is better than the other: one PZ, 3 seeds per cell, and no estimate of how much the dev cost moves from seed to seed.
