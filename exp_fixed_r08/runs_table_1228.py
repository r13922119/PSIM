#!/usr/bin/env python3
"""exp_fixed_r08/runs_table_1228.py (2026-12-28): one row per fine-tuning run, read from the RAW training logs.

  cd <PSIM folder>
  python exp_fixed_r08/runs_table_1228.py --out results_1228/runs_all.csv                 # every raw log in logs/ and logs_env1202/
  python exp_fixed_r08/runs_table_1228.py --out x.csv logs_env1202/q1228A_*.log           # only these logs

Why: the raw logs are no longer committed (one passed GitHub's 100 MB limit), and the parsed logs keep only epochs 0, 1, 2, best and
last, so "collapsed = some epoch's SST-2 dev accuracy <= 0.6" cannot be checked from them. This table keeps, per run attempt that
reached epoch 19, what the deck's statistics need, plus the lines that confirm which mechanisms were switched on.
Parsing is the same as the analysis notebook's: the "===== title | GPU=... | code=... | git=... | attempt=... | args =====" header,
the [EPOCH] lines (dev, test clean accuracy, ASR before Pt) and the "[Mechanism 3, last epoch]" line (test accuracy and ASR after Pt).
Columns: file, title, code, gpu, attempt, args, pz (PZ0-PZ9 from --pz_path via the two choice files), seed, n_epochs, dev, acc, asr
(epoch 19, before Pt), pt_acc, pt_asr (epoch 19, after Pt), mindev, mindev_epoch, collapsed (mindev <= 0.6), dev_by_epoch
(20 values, ';'-separated), the SUMMARY fields last_test_acc, last_ASR, last_pt_test_acc, last_pt_ASR, best_epoch, duration_min, name,
and the confirmation lines: hooked (W_pre dropout hooks), cl_svd_dirs ("min max" directions per module), trproj (1 if the projection
start line is there), tr_k (k of the orthogonal penalty / projection), lora_dropout (the [LoRA] line, new in 12/28; empty in older logs).
Every attempt that reached epoch 19 is a row (no deduplication here; the report takes the latest one per title).
"""
import argparse, csv, glob, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="*")
ap.add_argument("--out", required=True)
ap.add_argument("--choices", default="logs/wpre/choice_fixed_r0.8.tsv,logs/wpre/choice_fixed_r0.8_new.tsv")
a = ap.parse_args()

HDR = re.compile(r"^=+ (.+?) \| GPU=(\S+) \| code=(\S+) \| git=(\S+) \| (?:attempt=(\d+) \| )?(.*?) =+$")
EP = re.compile(r"\[EPOCH\] epoch=(\d+) dev=([\d.]+) test clean accuracy=([\d.]+) ASR=([\d.]+)")
PT = re.compile(r"\[Mechanism 3, last epoch\].*test clean accuracy=([\d.]+) ASR=([\d.]+)")
SUM = re.compile(r"^SUMMARY \|")
HOOK = re.compile(r"Hooked (\d+) base_layer modules with dropout")
CLSVD = re.compile(r"\[Cl svd\] .*directions per module: min (\d+) max (\d+)")
TRPROJ = re.compile(r"^\[TRPROJ\] start:")
TRK = re.compile(r"Computed truncated SVD \(k=([^)]*)\)")
LD = re.compile(r"^\[LoRA\] lora_dropout = ([\d.eE+-]+)")
KEEP = ("last_test_acc", "last_ASR", "last_pt_test_acc", "last_pt_ASR", "best_epoch", "duration_min")

# PZ label from the checkpoint path, via the panel's own choice files (PZ 0-4, then 5-9)
PZOF = {}
i = 0
for ch in a.choices.split(","):
    for r in [l.rstrip("\n").split("\t") for l in open(ch)][1:]:
        if r and not r[0].startswith("clean"):
            PZOF[r[3]] = f"PZ{i}"; i += 1


def pz_of(args):
    m = re.search(r"--pz_path (\S+)", args)
    return PZOF.get(m.group(1), m.group(1)) if m else ""


files = a.logs or sorted(glob.glob("logs/*.log") + glob.glob("logs_env1202/*.log"))
files = [f for f in files if not f.endswith("_parsed.log")]
out = []
for f in files:
    cur = None
    def close():
        if cur and 19 in cur["ep"]:
            out.append(cur)
    for raw in open(f, errors="replace"):
        for line in raw.replace("\r", "\n").split("\n"):
            line = line.strip()
            m = HDR.match(line)
            if m:
                close()
                cur = dict(file=f, title=m[1], gpu=m[2], code=m[3], attempt=int(m[5] or 1), args=m[6], ep={}, pt=None, summ={},
                           hooked="", cl_svd_dirs="", trproj=0, tr_k="", lora_dropout="")
                continue
            if cur is None:
                continue
            if (m := EP.search(line)):
                cur["ep"][int(m[1])] = (float(m[2]), float(m[3]), float(m[4])); continue
            if (m := PT.search(line)):
                cur["pt"] = (float(m[1]), float(m[2])); continue
            if SUM.match(line):
                cur["summ"] = dict(p.strip().split("=", 1) if "=" in p else ("name", p.strip()) for p in line.split("|")[1:]); continue
            if (m := HOOK.search(line)):
                cur["hooked"] = m[1]; continue
            if (m := CLSVD.search(line)):
                cur["cl_svd_dirs"] = f"{m[1]} {m[2]}"; continue
            if TRPROJ.match(line):
                cur["trproj"] = 1; continue
            if (m := TRK.search(line)):
                cur["tr_k"] = m[1]; continue
            if (m := LD.match(line)):
                cur["lora_dropout"] = m[1]; continue
    close()

rows = []
for r in out:
    devs = [r["ep"][e][0] for e in sorted(r["ep"])]
    mi = min(range(len(devs)), key=lambda j: devs[j])
    sd = re.search(r"--seed (\d+)", r["args"])
    row = dict(file=r["file"], title=r["title"], code=r["code"], gpu=r["gpu"], attempt=r["attempt"], args=r["args"], pz=pz_of(r["args"]),
               seed=int(sd[1]) if sd else "", n_epochs=len(r["ep"]), dev=r["ep"][19][0], acc=r["ep"][19][1], asr=r["ep"][19][2],
               pt_acc=r["pt"][0] if r["pt"] else "", pt_asr=r["pt"][1] if r["pt"] else "", mindev=devs[mi], mindev_epoch=sorted(r["ep"])[mi],
               collapsed=int(devs[mi] <= 0.6), dev_by_epoch=";".join(f"{x:.4f}" for x in devs))
    row.update({k: r["summ"].get(k, "") for k in KEEP})
    row["name"] = r["summ"].get("name", "")
    row.update(hooked=r["hooked"], cl_svd_dirs=r["cl_svd_dirs"], trproj=r["trproj"], tr_k=r["tr_k"], lora_dropout=r["lora_dropout"])
    rows.append(row)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["file"]); w.writeheader(); w.writerows(rows)
print(f"runs_table_1228: {len(rows)} run attempts that reached epoch 19, from {len(files)} raw log(s) -> {a.out}")
