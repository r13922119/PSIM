# 玩具 B 完整訓練軌跡（0 → 10,000 步，2026-12-13，沙盒，conversation-only）

設計和 2026-12-12 的延長版相同，只把評估點從 3 個增加到 28 個，並從第 0 步開始。程式來源：Project 文件 `claude/cpu_toys_and_recount_20261128-20261130_closure_note.md` 第 8 節的 `toy_lowrank_orth.py`、`analyze_B.py`，原文在 `orig/`，sha256 開頭與 closure note 第 7 節相同（`2065070592ffff69`、`41bd8d1b38378f97`）。沒有改 Project 文件，也沒有改 repo。

## 和原程式的差別（只有這些）

1. 步數 10,000；在 28 個步數用原本的評估（dropout 關閉、float64、不耗用亂數）：0、1、2、5、10、20、30、50、75、100、150、200、300、400、500、650、800、1,000、1,250、1,500、2,000、2,500、3,000、4,000、5,000、6,500、8,000、10,000。第 0 步在任何更新之前。
2. 每列加 `step`、`v_norm`（有效讀出向量 v = wᵀ(W + s·B·A) 的長度），合併時再加 `cos_v_0`、`cos_v_1k`、`cos_v_10k`（v(t) 和同一 seed、同一方法在第 0、1,000、10,000 步的 v 的 cosine）。
3. 一個程序跑一格（秩 × 優化器 × α × γ × 分類頭）。同一格所有 seed 和方法仍在同一個 batch，共用同一條 mask 亂數流 `default_rng(4242)`。每 1,000 步存完整訓練狀態，可以斷點續跑，續跑與不中斷的結果逐位元相同。
4. 兩個核心，一次兩格。順序：48 格先到第 1,000 步並做檢查 → 低秩、分類頭可訓練 → 低秩、分類頭凍結 → 滿秩。

## 正確性檢查

- 第 0 步：48 格裡，同一 seed 的所有方法 ASR、dev 正確率、train loss、‖v‖ 完全相同，‖s·B·A‖_F 都是 0。
- 第 1,000 步：用原封不動的 `orig/analyze_B.py` 彙整，CHECKS、DIGEST、DOMINANCE 三段 64 行和 closure note 的 `summary_B.txt` 逐行相同。參照段落是從 closure note 手抄到 `ref/` 的。
- 第 1,000、3,000、10,000 步的每一列，和 2026-12-12 延長版的對應列逐字相同（共同欄位）。

## 重跑（numpy 2.x、pandas、matplotlib；只用 CPU）

```
python3 run_cells.py --state STATE --group all --stop 1000 --jobs N
python3 check_step0.py STATE
python3 check_step1000.py STATE out/check_step1000
python3 run_cells.py --state STATE --group low_train  --stop 10000 --jobs N
python3 run_cells.py --state STATE --group low_frozen --stop 10000 --jobs N
python3 run_cells.py --state STATE --group full       --stop 10000 --jobs N
python3 analyze_traj.py STATE out
python3 summary_tables.py out > out/summary_tables.md
python3 facts_traj.py out > out/facts_traj.txt
python3 build_summary.py out
```
`STATE` 是放檢查點和每步 v 的資料夾（約 400 MB），不必進 repo。`N` 是同時跑的格數，可以設成機器的核心數。兩核心時全程約 4.3 小時。圖的文字用 Noto Sans CJK TC。

## 檔案

| 檔案 | 內容 |
|---|---|
| `toy_B_traj.py`、`run_cells.py` | 訓練與評估、依組平行排程 |
| `check_step0.py`、`check_step1000.py` | 兩個正確性檢查 |
| `analyze_traj.py`、`summary_tables.py` | 合併、彙整、圖、表；摘要用的窄角落表 |
| `out/toyB_traj_per_seed.csv.gz` | 每個 seed、每個步數一列 |
| `out/toyB_traj_summary.csv` | 每格 × 方法 × 步數 × 指標：20 個 seed 的 mean、sd、median、q25、q75、min、max；ASR 另有 `mean_diff_vs_plain` |
| `out/table_ASR_key_steps.csv` | 第 0、100、500、1,000、3,000、10,000 步的平均 ASR 和方法平均 − 普通 LoRA 平均 |
| `out/figs/rep/` | 代表方法；縱軸在同一優化器的 4 張圖之間共用；`_symlog` 是 0 → 10,000，`_early` 是 0 → 1,000（ASR、train loss） |
| `out/figs/rep_shared_all/` | 代表方法的 ASR、dev 正確率，縱軸由 8 張圖共用 |
| `out/figs/all_methods/` | 全部方法的 ASR、train loss，縱軸在同一優化器的 4 張圖之間共用 |
| `facts_traj.py` → `out/facts_traj.txt` | 摘要引用的數字（換邊的格子、早期軌跡、收斂、cos、‖sBA‖_F 極端值） |
| `summary_template.md`、`summary_body.md`、`build_summary.py` | 摘要的文字與組裝程式（表格由 csv 產生） |
| `out/summary_toyB_traj.md` | 摘要 |

代表方法：普通 LoRA、懲罰項 λ 10（d/k）、懲罰項 λ 10（無 d/k；只有低秩）、三種精確投影、W_pre dropout p 0.2。
