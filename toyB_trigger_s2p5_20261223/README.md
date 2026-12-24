# Toy B（單層正交實驗），trigger 大小 7.5（2026-12-23）

評估用的 trigger 從 δ = 3·δ̂ 改成 7.5·δ̂（原本的 2.5 倍），所有格子、秩、優化器、分類頭、步數都一樣。預訓練（用 3·δ̂ 毒化）與微調都沒有改，α、γ 的定義不變。舊結果與投影片都沒有動。

## 怎麼算的

- **不重新訓練，改用存下的讀出向量 v 重新評估**（`reeval.py`）。這是線性模型，g(x) = v·x，加 trigger 後是 v·(x + δ)，所以任何 trigger 大小的 ASR 都由 v 和測試資料決定。舊 run 在 28 個觀測步、每個方法、每個 seed 都存了 v（float64，就是原評估用的那個），測試資料依原公式重新產生。
- **核對一**：用 v 重算 trigger 3 的 ASR，和存下的 asr_std 比，473,760 列全部相同（最大差 0），沒有任何一句判定不同。
- **核對二**（`proof_retrain.py`，`out/proof_retrain_check.txt`）：低秩、梯度下降、α 0.2、γ 0、可訓練頭這一格從頭重訓 10,000 步。8,400 列 × 26 個原欄位和舊 run 完全相同；直接用重訓的權重算 trigger 7.5 的 ASR，和用舊 run 的 v 重算的結果最大差 1.1e-16，沒有任何一句判定不同。
- **α 0 補訓練**（`toy_B_fill.py`、`run_fill.sh`）：低秩的 col(W) 側投影（2 個 γ × 2 種優化器 × 2 種分類頭）、低秩凍結分類頭的雙邊投影（2 個 γ × 2 種優化器）、滿秩凍結分類頭的三種投影（2 個 γ × 2 種優化器）。這些方法沒有 dropout，用不到遮罩。這些 run 也直接用權重算 trigger 7.5 的 ASR，和用 v 重算的完全相同。

## 圖（都在 `out/`）

| 檔案 | 對應投影片 | 設定 |
|---|---|---|
| `toyB_trig_A_step1000.png`、`toyB_trig_A_step10000.png` | 第 3 章 17、18 頁（圖 A 雙邊） | 低秩、梯度下降、可訓練頭；懲罰項 λ 1（d/k）、雙邊投影、W_pre dropout p 0.3 與兩個組合；8 格 × 6 列 × 20 個 seed |
| `toyB_trig_B_step1000.png`、`toyB_trig_B_step10000.png` | 附錄 8 頁（圖 B row(W) 側） | 同上；row(W) 側懲罰項 λ 10（d/k）、row(W) 側投影 |
| `toyB_trig_traj5.png` | 附錄 9 頁（練到一萬步） | 普通 LoRA、雙邊懲罰項（λ 1）、雙邊投影、row(W) 側懲罰項（λ 10）、row(W) 側投影；28 個觀測步；中位數加最小到最大 |
| `toyB_trig_C_step1000.png`、`toyB_trig_C_step10000.png` | 附錄 10 頁（col(W) 側投影） | 低秩、梯度下降、可訓練頭；普通 LoRA 與 col(W) 側投影 |
| `toyB_trig_w_outside_colW_vs_ASR.png` | 第 3 章 19 頁（投影為什麼慢） | 只換 ASR 實線；頭 w 在 col(W_pre) 外的比例和 trigger 無關，沒有變 |

圖的畫法和舊版相同（範圍線加中位數點；紅＝該小圖中位數最低且低於普通 LoRA，藍＝其餘低於普通 LoRA，灰＝其他）；標題沒有寫 trigger 大小。

## 表（都在 `out/`）

- `toyB_trig_median_table.csv`：所有圖的中位數總表（步數、α、γ、方法、中位數、最小、最大、普通 LoRA 中位數、顏色，以及舊 trigger 3 的中位數）。
- `toyB_trig_summary_step{1000,10000}.csv`、`toyB_trig_classes_step{1000,10000}.csv`、`toyB_trig_per_seed_step{1000,10000}.csv`：圖 A、B、C。
- `toyB_trig_traj5_summary.csv`、`toyB_trig_traj5_per_seed.csv`：附錄 9 頁。
- `toyB_trig_w_outside_colW_medians.csv`、`toyB_trig_w_outside_colW_per_seed.csv`：19 頁。
- `toyB_trig_counts.txt`、`toyB_trig_fullrank_points_step1000.csv`、`toyB_trig_frozen_head_check.csv`：滿秩對照的計數、凍結分類頭的核對。
- `per_seed_all.csv.gz`：每個 run、方法、seed、28 步的 trigger 3 與 7.5 的 ASR（473,760 列）。

## 重跑

```
python3 reeval.py SRC_ROOT MIRROR out/per_seed_all.csv.gz toyB_traj toyB_a0 toyB_main toyB_main_s2 toyB_w fill
python3 fig_trigger.py MIRROR out 1000 _step1000 100
python3 fig_trigger.py MIRROR out 10000 _step10000 100
python3 traj5.py out/per_seed_all.csv.gz out
python3 w_head_trigger.py MIRROR out
python3 counts.py out/per_seed_all.csv.gz out
python3 median_table.py out out/per_seed_all.csv.gz
```

SRC_ROOT 是舊 run 的資料夾（含每步的 v，約 650 MB，不在 repo）。沒有 v 時，用 `toy_B_traj.py`、`toy_B_main.py`、`toy_B_fill.py` 重訓會得到相同的 v（核對二）。
