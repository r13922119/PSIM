# Toy B 主圖與診斷（2026-12-20 至 12-21）

設定：低秩（rank W = 25）、梯度下降、可訓練分類頭；α ∈ {0, 0.2, 0.5, 0.8} × γ ∈ {0, 0.25}，每格 20 個 seed（每個 seed 是一個預訓練模型、它的資料和 A0，所有方法共用）。ASR 是玩具 B 的 `asr_std`：正面句加上 trigger 後 g − τ ≤ 0 的比例（玩具沒有 Pt、也沒有 last5）。

依賴：`toy_B_traj.py` 與 `orig/toy_lowrank_orth.py` 和 `toyB_traj_final_20261212/` 的同名檔逐 bit 相同（sha256 前 16 位 2cd72b3bab5f1c2b、2065070592ffff69），附上是為了讓本資料夾能單獨執行。`toyB_a0/` 的 run 用 `toyB_alpha0_20261213/toy_B_a0.py` 產生。

## 方法

- 圖 A（雙邊）：正交懲罰項 λ 1（d/k）、雙邊精確投影。
- 圖 B（row(W) 側）：只留 A 那一項的懲罰項 λ 10（d/k）、row(W) 側精確投影。
- W_pre dropout p 0.3；「X＋dropout」與單獨的 dropout 用同一個 mask 串流（同 seed、同步數同一個 mask）。
- row 側懲罰項的 λ 只用 train/dev 選，不讀 ASR：規則寫在 `select_rowpen.py` 開頭，結果在 `out_main_select_rowpen.txt`（選到 rowpen_dk_l10）。

## 程式

| 檔案 | 用途 |
|---|---|
| `toy_B_main.py` | 主圖的訓練：row 側懲罰項、「X＋dropout」、依原本整批的形狀抽 mask 以保持配對；用法寫在檔案開頭 |
| `select_rowpen.py` | 用 dev 選 row 側懲罰項的 λ |
| `fig_main.py` | 主圖（範圍線＋中位數，紅／藍／灰）、每格分類表、逐 seed 表；參數 `CACHE OUT 步數 檔名尾碼 橫軸上限` |
| `toy_B_w.py`、`check_w_rerun.py`、`w_head_analysis.py` | 重跑普通 LoRA、雙邊投影、row 側投影並存每個觀測步的頭 w；核對和舊 run 逐列相同；‖P⊥w‖/‖w‖ 與 ASR |
| `toy_B_wab.py`、`check_wab_rerun.py`、`pen_dw_analysis.py` | 重跑雙邊懲罰項與雙邊投影並存每個觀測步的 A、B、w；核對；ΔW 在 col(W)、row(W) 的比例、懲罰項的值 |
| `pen_grad_tug.py` | 用存下的 A、B、w 算 loss 與懲罰項對 B 的梯度（不重跑訓練） |

重畫：

```
python3 fig_main.py CACHE out_main 1000 ""                 # 主圖，第 1,000 步（橫軸上限自動取到 100）
python3 fig_main.py CACHE out_main 10000 _step10000 100    # 附錄，第 10,000 步，橫軸與主圖同為 0–100
```

CACHE 底下要有 `toyB_traj/`（12-13 的 run）、`toyB_a0/`、`toyB_main/`（含 `rowpen_choice.txt`）、`toyB_main_s2/`，合計約 580 MB；`out_w/` 的分析另讀 `toyB_w/`、`toyB_wab/`（約 80 MB，存每步的 A、B、w）。這些原始 run 都沒有放進 repo，可用上面的程式重跑；`pretrain_low_seeds20.pkl` 不存在時會自動產生。

## 結果

| 檔案 | 內容 |
|---|---|
| `out_main/toyB_main_A.png`、`toyB_main_B.png` | 主圖，第 1,000 步 |
| `out_main/toyB_main_A_step10000.png`、`toyB_main_B_step10000.png` | 附錄，第 10,000 步，橫軸與主圖相同 |
| `out_main/toyB_main_classes_step{1000,10000}.csv` | 每格紅／藍／灰分類（紅＝該小圖中位數最低且低於普通 LoRA；藍＝其餘中位數低於普通 LoRA；灰＝其他） |
| `out_main/toyB_main_summary_step{1000,10000}.csv` | 每格最小、中位數、最大、普通 LoRA 中位數、比普通 LoRA 低的 seed 數 |
| `out_main/toyB_main_per_seed_step{1000,10000}.csv` | 逐 seed ASR 與減普通 LoRA |
| `out_w/w_outside_colW_*` | 頭 w 在 col(W_pre) 外的比例與 ASR（普通 LoRA、雙邊投影、row 側投影） |
| `out_w/pen_vs_proj_two_*` | 雙邊懲罰項與雙邊投影：ΔW 的位置、頭、ASR、懲罰項的值 |
| `out_w/pen_grad_tug*` | 雙邊懲罰項：loss 與懲罰項對 B 的梯度 |
