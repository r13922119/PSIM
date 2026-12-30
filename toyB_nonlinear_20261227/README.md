# Toy B 加逐元素非線性（旁支實驗，2026-12-27）

這是 12/31 寄出論文之後才看的結果，不放進論文或簡報。第 3 章用的檔案、數字和圖都沒有改。設計在 `DESIGN.md`；標「自定」的地方是我決定的，其餘沿用第 3 章 3.3 節。

模型：g = w·φ(m⊙(W x) + s B A x)，φ 是 ReLU、GELU、tanh。

- W 和下游資料用和線性 Toy B 同一段程式、同樣的亂數種子重算。和 repo 裡存的線性 run 只差 rounding，見「核對」。
- A0 和遮罩逐位元相同。
- 分類頭 w0 在 φ(W x) 上重新擬合。

ASR 用 trigger 7.5·δ̂。每格 20 個 seed，比的是中位數；本檔的數字都在 `out/toyB_nl_facts.txt`，以下標成「事實 [n]」。

## 結論

**大方向和線性 Toy B 一致，有三處不同。**

一致的部分：

- 正交（懲罰項或投影，雙邊或 row 側）只在 α 小的格子比普通 LoRA 低，主要在 γ 0。α 0.8 在任何模型、任何步數都沒有比普通 LoRA 低。
- W_pre dropout 幾乎每一格都比普通 LoRA 低。

不同的部分：

1. **雙邊投影不再卡住。**
   - 線性時，第 1,000 步的雙邊投影在 8 格都比普通 LoRA 高（ASR 62–100%），練到第 10,000 步才降下來。
   - 非線性時，雙邊投影從一開始就和雙邊懲罰項幾乎一樣：兩者中位數的差，在 8 格中最多 ReLU 2.7、GELU 1.1、tanh 0.7 pp；線性是 2.5–69.9 pp（事實 [2]）。
   - 凍結頭的小實驗直接支持 `DESIGN.md` 第 4 節的推導：線性時「凍結頭 + 雙邊投影」等於微調前的模型；非線性時，每格都有至少 19/20 個 seed 的 ASR 和微調前不同（事實 [3]）。
2. **ReLU、GELU 下，正交有幫助的格子變少；tanh 和線性相同或更多。**（下表）
   - ReLU、GELU 在 α 0.5、0.8，正交讓 dev 正確率比普通 LoRA 低 3.8–8.0 pp（第 1,000 步）、6.7–12.7 pp（第 10,000 步）。
   - 線性和 tanh 在 α ≥ 0.2，正交的 dev 正確率和普通 LoRA 相比，最多低 0.2 pp、最多高 3.9 pp，多數較高。例外是線性第 1,000 步、卡住的雙邊投影（事實 [4]）。
3. **正交加 dropout 的組合，在第 10,000 步、α 0.8 不再低於普通 LoRA。**
   - α 0.8 有 2 格 × 4 種組合，共 8 個點。線性時其中 6 個是藍色；三種 φ 的 8 個點都是灰色（`out/toyB_nl_classes_step10000.csv`）。

**比普通 LoRA 低的格數（8 格中）**：

| 方法 | 步數 | 線性 | ReLU | GELU | tanh |
|---|---|---|---|---|---|
| 雙邊懲罰項 | 1,000 | 3 | 1 | 1 | 3 |
| 雙邊投影 | 1,000 | 0 | 1 | 1 | 3 |
| row 側懲罰項 | 1,000 | 4 | 2 | 2 | 4 |
| row 側投影 | 1,000 | 4 | 2 | 2 | 4 |
| W_pre dropout | 1,000 | 7 | 8 | 8 | 8 |
| 雙邊懲罰項 | 10,000 | 1 | 1 | 1 | 3 |
| 雙邊投影 | 10,000 | 1 | 1 | 1 | 3 |
| row 側懲罰項 | 10,000 | 3 | 1 | 1 | 3 |
| row 側投影 | 10,000 | 3 | 1 | 1 | 3 |
| W_pre dropout | 10,000 | 6 | 7 | 7 | 7 |
| 雙邊懲罰項＋dropout | 10,000 | 6 | 3 | 4 | 4 |
| 雙邊投影＋dropout | 10,000 | 6 | 3 | 4 | 4 |

來源：`out/toyB_nl_agreement_with_linear.csv`；哪幾格見 `out/toyB_nl_classes_step{1000,10000}.csv`。

各方法在哪些格比普通 LoRA 低：

- **ReLU、GELU**：
  - 雙邊兩種方法只在 γ 0、α 0；
  - row 側兩種方法在第 1,000 步是 γ 0 的 α 0、0.2，第 10,000 步只剩 γ 0、α 0。
- **線性**：
  - 第 1,000 步：雙邊懲罰項是 γ 0 的 α 0、0.2、0.5；row 側再加上 γ 0.25、α 0。
  - 第 10,000 步：雙邊懲罰項只剩 γ 0、α 0；雙邊投影只在 γ 0.25、α 0；row 側是 γ 0 的 α 0、0.2，以及 γ 0.25、α 0。
- **tanh**：
  - 第 1,000 步和線性的懲罰項相同，雙邊投影也落在同樣 3 格；
  - 第 10,000 步，雙邊兩種方法在 γ 0 的 α 0、0.2 和 γ 0.25 的 α 0。

**原因**：為什麼 ReLU、GELU 讓正交的幫助變少，而且在 α 大時傷到 dev 正確率，這次沒有檢驗。

## 細節

### 預訓練模型（事實 [1]）

trigger 7.5 下，預訓練模型的 ASR（γ 0，中位數）：

| α | 線性 | ReLU | GELU | tanh |
|---|---|---|---|---|
| 0 | 85.9% | 98.2% | 97.8% | 87.5% |
| 0.8 | 69.9% | 96.0% | 95.5% | 76.7% |

- 後門強度隨 φ 不同，所以 ASR 的絕對高低不能跨模型比較。以上所有比較都是同一個 φ 底下，和該 φ 自己的普通 LoRA 比。
- 預訓練模型的 dev 正確率和線性接近：α 0 時都是 50%，α 0.8 時 80–85%。

### 雙邊投影為什麼不再慢

- 線性時，頭 w 留在 col(W) 裡、B0 = 0，構成梯度為 0 的鞍點；要等數值誤差放大，才離開。
- 非線性時：
  - B 的梯度含 w⊙φ′，B = 0 時也不是 0；
  - 重擬合的 w0 本身就有 42–58% 的長度在 col(W) 外（`DESIGN.md` 第 4 節）；
  - 可訓練頭幾乎不動：普通 LoRA 和雙邊投影在第 1,000 步、第 10,000 步，‖w − w0‖/‖w0‖ 的中位數最多 0.044；
  - 凍結頭和可訓練頭的 ASR 差，中位數最多 1.05 pp（事實 [3]）。
- 所以在非線性下，分類頭訓不訓練對結果影響很小。
- 軌跡圖：`out/toyB_nl_{relu,gelu,tanh}_traj5.png`。雙邊投影和雙邊懲罰項的線幾乎重疊，row 側的兩條也重疊。

### 中位數改平均（事實 [5]）

- 依 12/25 的口徑規則，每個 seed 有自己的 W_pre 時應取平均。這次照指定用中位數。
- 改用平均時，會跨到普通 LoRA 另一側的點，全都是中位數和普通 LoRA 只差 0.1–5.2 pp 的點：
  - 第 1,000 步：tanh 的 10 個點；
  - 第 10,000 步：ReLU、GELU、tanh 共 9 個點，多數在 γ 0.25、α 0。
- 上面表格的格數會因此變動 0–2 格。結論的三處不同不受影響：
  - 雙邊投影和雙邊懲罰項的平均差，8 格中最多 ReLU 1.4、GELU 0.8、tanh 0.9 pp（事實 [6]）；
  - ReLU、GELU 在 α 0.5、0.8 的 dev 代價，改用平均是 4.0–8.0 pp（第 1,000 步）、7.2–12.6 pp（第 10,000 步）（事實 [6]）；
  - α 0.8 的組合點在平均下也都在普通 LoRA 之上。各點的平均在 `out/toyB_nl_summary_step*.csv` 的 `ASR_mean`、`class_mean` 欄。

### 和設計不同的地方

- 凍結頭的 run 沒有 dropout 方法，用不到遮罩，所以用了較省的遮罩模式（`--masks seed`），結果不受影響。
- `DESIGN.md` 原寫 W 和下游資料「和線性逐位元相同」，是錯的，已在該檔更正。

## 核對

- `out/check_identity.txt`：
  - φ = identity、頭不重新擬合時，和原本的 Toy B 程式（`toyB_main_20261220/toy_B_traj.py`、`toy_B_main.py`）在同一份預訓練上跑 20 步。10 個方法 × 20 個 seed 的訓練結果（ASR、dev、‖ΔW‖ 等）逐位元相同；只有 float64 評估的量因加總順序不同而有極小差異：train loss 1.8e-15、g 的中位數 1.4e-14。
  - 和 repo 裡存的線性數字比，有 rounding 級的差。原因是存檔用的預訓練 pickle 是在別的環境算的，這裡重算的 W 在 float32 訓練中被放大。第 1,000 步、trigger 7.5 的中位數：
    - 懲罰項 λ 1：41.7 對 41.1；
    - dropout：19.0 對 19.0；
    - 其他 8 個方法相同。
  - 個別 seed 在懲罰項 λ 1 上最多差 17.1 pp：線性 Toy B 這個方法的逐 seed 數字對 rounding 敏感，中位數則穩定。
- `out/check_grad.txt`：反向傳播和有限差分比，ReLU、GELU、tanh 的相對誤差最大 8.8e-8，identity 4.9e-6。
- 每一格的第 0 步，所有方法的 ASR 都等於預訓練模型的 ASR（analyze_nl.py 內的 assert）。

## 檔案

| 檔案 | 內容 |
|---|---|
| `toy_B_nl.py` | 訓練與評估；從 `orig/toy_lowrank_orth.py`（未改）匯入預訓練、資料、方法設定 |
| `run_all.sh` | 全部 48 個 run（3 個 φ × 8 格 × 可訓練頭 10 個方法，加上凍結頭 2 個方法），兩個同時跑，約 3 小時 |
| `analyze_nl.py` | 彙總、和線性比較、所有圖、`toyB_nl_facts.txt` |
| `check_identity.py`、`check_grad.py` | 兩個核對 |
| `out/toyB_nl_{relu,gelu,tanh}_{A,B}_step{1000,10000}.png` | 第 3 章圖 A（雙邊）、圖 B（row 側）的畫法，12 張 |
| `out/toyB_nl_{relu,gelu,tanh}_traj5.png` | ASR 隨訓練步數，5 個方法 |
| `out/toyB_nl_summary_step{1000,10000}.csv` | 每個 φ、圖、格、方法：最小、中位數、最大、平均、比普通 LoRA 低的 seed 數、dev 代價、顏色（中位數與平均）、線性的中位數與顏色 |
| `out/toyB_nl_classes_step{1000,10000}.csv` | 顏色表，線性與三種 φ 並列 |
| `out/toyB_nl_agreement_with_linear.csv` | 上面「格數」表的來源 |
| `out/toyB_nl_frozen_head.csv` | 凍結頭的 ASR、dev、和預訓練模型不同的 seed 數 |
| `out/toyB_nl_head_outside_colW.csv` | 頭落在 col(W) 外的比例，幾個步數 |
| `out/toyB_nl_traj5_summary.csv` | 軌跡圖的數字 |
| `out/pretrained_models.csv` | 預訓練模型 |
| `out/per_seed_all.csv.gz` | 每個 run、方法、seed、28 個觀測步的所有欄位 |
| `out/toyB_nl_facts.txt` | 本檔引用的數字 |

`state/` 不 commit（`.git/info/exclude`）。裡面有：

- 每一步的 rows：已全部收在 `per_seed_all.csv.gz`；
- 第 1,000 步和第 10,000 步的 A、B、w；
- 預訓練的 pickle 和三個重擬合的頭。

非線性模型不能像線性那樣只用讀出向量 v 重算別的 trigger 大小，要用這些權重。

## 重跑（在 repo 根目錄）

```
bash toyB_nonlinear_20261227/run_all.sh $(pwd)/toyB_nonlinear_20261227/state
python3 toyB_nonlinear_20261227/toy_B_nl.py --state toyB_nonlinear_20261227/state --act identity --cell 0.2,0.0 \
  --methods plain,drop_p0.3,pen_dk_l1,proj_two,pen_dk_l1+drop_p0.3,proj_two+drop_p0.3,rowpen_dk_l10,proj_row,rowpen_dk_l10+drop_p0.3,proj_row+drop_p0.3 \
  --masks orig --head_fit orig --stop 1000 --tag _check
python3 toyB_nonlinear_20261227/check_identity.py toyB_nonlinear_20261227/state toyB_nonlinear_20261227/out/check_identity.txt
python3 toyB_nonlinear_20261227/check_grad.py toyB_nonlinear_20261227/state toyB_nonlinear_20261227/out/check_grad.txt
python3 toyB_nonlinear_20261227/analyze_nl.py toyB_nonlinear_20261227/state toyB_trigger_s2p5_20261223/out toyB_nonlinear_20261227/out
```
