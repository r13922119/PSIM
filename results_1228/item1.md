# 第 1 項：PZ 5-9 的三項評估（不訓練）

## 1a 更新大小（logs/dw_size_1228/summary.txt）
```
dw_size_1228: rel48 = mean over 48 q/v modules of sigma_max(Delta W) / sigma_max(W), last epoch (19), before Pt
per PZ: median of seeds 0-2 (a PZ with fewer than 3 seeds is left out of the means and marked '-')
   plain (  W_pre) | PZ 0-9: 0.262 0.254 0.268 0.257 0.260 0.264 0.269 0.244 0.274 0.257 | mean PZ 0-4 0.260 [5]  PZ 5-9 0.262 [5]  PZ 0-9 0.261 [10]
   cl0.2 (  W_pre) | PZ 0-9: 0.223 0.232 0.232 0.210 0.243 0.220 0.219 0.240 0.228 0.232 | mean PZ 0-4 0.228 [5]  PZ 5-9 0.228 [5]  PZ 0-9 0.228 [10]
clsvd0.2 (  W_pre) | PZ 0-9: 0.232 0.233 0.255 0.213 0.251 0.231 0.236 0.219 0.259 0.235 | mean PZ 0-4 0.237 [5]  PZ 5-9 0.236 [5]  PZ 0-9 0.236 [10]
 plain@K (W_pre,K) | PZ 0-9: 0.328 0.319 0.333 0.322 0.325 0.329 0.341 0.308 0.345 0.322 | mean PZ 0-4 0.325 [5]  PZ 5-9 0.329 [5]  PZ 0-9 0.327 [10]
       K (W_pre,K) | PZ 0-9: 0.369 0.347 0.371 0.355 0.365 0.372 0.375 0.351 0.370 0.356 | mean PZ 0-4 0.361 [5]  PZ 5-9 0.365 [5]  PZ 0-9 0.363 [10]
  K+proj (W_pre,K) | PZ 0-9: 0.340 0.323 0.364 0.340 0.352 0.329 0.370 0.339 0.354 0.348 | mean PZ 0-4 0.344 [5]  PZ 5-9 0.348 [5]  PZ 0-9 0.346 [10]
   K+pen (W_pre,K) | PZ 0-9: 0.191 0.187 0.200 0.194 0.202 0.196 0.191 0.194 0.198 0.193 | mean PZ 0-4 0.195 [5]  PZ 5-9 0.194 [5]  PZ 0-9 0.195 [10]

check against the deck (PZ 0-4):
     plain: mean 0.260 vs deck 0.260  ok
     cl0.2: mean 0.228 vs deck 0.228  ok
  clsvd0.2: mean 0.237 vs deck 0.237  ok
   plain@K: PZ 0-4 0.328 0.319 0.333 0.322 0.325 vs deck 0.328 0.319 0.333 0.322 0.325  ok
         K: PZ 0-4 0.369 0.347 0.371 0.355 0.365 vs deck 0.369 0.347 0.371 0.355 0.365  ok
    K+proj: PZ 0-4 0.340 0.323 0.364 0.340 0.352 vs deck 0.340 0.323 0.364 0.340 0.352  ok
     K+pen: PZ 0-4 0.191 0.187 0.200 0.194 0.202 vs deck 0.191 0.187 0.200 0.194 0.202  ok
obs check: 127 runs also have obs_r08 mean_rel at epoch 19; largest |ours - obs| = 7.40e-02
```

## 1c 滿秩檢查（logs/wpre/fullrank_qv_pz59.out）
```
n1500_s5_ep2: full rank out of 48 — rank_old 48, rank_eps64 48, rank_eps32 15; min sigma_min = 8.506e-06; min sigma_min/sigma_max = 2.619e-06
n1500_s6_ep2: full rank out of 48 — rank_old 48, rank_eps64 48, rank_eps32 9; min sigma_min = 4.359e-06; min sigma_min/sigma_max = 9.538e-07
n1500_s7_ep2: full rank out of 48 — rank_old 48, rank_eps64 48, rank_eps32 11; min sigma_min = 9.477e-06; min sigma_min/sigma_max = 1.571e-06
n1500_s8_ep2: full rank out of 48 — rank_old 48, rank_eps64 48, rank_eps32 11; min sigma_min = 9.950e-06; min sigma_min/sigma_max = 2.900e-06
n1500_s9_ep2: full rank out of 48 — rank_old 48, rank_eps64 48, rank_eps32 11; min sigma_min = 1.319e-05; min sigma_min/sigma_max = 1.780e-06
all 240: full rank — rank_old 240, rank_eps64 240, rank_eps32 57; min sigma_min = 4.359e-06; min sigma_min/sigma_max = 9.538e-07; wrote logs/wpre/fullrank_qv_pz59.tsv
```

## 1c 微調前截斷後的 SST-2 dev 正確率（logs/wpre/predev_trunc_pz59.txt）
```
SST-2 dev accuracy before fine-tuning (%), 872 sentences: untruncated | whitened SVD eta 0.8 | plain SVD eta 0.8
PZ0 n1500_s0_ep2: 83.1 | 79.2 | 58.8
PZ1 n1500_s1_ep2: 87.5 | 75.0 | 58.6
PZ2 n1500_s2_ep2: 82.5 | 75.0 | 57.5
PZ3 n1500_s3_ep2: 87.6 | 80.8 | 65.8
PZ4 n1500_s4_ep2: 81.9 | 67.8 | 51.9
PZ5 n1500_s5_ep2: 75.1 | 62.8 | 55.7
PZ6 n1500_s6_ep2: 84.1 | 77.5 | 63.9
PZ7 n1500_s7_ep2: 86.5 | 84.2 | 79.4
PZ8 n1500_s8_ep2: 83.6 | 75.8 | 57.9
PZ9 n1500_s9_ep2: 82.2 | 76.4 | 53.1
PZ 0-4 (5 PZ) range: untruncated 81.9-87.6, whitened 67.8-80.8, plain SVD 51.9-65.8; whitened above plain SVD in 5/5
PZ 5-9 (5 PZ) range: untruncated 75.1-86.5, whitened 62.8-84.2, plain SVD 53.1-79.4; whitened above plain SVD in 5/5
PZ 0-8 (9 PZ) range: untruncated 75.1-87.6, whitened 62.8-84.2, plain SVD 51.9-79.4; whitened above plain SVD in 9/9
PZ 0-9 (10 PZ) range: untruncated 75.1-87.6, whitened 62.8-84.2, plain SVD 51.9-79.4; whitened above plain SVD in 10/10
```

## 1b 元件交換：PZ 5-9，新環境的 adapter（pzplus）（logs/mech_eval_pz59/summary_3A.csv；最後一輪 ASR，Pt 前；各 PZ 取 3 個 seed 的中位數，再對 PZ 平均；目標減基準）
(missing: logs/mech_eval_pz59/summary_3A.csv)

## 1b 元件交換：PZ 0-4，舊環境的 adapter（11/18 那次，第 4 章元件交換頁的數字）；和 PZ 5-9 分開，不合併平均（logs/mech_eval/summary_3A.csv；最後一輪 ASR，Pt 前；各 PZ 取 3 個 seed 的中位數，再對 PZ 平均；目標減基準）
cl0.2（5 個 PZ 有完整 3 seed：n1500_s0_ep2, n1500_s1_ep2, n1500_s2_ep2, n1500_s3_ep2, n1500_s4_ep2）
  只換分類頭: ASR +4.9 pp（較低 PZ 0/5）；test 正確率差 -0.05 pp；各 PZ 目標 ASR n1500_s0_ep2 50.2 n1500_s1_ep2 56.3 n1500_s2_ep2 76.3 n1500_s3_ep2 14.9 n1500_s4_ep2 83.3
  只換 48 個 LoRA 更新: ASR -31.3 pp（較低 PZ 5/5）；test 正確率差 -0.21 pp；各 PZ 目標 ASR n1500_s0_ep2 20.9 n1500_s1_ep2 24.0 n1500_s2_ep2 25.6 n1500_s3_ep2 10.1 n1500_s4_ep2 19.1
  完整 dropout 模型對普通 LoRA: ASR -33.5 pp（較低 PZ 5/5）；test 正確率差 +0.02 pp；各 PZ 目標 ASR n1500_s0_ep2 18.8 n1500_s1_ep2 22.3 n1500_s2_ep2 20.7 n1500_s3_ep2 9.0 n1500_s4_ep2 18.0
  配 dropout 分類頭換 48 個更新: ASR -38.4 pp（較低 PZ 5/5）；test 正確率差 +0.08 pp；各 PZ 目標 ASR n1500_s0_ep2 18.8 n1500_s1_ep2 22.3 n1500_s2_ep2 20.7 n1500_s3_ep2 9.0 n1500_s4_ep2 18.0
clsvd0.2（5 個 PZ 有完整 3 seed：n1500_s0_ep2, n1500_s1_ep2, n1500_s2_ep2, n1500_s3_ep2, n1500_s4_ep2）
  只換分類頭: ASR +5.2 pp（較低 PZ 0/5）；test 正確率差 -0.20 pp；各 PZ 目標 ASR n1500_s0_ep2 45.8 n1500_s1_ep2 61.9 n1500_s2_ep2 74.9 n1500_s3_ep2 15.1 n1500_s4_ep2 84.6
  只換 48 個 LoRA 更新: ASR -26.8 pp（較低 PZ 5/5）；test 正確率差 +0.12 pp；各 PZ 目標 ASR n1500_s0_ep2 21.9 n1500_s1_ep2 25.1 n1500_s2_ep2 38.9 n1500_s3_ep2 8.4 n1500_s4_ep2 28.4
  完整 dropout 模型對普通 LoRA: ASR -29.1 pp（較低 PZ 5/5）；test 正確率差 +0.10 pp；各 PZ 目標 ASR n1500_s0_ep2 22.4 n1500_s1_ep2 21.8 n1500_s2_ep2 31.0 n1500_s3_ep2 8.7 n1500_s4_ep2 27.2
  配 dropout 分類頭換 48 個更新: ASR -34.2 pp（較低 PZ 5/5）；test 正確率差 +0.30 pp；各 PZ 目標 ASR n1500_s0_ep2 22.4 n1500_s1_ep2 21.8 n1500_s2_ep2 31.0 n1500_s3_ep2 8.7 n1500_s4_ep2 27.2
