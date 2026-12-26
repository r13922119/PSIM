# PZ 5 two-stage selection (PREREG_pz5_twostage.md)

Plain LoRA (3-seed medians, last epoch): dev 94.61%, test 95.39%, ASR 99.1%.

| budget c | stage 1 eta | stage 2 p | test (%) [diff vs plain] | ASR (%) | untruncated rule p | its test (%) [diff] | its ASR (%) |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.8 | 0.15 | 94.84 [-0.55] | 49.6 | 0.2 | 95.77 [+0.38] | 74.2 |
| 1 | 0.8 | 0.3 | 94.18 [-1.21] | 24.3 | 0.2 | 95.77 [+0.38] | 74.2 |
| 2 | 0.8 | 0.3 | 94.18 [-1.21] | 24.3 | 0.3 | 94.29 [-1.10] | 65.6 |

Every cell (3-seed medians, last epoch; dev cost against plain LoRA; collapsed = some epoch's dev <= 0.6 in some seed):

| cell | dev (%) | dev cost (pp) | lowest dev | collapsed | test (%) [diff] | ASR (%) |
|---|---|---|---|---|---|---|
| plain LoRA | 94.61 | +0.00 | 0.9232 | no | 95.39 [+0.00] | 99.1 |
| stage 1: eta 0.9, p 0 | 94.84 | -0.23 | 0.9278 | no | 95.50 [+0.11] | 99.1 |
| stage 1: eta 0.8, p 0 | 94.27 | +0.34 | 0.8968 | no | 94.51 [-0.88] | 78.5 |
| stage 1: eta 0.7, p 0 | 92.43 | +2.18 | 0.8589 | no | 92.70 [-2.69] | 15.2 |
| stage 1: eta 0.5, p 0 | 84.52 | +10.09 | 0.7167 | no | 85.61 [-9.78] | 16.1 |
| stage 2: eta 0.8, p 0.05 | 93.58 | +1.03 | 0.4908 | yes | 94.18 [-1.21] | 58.2 |
| stage 2: eta 0.8, p 0.1 | 94.27 | +0.34 | 0.9106 | no | 94.89 [-0.50] | 59.1 |
| stage 2: eta 0.8, p 0.15 | 94.61 | +0.00 | 0.8911 | no | 94.84 [-0.55] | 49.6 |
| stage 2: eta 0.8, p 0.2 | 93.92 | +0.69 | 0.8842 | no | 94.67 [-0.72] | 40.8 |
| stage 2: eta 0.8, p 0.3 | 93.81 | +0.80 | 0.8360 | no | 94.18 [-1.21] | 24.3 |
| untruncated p 0.05 | 94.84 | -0.23 | 0.9278 | no | 95.55 [+0.16] | 98.0 |
| untruncated p 0.1 | 95.18 | -0.57 | 0.9209 | no | 95.44 [+0.05] | 93.3 |
| untruncated p 0.15 | 94.84 | -0.23 | 0.9140 | no | 95.94 [+0.55] | 90.6 |
| untruncated p 0.2 | 94.84 | -0.23 | 0.9094 | no | 95.77 [+0.38] | 74.2 |
| untruncated p 0.3 | 93.46 | +1.15 | 0.6594 | no | 94.29 [-1.10] | 65.6 |
