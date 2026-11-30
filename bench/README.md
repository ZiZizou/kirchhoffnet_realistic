# Frozen synthetic-data MLP baselines

`python freeze_data.py` writes deterministic float32 train/validation/test arrays in `data/` and SHA-256 hashes/stats in `data/manifest.json`. Training data and validation follow `kirchhoffnet_refactor/train_script.py` commit `c39fc14b1f1d28e8937602a9cd66a208d4055190`; held-out 4,000-point test split uses Torch seed 2027 and is noise-free. `datasets.py` provides `load(name)` and `rmse_raw(pred_norm, y_norm, stats)`.

MLP: Tanh hidden layers; Huber(δ=1) on normalized targets; AdamW, LR 0.00443, weight decay 0.0067, cosine annealing to zero; batch size 4096; shuffle generators seeded per run; 3 seeds. Friedman-1 is run at 400 and 800 epochs. Other datasets use 400 epochs. Shared-machine thread cap is 16. Counts include all linear biases and readout parameters.

| Dataset/config | Params | Epochs | Val RMSE norm / raw | Test RMSE norm / raw |
|---|---:|---:|---:|---:|
| Friedman1 | 6,821 | 400 | 0.03733 / 0.18573 | 0.03801 / 0.18910 |
| Friedman1 | 6,821 | 800 | 0.02701 / 0.13437 | 0.02741 / 0.13636 |
| Friedman2 | 6,763 | 400 | 0.01293 / 4.89011 | 0.01351 / 5.10900 |
| Friedman2 small | 1,069 | 400 | 0.02255 / 8.53181 | 0.02369 / 8.95996 |
| smooth2d / Franke | 9,937 | 400 | 0.02179 / 0.00628 | 0.02270 / 0.00654 |

Metrics are three-seed means. Per-seed raw records and exact settings: `results/mlp_baseline.json`.

## Equal-budget tuned MLPs

The companion `mlp_tuned.py` uses 400 epochs, AdamW weight decay 1e-4, cosine LR, Huber(δ=1) on normalized targets, and seed-0 selection over LR {0.003, 0.01} × batch {256, 512} × activation {tanh, SiLU}. Selected configurations are rerun with seeds 1 and 2. Runs and per-seed raw/normalized validation and test RMSE are stored in `results/mlp_tuned.json`. This run was interrupted during the Friedman2-large grid; the JSON currently contains complete 8-config tuning plus three seeds for Friedman2-small and one initial Friedman2-large candidate. Do not treat unfinished settings as final aggregate metrics. The Table I values are **more consistent with original/raw units** (especially Friedman1 and Franke), but its table does not state scale or whether the split is validation/test; this reproduction does not match all three values exactly, so this remains a likely interpretation rather than a proof. Our Friedman2 result (4.89 raw vs 0.0129 normalized) rules out treating 1.431 as our normalized score, but does not resolve the paper's exact setup.


## Friedman2 MLP multiplicative-mismatch baseline

All models use seed 0, 400 epochs, tanh, AdamW (weight decay 1e-4), cosine LR, and Huber(1); tuned learning rates/batches are small (1,069 params, [9,93]): 0.01/256, large (6,763 params, [45,45,45,51]): 0.003/256. Val nominal raw RMSE: small 1.7353, large 0.5627, and σ=0.10 weight-noise-aware small 15.8204. Each mismatch entry summarizes 20 independent dies (seeds 0–19), with independent entrywise factors exp(σN(0,1)); “weights+biases” includes all linear parameters. Values are mean ± population std / worst raw RMSE; Δ is mean RMSE degradation vs that model's nominal score. The JSON also records per-die results and worst-die degradation.

| Model | σ | Perturbed parameters | Val raw RMSE (mean ± std / worst) | Mean Δ |
|---|---:|---|---:|---:|
| Small (1,069) | 0.05 | weights | 30.565 ± 11.580 / 62.760 | +1661.4% |
| Small (1,069) | 0.05 | weights+biases | 39.051 ± 17.560 / 98.270 | +2150.4% |
| Small (1,069) | 0.10 | weights | 61.823 ± 23.970 / 126.350 | +3462.7% |
| Small (1,069) | 0.10 | weights+biases | 77.133 ± 34.150 / 192.900 | +4345.0% |
| Small (1,069) | 0.20 | weights | 127.578 ± 52.420 / 258.720 | +7251.9% |
| Small (1,069) | 0.20 | weights+biases | 151.191 ± 65.800 / 370.400 | +8612.7% |
| Large (6,763) | 0.05 | weights | 18.365 ± 10.400 / 42.780 | +3163.6% |
| Large (6,763) | 0.05 | weights+biases | 23.171 ± 6.920 / 36.790 | +4017.7% |
| Large (6,763) | 0.10 | weights | 38.561 ± 22.780 / 92.960 | +6752.6% |
| Large (6,763) | 0.10 | weights+biases | 47.109 ± 13.940 / 76.140 | +8271.7% |
| Large (6,763) | 0.20 | weights | 89.094 ± 54.480 / 220.220 | +15732.7% |
| Large (6,763) | 0.20 | weights+biases | 99.504 ± 29.930 / 167.060 | +17582.6% |
| Aware small (1,069) | 0.05 | weights | 23.633 ± 4.700 / 30.410 | +49.4% |
| Aware small (1,069) | 0.05 | weights+biases | 28.104 ± 8.370 / 45.090 | +77.7% |
| Aware small (1,069) | 0.10 | weights | 38.500 ± 11.060 / 57.650 | +143.4% |
| Aware small (1,069) | 0.10 | weights+biases | 48.496 ± 18.450 / 84.530 | +206.5% |
| Aware small (1,069) | 0.20 | weights | 74.084 ± 23.810 / 133.390 | +368.3% |
| Aware small (1,069) | 0.20 | weights+biases | 92.257 ± 37.680 / 165.130 | +483.2% |

The weight-noise-aware training draws a fresh σ=0.10 lognormal perturbation for every parameter on each training batch. It substantially reduces relative degradation at σ=0.10 compared with the ordinary small MLP, although its nominal fit is worse. Machine-readable per-die results and exact settings: `results/mlp_mismatch.json`; training script: `mlp_mismatch.py`. Checkpoints `results/ckpt_*.pt` are intentionally not tracked.
