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
