# HR-KNet Friedman2 device-mismatch run

Kaggle GPU notebook for the historical Friedman2 HR-KNet recipe, comparing nominal training with R3-style mismatch-aware training. The source checkout is cloned using the same Kaggle `GITHUB_TOKEN` secret mechanism as the existing `kaggle_friedman2.ipynb`; no token is stored in this directory.

## Before running

1. In Kaggle, add a notebook secret named `GITHUB_TOKEN` with read access to `ZiZizou/kirchhoffnet_realistic` (branch `hw-refactor`). This is required by the existing private-repository clone mechanism.
2. Push the notebook (after updating `kernel-metadata.json` `id` to your Kaggle username if needed) and enable the GPU accelerator.
3. Run default queue `F2:0,F2mm:0`; set `KNB_RUNS=F2:0,F2:0,...` only if intentionally repeating. Expand to seeds 0–2 after confirming session time.

The historical ideal T4 timing in `docs/kaggle_friedman2.md` is about 4,014 s (67 min) per 400-epoch run. Two variants at seed 0 are approximately 2.25 GPU-hours; six runs are approximately 6.7 GPU-hours before mismatch overhead and evaluation. Runtime estimates are not guarantees. The notebook writes logs, model checkpoints, CSV/JSON summaries, and a ZIP under `/kaggle/working`.

## Important reproduction and evaluation limits

The exact successful notebook recipe is preserved (Heun, Huber loss from `train_script.py`, 400 epochs and all CLI hyperparameters). The repository's Friedman2 notebook documents that current `hw-refactor` code produces **1,049 trainable parameters**, while historical variants were reported at 1,069/1,073; do not claim the current checkout reproduces the 1,069-parameter paper model without checking the emitted parameter count. The mismatch CLI uses `--hw-mismatch-sigma isat=0.05,g=0.10,a=0.01,b=0.01,theta=0.1`.

The available `scripts/eval_mismatch_mc.py` is specifically a CTLE degradation-rule evaluator (canonical CTLE specs + ZIG evaluator), not a Friedman2 RMSE evaluator. The old Friedman2 notebook records `rmse_orig` for nominal validation, but this checkout does not provide a documented FrozenDie Friedman2 RMSE API. Therefore the notebook deliberately does **not** report fabricated frozen-die RMSE results. Add/verify a Friedman2-specific model reconstruction + frozen mismatch evaluator before using this as the final comparison. In particular, matching test-data generation (4,000 uniform points, seed 2027) and train-stat normalization needs a source-level implementation check.

## Local validation / submission

```bash
python -m json.tool kaggle/hrknet_f2_mismatch/kernel-metadata.json
# Kaggle credentials and username are required to push:
venv/bin/kaggle kernels push -p kaggle/hrknet_f2_mismatch
venv/bin/kaggle kernels output <username>/hrknet-f2-device-mismatch -p kaggle/hrknet_f2_mismatch/output
```
