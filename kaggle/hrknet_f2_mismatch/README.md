# HR-KNet Friedman2 device-mismatch run

Kaggle GPU notebook for the historical Friedman2 HR-KNet recipe, comparing nominal training with R3-style mismatch-aware training. The source checkout is cloned using the same Kaggle `GITHUB_TOKEN` secret mechanism as the existing `kaggle_friedman2.ipynb`; no token is stored in this directory.

## Before running

1. In Kaggle, add a notebook secret named `GITHUB_TOKEN` with read access to `ZiZizou/kirchhoffnet_realistic` (branch `hw-refactor`). This is required by the existing private-repository clone mechanism.
2. Push the notebook (after updating `kernel-metadata.json` `id` to your Kaggle username if needed) and enable the GPU accelerator.
3. Run default queue `F2:0,F2mm:0`; set `KNB_RUNS=F2:0,F2:0,...` only if intentionally repeating. Expand to seeds 0–2 after confirming session time.

The historical ideal T4 timing in `docs/kaggle_friedman2.md` is about 4,014 s (67 min) per 400-epoch run. Two variants at seed 0 are approximately 2.25 GPU-hours; six runs are approximately 6.7 GPU-hours before mismatch overhead and evaluation. Runtime estimates are not guarantees. The notebook writes logs, model checkpoints, CSV/JSON summaries, and a ZIP under `/kaggle/working`.

## Important reproduction and evaluation limits

The exact recipe is preserved (400 epochs, Huber, all CLI settings). Current checkout parameter count is expected to be 1,049 (historical variants reported 1,069/1,073); use the emitted exact count. The mismatch training defaults are `isat=0.05,g=0.10,a=0.01,b=0.01,theta=0.1`.

After training, the notebook runs `eval_f2_mismatch.py` on both checkpoints and saves JSON metrics under `/kaggle/working/hrknet_f2_mismatch`. The evaluator rebuilds the recipe's model from the recorded CLI args, evaluates native Friedman2 validation or an optional 4,000-point noise-free uniform test split (torch seed 2027, TRAIN-only normalization), and reports nominal RMSE plus 20 fixed dies for scales 0.5/1/2 and g-only mismatch. Smoke-test locally from the HR-KNet checkout with the same notebook `RECIPE`, shortened `--epochs 1` and CPU; validation should agree with trainer `rmse_orig` and zero sigma with nominal.

Caveats: frozen dies reuse one per-slot mismatch draw across all evaluation batches; this differs from batch-resampled training-time behavior. The evaluator enables an evaluation-only mismatch state when rebuilding either checkpoint, including nominal-trained checkpoints; an args JSON matching the training recipe is still required. A 20-die evaluation involves repeated hardware ODE forwards and can take several minutes, while full Kaggle training is roughly 67 minutes per variant on historical T4 (runtime estimates are not guarantees). For local submission validation, run `python validate.py` and `python -m py_compile eval_f2_mismatch.py`.

## Local validation / submission

```bash
python -m json.tool kaggle/hrknet_f2_mismatch/kernel-metadata.json
# Kaggle credentials and username are required to push:
venv/bin/kaggle kernels push -p kaggle/hrknet_f2_mismatch
venv/bin/kaggle kernels output <username>/hrknet-f2-device-mismatch -p kaggle/hrknet_f2_mismatch/output
```
