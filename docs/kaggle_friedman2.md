# Kaggle Friedman2 training notebook

The generated notebook is `notebooks/kaggle_friedman2.ipynb`; regenerate it with:

```bash
python scripts/kaggle/build_friedman2_notebook.py
```

## Inputs and accelerator

No Kaggle dataset input is required: `train_script.py` generates Friedman2 synthetic samples locally. The notebook clones this repository and requests no uploaded data files. Use a Kaggle GPU accelerator, preferably a T4 (the historical timing used a T4).

## Variants and queue

- `F2`: ideal/software run using the recovered BO `trial_0008` configuration.
- `F2hw`: same command with `--hw-preset phase3a_full`; hardware preset limits apply, so this is a constrained comparison, not a pure hardware-free replication.

Set `KNB_RUNS` to a comma-separated sequence of `variant:seed`. The full queue is `F2:0,F2:1,F2:2,F2hw:0,F2hw:1,F2hw:2`; the default is `F2:0`. `KNB_EPOCHS` defaults to 400, `KNB_SESSION_HOURS` to 11, and `KNB_MIN_RUN_HOURS` to 0.75. The notebook uses the first completed item's wall time to estimate subsequent items and skips a run if it cannot fit in the remaining session allowance (including reserve).

Each item has its own output directory. A results CSV records variant, seed, parameter count, best denormalized validation RMSE, final-epoch validation RMSE, epochs, and wall time. The final-epoch RMSE conversion uses Friedman2's target standard deviation 378.2849 and the small-error identity `RMSE_orig = sqrt(2 * Huber_val) * y_std`; see `train_script.py:898-940` for target standardization and `train_script.py:1081-1128` for direct inverse-target RMSE computation. Summary values are mean ± population standard deviation per variant. Results are zipped before failed items are raised.

## Runtime and interpretation

Historical Kaggle T4 timing for 400 epochs was about 4,014 seconds (about 67 minutes) per ideal run. The hardware-preset runtime is not known; estimate it from the exact 1-epoch CPU smoke measurement and treat this only as a CPU ratio, not a prediction of T4 performance. The 1-epoch CPU smoke on this branch took 33.85 s/epoch ideal and 65.50 s/epoch with `phase3a_full` (about 1.93×). The corresponding run estimates are about 3.77 h and 7.28 h for 400 epochs, respectively; these CPU estimates are not T4 timing predictions. The recovered recipe's small batch size (512) may make CPU runs much slower than GPU runs.

Historical BO `trial_0008` is documented at **1,073 trainable parameters**, not the paper's 1,069-parameter run. Important branch-version limitation: the exact recipe smoke on today's `hw-refactor` code prints **1,049 trainable parameters** for both variants, so this notebook preserves the recovered hyperparameters but does not recreate the historical parameterization exactly. Its historical expected validation RMSE is about **2.6**, not the paper's **1.2718**. Do not interpret this as reproducing the paper result.
