# Kaggle retraining guide

## Kaggle setup and inputs

The notebook clones the GitHub repository directly; `scripts/kaggle/make_kaggle_bundle.sh` is no longer needed (it remains in the tree for reference). **Before running the clone cell, push branch `hw-refactor` to GitHub `origin` (`ZiZizou/kirchhoffnet_realistic`).** The cell fetches that branch and cannot see local, unpushed commits. Create a Kaggle secret named `GITHUB_TOKEN` with permission to read the repository; the clone cell reads it with `kaggle_secrets.UserSecretsClient` and never puts a plaintext token in notebook source.

Attach these Kaggle inputs to the notebook:

- Model `awekill/improved-zig-nf-spline`, version 4. Its model directory supplies `dagger_student_plain.pt` and the flow/ZIG/scaler files listed below.
- Dataset `awekill/augmented-cvae-ctle`, mounted at `/kaggle/input/datasets/awekill/augmented-cvae-ctle`.

The notebook defaults are overridable with `KNB_TEACHER_CKPT`, `KNB_TEACHER_DIR`, `KNB_CSV_DIR`, and `KNB_CANONICAL`. It checks all expected files at startup, prints SHA-256 values for the teacher and flow/scaler files, and warns (rather than failing) if they differ from the ssr0 reference hashes. To regenerate the notebook after changing its generator, run `python scripts/kaggle/build_notebook.py`.

The paper's `canonical_ctle_phase_a_v2.npz` is included at `assets/canonical/canonical_ctle_phase_a_v2.npz` (SHA-256 `8429ed258c8d05a330c45fe6aee48eea096c98149c6b8d9a908127d8c0a1808`). The notebook uses this exact file by default because its sanity check asserts the paper checkpoint results (validation 8.05%, test 8.15%). The dagger script has a `--prepare-canonical-dataset` path that builds a canonical NPZ from the teacher flow/ZIG using a seed for spec sampling and split generation. Flow candidate sampling and the supplied model/runtime can vary, so the option is not guaranteed to reproduce this exact paper file; the notebook does not rely on it.

The early input check requires these files under `TEACHER_DIR` (used for both `--teacher-dir` and `--zig-dir`): `ctle_conditional_flow.pt`, `flow_scaler_X.pkl`, `flow_scaler_C.pkl`, `hybrid_hurdle_ctle_model.pt`, `hybrid_hurdle_scaler_X.pkl`, `hybrid_hurdle_scaler_y_power.pkl`, and `hybrid_hurdle_config.pkl`. It also requires `dagger_student_plain.pt` at `TEACHER_CKPT`. Under `CSV_DIR`, the DAgger script currently names 15 files: `dataset_log_part_{1..6}_may3.csv`, `dataset_log_part_{1..6}_may4.csv`, `dataset_log_may_7.csv`, `dataset_log_march12.csv`, and `dataset_log_may_18.csv`.

## Notebook settings and run order

Use **GPU (strongly prefer T4 over P100)**, turn **Internet on** (environment setup installs any missing Python packages), and enable notebook persistence. T4 (`sm_75`) supports Triton `torch.compile` for the fused Heun ODE kernels, whereas P100 (`sm_60`) automatically falls back to the eager hoisted fast path. Run one rung per session in this sequence:

1. R0 — paper configuration, unconstrained;
2. R1 — `phase3a_core`;
3. R1d — `phase3a_core_diff`;
4. R2 — `phase3a_full`;
5. R3 — `phase3b_tm`.

The notebook does not pass removed `--kn-moe-*` flags. It uses `--teacher-dir`, `--data-dir`, and `--canonical-dataset` to override host-specific paths. Outputs are separated under `OUT_DIR/<rung>_seed<seed>/`.

Notebook parameters can be changed in the first cell or headlessly via `KNB_RUNG`, `KNB_EPOCHS`, `KNB_SEED`, `KNB_LR`, `KNB_STEPS_PER_STAGE`, `KNB_BATCH_SIZE` (default `512`), `KNB_COMPILE` (`auto`/`on`/`off`, default `auto`), `KNB_MAX_HOURS` (default `10.5`; `<=0` disables), `KNB_SESSION_HOURS` (default `11.0`), `KNB_MIN_RUN_HOURS` (default `0.75`), `KNB_DATA_ROOT`, `KNB_OUT_DIR`, `KNB_RESUME` (`""`, `"auto"` to resume `phase_a_last.pt` in `run_dir` or, if absent, under `KNB_RESUME_SEARCH_ROOT` default `/kaggle/input`, or an explicit path), `KNB_SMOKE`, and `KNB_RUN_TOY_ABLATION`. `SMOKE=1` runs one epoch and sets `--phase-a-sample-limit 32`; it is for plumbing only, not an accuracy result. For the hardware rungs, begin at LR 0.03 and compare 0.1/0.01 as validation-driven alternatives. The paper solver uses 70 Heun steps over 7 stages, or 10 per stage (`round(70 / 7)`). Hardware rungs default to 40 steps per stage (4× the paper setting); R0 omits the override and retains the paper solver default. Use the documented stiffness/trajectory diagnostics to validate this integration grid.

### Queue multiple runs in one session

Set `KNB_RUNS="R2:101,R3:101,R1d:100"` to train queue entries sequentially in one Kaggle session; an empty value preserves the legacy single run from `KNB_RUNG`/`KNB_SEED`. Budgeting reserves 0.25 h before the session limit, and `KNB_MIN_RUN_HOURS` sets the minimum remaining time required to start another item. Each item's maximum is clamped to remaining `KNB_SESSION_HOURS` (11 h by default); `KNB_MAX_HOURS<=0` means no trainer time-limit flag for the legacy single-run case, while queue items are still clamped. On T4, estimate about 2 h per item and about 6 h for the three-item example (roughly 22 s/epoch plus a ~1 min compile warm-up). `KNB_RESUME="auto"` searches the local run directory and then the resume search root for that item's exact `{RUNG}_seed{SEED}`. An item failure is recorded and later items continue; the final cell raises after the output ZIP is created if any item failed.

## Runtime optimizations and Kaggle limits

The CTLE network has 5,649 parameters (18 nodes, ~52 OTAs/stage, 7 stages), so Kaggle GPU runtime is dominated by Python dispatch and CUDA kernel launch overhead across the 560 `rhs()` evaluations per batch (40 steps/stage x 2 Heun passes x 7 stages). Before optimization, R0 took ~3 h on Kaggle and R1/R2 timed out at the 12 h session cap because R1 dispatched ~5.4x and R2 ~7.9x as many ATen ops per batch as R0.

The pipeline now applies exact mathematical and training-loop optimizations (no change to `STEPS_PER_STAGE=40`, `BATCH_SIZE=512`, `EPOCHS=300`, or float32 precision):

1. **Stage-invariant hoisting & fused linear operator (`fast_heun.py`)**: All per-stage parameter transforms (cap-divider STE, `ic_factor`, VCA `edge_gain`, GLN `edge_gm_scale`, `vref_map`, `xbar_map`, masks, mismatch), core frozen-leg scatters, core resistive Laplacian + leak matrix (`M_lin`), and `Vref` compliance factors are computed once per stage instead of 80x per stage.
2. **Vectorized compliance & scalar math (`hw/constraints.py`, `fast_heun.py`)**: Eliminates per-substep CPU scalar tensor allocations in `leg_factors` and evaluates `leg_factors` once per substep across all 18 nodes rather than 5x across 81 edge columns.
3. **Zero-graph-break `torch.compile` (`--compile-mode auto`, T4 `sm_75+`)**: `_heun_step_standard` and `_heun_step_compliance` compile with `torch.compile(backend="inductor", fullgraph=True, dynamic=True)` on `sm_70+` GPUs (T4), fusing the Heun step kernels and eliminating CUDA launch overhead. On P100 (`sm_60`) or CPU, `auto` seamlessly uses the eager hoisted fast path (~3.5-4x fewer ATen ops on R1, ~4-5x fewer on R2/R3).
4. **Training-loop deduplication (`ctle_dagger_common.py`)**: Preloads training/validation tensors directly on GPU (eliminating per-epoch DataLoader `__getitem__` and H2D transfers), fuses the ZIG forward + validity NLL into a single ZIG pass per batch, and reuses validation logits across Huber loss, failure evaluation, and power diagnostics (1 student pass instead of 3 on eval epochs). Validation Huber (`val_loss`, logged as `val_huber`) is computed only on eval epochs (`--earlystop-eval-every`, notebook default 5); other epochs store NaN for that metric. A run that stops before its first eval epoch still writes `phase_a_best.pt`, using the last completed epoch's weights, because no evaluated checkpoint exists yet.
5. **Graceful session-budget stop (`KNB_MAX_HOURS=10.5`)**: Checks elapsed wall time + `1.5 x last_epoch_time` after saving `phase_a_last.pt`. If a session approaches `KNB_MAX_HOURS`, it stops cleanly between epochs so `phase_a_best.pt`, full split evaluation, `hw.audit`, plots, `results.csv`, and the output ZIP are always saved rather than killed at 12 h.

**GPU recommendation:** Choose **T4** (`sm_75`) rather than P100 (`sm_60`) on Kaggle so `torch.compile` (`inductor`/Triton) activates automatically. Check epoch 1-2 `dt=` timings printed in `train.log` to verify throughput.

To continue after a `--max-hours` stop, persist/download the output directory and set `KNB_RESUME` to `"auto"` (or the explicit path to `phase_a_last.pt`). Resume restores model and optimizer, scheduler, epoch, history, best-so-far model/loss, early-stop patience, and — when the checkpoint contains it — the torch/numpy/Python RNG state. Keep the same rung, seed, dataset, and configuration when resuming; use the same total `KNB_EPOCHS` target. The best evaluated model is `phase_a_best.pt`. If the run stopped before its first eval epoch, that file is the last completed epoch's weights rather than an evaluated best.

### Resume a timed-out abb9de7 run

The previous commit `abb9de7` timed out at the 12 h Kaggle cap on hardware rungs R1 and R2 (R1 reached about epoch 210/300, R2 about 140/300) and left `phase_a_last.pt` checkpoints. Those files use the same dict keys as the current trainer (`epoch`, `model`, `optimizer`, `scheduler`, `history`, `best_val_failure`, `best_state`, `best_val_loss`, `best_val_loss_state`, `no_improve`) and can be resumed on this branch.

1. Attach the old Kaggle output (the directory that contains `R1_seed100/phase_a_last.pt`, or the matching rung) as a Kaggle input dataset. Inputs mount under `/kaggle/input` and are read-only.
2. Set `KNB_RUNG` to that rung, and keep the same seed, learning rate, and steps per stage as the timed-out run.
3. Set `KNB_RESUME="auto"`. If `run_dir/phase_a_last.pt` is absent, the notebook searches `KNB_RESUME_SEARCH_ROOT` (default `/kaggle/input`) for files named `phase_a_last.pt` whose parent directory is exactly `{RUNG}_seed{SEED}` (`R1` does not match `R1d`). One hit is used; several hits are printed and the newest mtime wins. The chosen file is copied into `run_dir/phase_a_last.pt` before `--resume` is passed, so a later `auto` resume finds it locally. A sibling `hw_config.json` is not copied: the trainer rewrites `run_dir/hw_config.json` at startup. If the sibling exists, the notebook loads it with `HWConfig.from_json` and compares it to the config `--hw-preset` produces (the same builder as the trainer, `hw_config_from_args`). A mismatch raises `ValueError` and prints both hashes. R0 (no preset) requires the sibling, if present, to say hardware is off. A missing sibling prints a warning and continues.
4. Keep the same total `KNB_EPOCHS`. The notebook prints the checkpoint epoch and warns if `epoch+1` is already at or past `EPOCHS`.

Old checkpoints have no RNG state. The trainer logs `[phaseA] resume: checkpoint has no RNG state; shuffle order will differ from an uninterrupted run` and continues. Model, optimizer, scheduler, history, and early-stop counters are restored; only the batch shuffle (and any other RNG draws) diverge from an uninterrupted run. Checkpoints written by this branch include an `rng` field (torch, cuda, numpy, python) and resume reproduces the shuffle. Missing history keys are padded with NaN so older checkpoints do not KeyError when the loop appends newer instrumentation.

Checkpoints written by this branch also store `hw_hash` (the `[hw] HWConfig ON hash=...` digest, or null when hardware is off) and `hw_preset`. On resume the trainer raises if `hw_hash` is present and differs from the current run — presets share parameter shapes, so an R1 checkpoint would otherwise load silently under the R2 preset. Old checkpoints omit `hw_hash`; the trainer logs a warning and continues, and cannot detect a preset mismatch for those files. At this commit the preset hash reproduces the abb9de7 logs (`phase3a_core` = `eda59b5b6e0c`, `phase3a_full` = `9c9fe3fe9ec3`); `--kn-isat-max`, `--kn-gm-max`, and `--kn-steps-per-stage` do not enter the hash.

## Results and artifact retrieval

The evaluation cell checks train/val/test against the shared 10% failure rule, runs `hw.audit` for hardware presets, saves training plots and audit JSON, and appends (never replaces) a row in `OUT_DIR/results.csv`. The final cell creates a ZIP of `OUT_DIR`. Download the notebook output ZIP or use Kaggle's persisted `/kaggle/working/out`; bring the ZIP back to ssr0 and extract it outside the source checkout for comparison. Keep `train.log`, `phase_a_history.json`, checkpoint files, `results.csv`, audit JSON, and plots together. Do not compare a smoke run as a trained result.

The optional toy ablation setting is off by default. The existing CPU-learning report warns that its three-seed ablation is too noisy; any follow-up should use at least ten seeds and report the mean and 95% confidence interval.


## Ablation rung table and queue examples

| Rung | Preset | Variant |
|---|---|---|
| R0 | none | Unconstrained reference |
| R1 | `phase3a_core` | Core hardware constraints |
| R1d | `phase3a_core_diff` | Differential core A/B encoding |
| R2 | `phase3a_full` | Full Phase 3a baseline |
| R3 | `phase3b_tm` | Phase 3b time-multiplexed readout |
| R2id | `phase3a_full` | Identity core interstage transfer |
| R2nf | `phase3a_full` | Dynamic (live) core read, `--kn-no-freeze-read` |
| R2mm | `phase3a_full_mm` | R2 with training-time mismatch |
| R2ow | `phase3a_full_oneway` | One current-mirror leg per core/boundary OTA |

See [hardware retraining ablations](hw/ablations.md) for physical interpretation and caveats. Suggested queues:

```sh
KNB_RUNS="R2id:100,R2mm:100,R2:101,R2:102"
KNB_RUNS="R3:101,R3:102,R2mm:101"
KNB_RUNS="R2nf:100,R2ow:100"
```

Measured CPU cost per batch relative to R2 (B=512, 7 stages x 40 steps, fwd+bwd): R2nf 1.45x (live-core fast kernels), R2ow 0.97x, R2id and R2mm on the same fast path as R2. From R2's measured ~22 s/epoch on a T4 this projects to roughly 2 h per 300-epoch run for R2/R2id/R2mm/R2ow and ~2.7 h for R2nf (estimates, not T4 measurements). `train_one` still fails fast if a rung's preset file is missing.
