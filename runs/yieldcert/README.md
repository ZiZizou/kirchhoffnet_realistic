# Algorithm 1 (Differentiable Yield-Certified Training) + die-yield evaluation

All changes live in `cmos_mondeq/train.py`; new tests in `cmos_mondeq/tests/test_yield_training.py`.
Every new flag defaults to *off*, so the historical training behaviour is unchanged
(verified: the per-epoch records of the old and the new code path are bit-identical for a
fixed seed, see `tests/test_yield_training.py::test_default_run_matches_direct_huber_loss`).

## 1. CLI flags

### Benchmarks / data
| flag | default | meaning |
|---|---|---|
| `--dataset` | `synthetic` | now also accepts `lms_eq`, `lasso`, `heat1d` (multi-output: readout `output_dim = y.shape[-1]`) |
| `--max-train N` | `0` (off) | subsample the train split to its first `N` samples (quick runs) |

`lms_eq` targets are stored 1-D and are reshaped to `(N,1)`; `lasso` (32 outputs) and
`heat1d` (16 outputs) work end-to-end.  For `heat1d` the OOD split (`x_test_ood`/`y_test_ood`)
is evaluated and reported as `test_ood_rmse_normalized` / `test_ood_rmse_raw`.

### Algorithm 1 - yield-certified regulariser
| flag | default | meaning |
|---|---|---|
| `--yield-lambda` | `0` (off) | weight of the yield regulariser |
| `--yield-sigma` | `0.116` | mismatch sigma used by the bound |
| `--yield-leak-sigma` | `None` (= `--yield-sigma`) | leak mismatch sigma of the bound |
| `--yield-delta` | `0.01` | failure probability of the certificate |
| `--yield-kind` | `bernstein` | bound kind; falls back to an implemented kind if the requested one is missing |
| `--yield-alpha` | `1.0` | scales Phi inside the hinge: `softplus(alpha*Phi - lambda_min)` |
| `--yield-tau` | `0.05` | smooth-max temperature of the bound (`0` = hard max); passed as `smooth_tau` |
| `--yield-every` | `1` | compute the regulariser every k batches |
| `--yield-softplus-scale` | `0.05` | hinge sharpness: penalty `= s*softplus(x/s)` -> `relu(x)` as `s -> 0` |

Objective (exactly as specified):

```
L = Huber(pred, y) + lambda_yield * s * softplus( (alpha*Phi - lambda_min) / s )
```

with `margin = lambda_min(certified operator) - Phi` taken from
`yield_bound.yield_margin(...)` (differentiable: gradients flow through `Phi` via `W`/`gamma`
and through `lambda_min` via `torch.linalg.eigvalsh`).  If `yield_margin` does not accept
`smooth_tau`, the margin is recomputed locally as
`eigvalsh(nominal_operator(model)).min() - phi(..., smooth_tau=tau)`.

Per-epoch log records (only when the regulariser is on): `yield_margin`, `phi`, `lambda_min`,
`yield_penalty`, plus `train_huber` (Huber-only mean) and `nominal_lambda_min`/`nominal_margin`
diagnostics.

### Die-yield evaluation
| flag | default | meaning |
|---|---|---|
| `--eval-dies N` | `0` (off) | number of mismatch dies per sigma |
| `--eval-sigmas` | `0.07,0.116,0.15,0.20` | mismatch levels |
| `--eval-components` | `W,leak` | die components (`model.set_die`) |
| `--eval-readout-refit` | off | per-die ridge refit of the readout (+skip) |
| `--eval-rmse-dies` | `50` | dies (of the first `--eval-dies`) that also get a test RMSE |
| `--eval-test-samples` | `0` (all) | subsample the test split for the die RMSE |
| `--eval-max-iter` | `0` (= `--max-iter`) | Newton cap of the die evaluation |
| `--eval-tol` | `0` (= `--tol`) | Newton tolerance of the die evaluation |
| `--out-json PATH` | `None` | write the final summary JSON (args, nominal metrics, per-sigma die stats, training curve) |

Per sigma the evaluator reports: empirical stability yield (fraction of dies with
`lambda_min(diag(gamma~) - sym(W~)) > 0`, computed with `yield_bound.realized_operator`),
median / q05 / mean / max of `lambda_min`, the certificate flags
(`yield_margin(model, sigma, delta) > 0` for delta in {0.05, 0.01, 0.001}) with their margins,
and - over the STABLE dies - mean/median/q90 of the die test RMSE (normalised and raw) plus
the per-die Newton non-convergence / cap-hit counts.  With `--eval-readout-refit` the same
statistics are reported for the RMSE after a per-die ridge refit (ridge `1e-6 * trace(F^T F)/p`)
of the readout weights+bias (+skip) on the first 512 train samples.

`lambda_min` for all N dies is computed with one batched `eigvalsh` per chunk (cheap), the
RMSE only for the first `min(N, --eval-rmse-dies)` dies.  A die at level `sigma` mismatches W
and the leak at that level (the leak follows `--yield-leak-sigma` when it is given).

## 2. Findings (please read before planning the sweeps)

* **The certified operator is `margin*I + a^T a`; `gamma` cancels.**
  `diag(gamma) - sym(model.matrix())` with `W = (diag(gamma-margin) - a^T a + skew)/s_max`
  gives exactly `margin*I + a^T a`.  Consequences:
  1. `lambda_min` of the certificate does **not** grow with the leak, so the regulariser can
     only raise it by making `a` well conditioned (`lambda_min(a^T a)` starts at ~1e-3);
  2. `Phi` *does* grow with `gamma` and with `|gamma-margin|` (the die perturbs the diagonal
     of `W`), so shrinking `gamma` lowers `Phi` but also removes damping.
  Measured effect of `--yield-lambda 1.0` (3 epochs, margin 0.02): the certified margin moves
  from -3.58 to -3.57 only, while the Huber loss is unchanged (the penalty dominates the
  loss but its gradient is weak in this parameterisation).
* **Margin 0.02 is far below the die noise floor.**  The die perturbs the diagonal of `W`
  (magnitude `|gamma-margin|`) by `sigma`, so the realised margin fluctuates by
  `~sigma*(2*gamma-margin)*sqrt(2 log n) ~ 0.07` at `sigma=0.07` - larger than the 0.02 margin.
  Measured phase transition (friedman2, hidden 16, 100 dies, bernstein/split bounds):

  | margin | test RMSE | emp. yield @0.07 | @0.116 | @0.15 | certified (split, delta=0.01) |
  |---|---|---|---|---|---|
  | 0.02 | 0.947 | 0.000 | 0.000 | 0.000 | no |
  | 0.05 | 0.940 | 0.110 | 0.000 | 0.000 | no |
  | 0.10 | 0.930 | 0.890 | 0.340 | 0.070 | no |
  | 0.20 | 0.920 | 1.000 | 1.000 | 0.900 | no (cert. margin -0.25) |
  | 0.50 | 0.930 | 1.000 | 1.000 | 1.000 | **yes** (+0.11 at sigma=0.116) |
  | 1.00 | 0.969 | 1.000 | 1.000 | 1.000 | **yes** (+0.52) |

  Accuracy is essentially flat in the margin, so the sweep should use margins
  `{0.1, 0.2, 0.5, 1.0}`, not 0.01-0.02.
* **The new `split` kind in `yield_bound.py` is much tighter than `bernstein`** (it splits the
  exact diagonal tail from the truncated off-diagonal Bernstein term).  At `n=16, gamma0=0.5`,
  `sigma=0.116, delta=0.01`: `Phi(split)=0.40` vs `Phi(bernstein)=2.2`,
  `Phi(gaussian_taylor)=0.61`, `Phi(worstcase_spectral)=0.81`, `Phi(proxy)=1.10`.
  `bernstein` therefore needs `margin >~ 1` before it certifies anything, `split` needs
  `margin >~ 0.4`.  The CLI default is kept at `bernstein` as instructed; `--yield-kind split`
  is the useful choice for the sweeps.
* **Cost.** The die evaluation dominates the wall time, and it is dominated by *unstable*
  dies that burn the Newton cap: at margin 0.02 a full sweep (200 dies x 4 sigmas, 50 with
  RMSE, refit) costs ~150-220 s, at margin 0.5 (stable dies) only ~27 s.  Training itself is
  ~0.4-0.8 s/epoch for hidden 16 with 2000 training samples.

## 3. Smoke runs

Command (all 16 runs, `runs/yieldcert/run_smokes.sh`):

```
python -m cmos_mondeq.train --dataset <ds> --hidden 16 --epochs 3 --max-train 2000 \
  --batch 256 --threads 4 --seed 0 --margin <m> --yield-kind <k> [--yield-lambda 1.0] \
  --eval-dies 200 --eval-readout-refit --eval-test-samples 2000 --eval-max-iter 40 \
  --out-json runs/yieldcert/smoke_<tag><ds>[_yield].json
```

Sweep A - margin 0.02, kind `bernstein` (the operating point that was requested):

| run | test RMSE (norm) | raw | OOD | sec/epoch | yield margin / epoch | Phi |
|---|---|---|---|---|---|---|
| friedman2 | 0.8833 | 334.15 | - | 0.54/0.45/0.47 | - | - |
| friedman2 + yield | 0.8838 | 334.32 | - | 1.09/0.41/0.42 | -3.58/-3.57/-3.57 | 3.602 |
| lms_eq | 0.6861 | 0.686 | - | 1.34/0.43/0.47 | - | - |
| lms_eq + yield | 0.6893 | 0.689 | - | 0.65/0.66/0.63 | -3.58/-3.56/-3.56 | 3.597 |
| lasso | 1.1373 | 0.340 | - | 0.33/0.30/0.34 | - | - |
| lasso + yield | 1.1405 | 0.341 | - | 0.46/0.41/0.40 | -3.57/-3.56/-3.55 | 3.594 |
| heat1d | 1.4832 | 0.308 | 3.2507 | 0.63/0.57/0.47 | - | - |
| heat1d + yield | 1.5012 | 0.312 | 3.2799 | 0.47/0.40/0.38 | -3.58/-3.56/-3.55 | 3.595 |

Die statistics (200 dies/sigma, seeds 10000+i, `W,leak`):

| run | sigma | emp. yield | lam_min median | lam_min q05 | cert (.05/.01/.001) | die RMSE (all) | after refit | Newton caps |
|---|---|---|---|---|---|---|---|---|
| friedman2 | 0.07 | 0.005 | -0.0569 | -0.1021 | n/n/n | 0.885 | 0.217 | 736 |
| | 0.116 | 0.000 | -0.1123 | -0.1953 | n/n/n | 0.901 | 0.279 | 4279 |
| | 0.15 | 0.000 | -0.1533 | -0.2687 | n/n/n | 0.913 | 0.286 | 8700 |
| | 0.20 | 0.000 | -0.2140 | -0.3748 | n/n/n | 0.945 | 0.368 | 17053 |
| friedman2 + yield | 0.07 | 0.005 | -0.0539 | -0.0984 | n/n/n | 0.885 | 0.216 | 628 |
| | 0.116 | 0.000 | -0.1103 | -0.1891 | n/n/n | 0.899 | 0.272 | 3882 |
| | 0.15 | 0.000 | -0.1496 | -0.2624 | n/n/n | 0.912 | 0.332 | 8122 |
| | 0.20 | 0.000 | -0.2072 | -0.3650 | n/n/n | 0.944 | 0.330 | 16050 |

(the other three datasets behave the same way: empirical yield 0 at every sigma, every
certificate false, and the yield-regularised run improves `lambda_min` by ~0.005 and cuts the
Newton cap hits by ~10-15 % at the same nominal RMSE; e.g. lasso at sigma 0.20:
lambda_min median -0.2079 -> -0.1980, caps 25273 -> 22225, RMSE 1.2416 -> 1.1695.)

Sweep B - margin 0.5, kind `split` (the operating point where the certificate actually fires):

| run | test RMSE (norm) | raw | OOD | sec/epoch | yield margin / epoch | Phi |
|---|---|---|---|---|---|---|
| friedman2 | 0.9091 | 343.91 | - | 0.19/0.15/0.15 | - | - |
| friedman2 + yield | 0.9262 | 350.35 | - | 1.76/0.40/0.44 | -0.35/-0.33/-0.32 | 0.850 |
| lms_eq | 0.7234 | 0.723 | - | 0.15/0.13/0.15 | - | - |
| lms_eq + yield | 0.7701 | 0.770 | - | 1.23/0.37/0.34 | -0.34/-0.33/-0.33 | 0.848 |
| lasso | 1.0334 | 0.309 | - | 0.20/0.20/0.18 | - | - |
| lasso + yield | 1.0442 | 0.312 | - | 1.29/0.42/0.32 | -0.35/-0.33/-0.32 | 0.855 |
| heat1d | 1.2505 | 0.260 | 3.0318 | 0.12/0.11/0.11 | - | - |
| heat1d + yield | 1.2920 | 0.269 | 3.0719 | 1.21/0.31/0.33 | -0.35/-0.33/-0.32 | 0.853 |

Die statistics at margin 0.5 (`split` bound), friedman2:

| run | sigma | emp. yield | lam_min median | cert (.05/.01/.001) | die RMSE (stable) | after refit | caps |
|---|---|---|---|---|---|---|---|
| friedman2 | 0.07 | 1.000 | +0.4458 | Y/Y/Y | 0.9045 | 0.0947 | 0 |
| | 0.116 | 1.000 | +0.4091 | Y/Y/Y | 0.9062 | 0.0963 | 0 |
| | 0.15 | 1.000 | +0.3832 | n/n/n | 0.9078 | 0.0999 | 0 |
| | 0.20 | 1.000 | +0.3473 | n/n/n | 0.9107 | 0.1071 | 0 |
| friedman2 + yield | 0.07 | 1.000 | +0.4476 | Y/Y/Y | 0.9202 | 0.0832 | 0 |
| | 0.116 | 1.000 | +0.4114 | Y/Y/Y | 0.9221 | 0.0901 | 0 |
| | 0.15 | 1.000 | +0.3867 | **Y/Y/n** | 0.9239 | 0.0962 | 0 |
| | 0.20 | 1.000 | +0.3514 | n/n/n | 0.9272 | 0.1052 | 0 |

Here the yield regulariser buys a **certificate at sigma=0.15** (delta=0.05 and 0.01 certified
with the regulariser, none without) at the price of ~2 % nominal RMSE, and it improves the
readout-refit RMSE (0.0999 -> 0.0962 at sigma=0.15).  The same pattern holds for lms_eq, lasso
and heat1d.

### Wall clock (4 threads, host under load from other agents)

| run | wall | note |
|---|---|---|
| sweep A (margin 0.02) | 111-173 s | dominated by the die evaluation: every die is unstable and burns the Newton cap (40) |
| sweep B (margin 0.5) | 19-28 s | all dies stable -> Newton converges in ~10 iterations |
| training only (3 epochs) | 0.3-0.8 s/epoch | hidden 16, 2000 train samples |

So for the sweeps: ~0.5 s/epoch of training, and the die evaluation costs 20 s (stable model)
to 170 s (fully unstable model) for 200 dies x 4 sigmas with 50 die RMSEs + refit.

## 4. Files

* `smoke_<dataset>.json` / `smoke_<dataset>_yield.json` - margin 0.02, kind bernstein
  (the operating point requested for the smoke runs).
* `smoke_split_<dataset>.json` / `smoke_split_<dataset>_yield.json` - margin 0.5, kind split
  (the operating point where the certificate actually fires).
* `smoke_times.txt` - wall-clock per run, `smoke_*.log` - stdout of each run.
* `yieldscan_m*.json` - the margin scan of the table above (100 dies/sigma, no die RMSE).
* `diag_m*_lam*.json` - margin/lambda diagnostic runs (3 epochs, no die evaluation).
* `run_smokes.sh`, `run_yieldscan.sh`, `run_diag.sh` - the scripts that produced the above.
