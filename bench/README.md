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


## Equilibrium benchmarks (`lms_eq`, `lasso`, `heat1d`)

Freeze all three with `python -m bench.freeze_equilibrium` (run from the repo root). Each generator also has its own `--freeze` flag. Each writes `data/<name>.npz` and merges its entry into `data/manifest.json`, keeping the three original datasets. `datasets.load(name)` returns the same contract as before: float32 tensors `X_*`, `y_*` (normalized with one global scalar mean/std from the training split) and `stats`. `rmse_raw` is unchanged. The `.npz` files are gitignored. Determinism is checked on `array_sha256` (the bytes of each float32 array), because the zip container in `.npz` carries timestamps. The test suite regenerates every split and compares it to the manifest.

Test-set seed is 2027 for all three benchmarks. Other split seeds are listed in each manifest entry under `params.seeds`.

### 1. `lms_eq`: streaming LMS/Wiener equalizer (`streaming_equalizer.py`)

- Chain: BPSK symbols, then a causal ISI channel `h = [0.3, 1.0, 0.45, -0.2, 0.1]` normalized to unit energy, then a memoryless `u + 0.2·tanh(u)` nonlinearity, then AWGN at 20 dB SNR (noise power set from each split's nonlinear output power).
- Channel zeros: the channel has at least one zero outside the unit circle (non-minimum phase). The manifest records the count.
- Discrete input: `x_t = (r_t, ..., r_{t-8})`, so `d = 9` (configurable 5 to 16). Target: `s_{t-4}` (the middle of the window). Splits: 16k train, 4k val, 8k test.
- Continuous-time export: `make_stream(T, oversample, seed, symbol_rate=1.0, d=9)` returns `t`, `r` (raised-cosine pulse, roll-off 0.3, span ±6 symbols, Nyquist so r(k) equals the clean symbol before noise), `x` (N×d symbol-spaced taps) and `target` (held symbol), plus `dt`.
- Baselines (test split):

| Method | Test MSE | Test SER |
|---|---:|---:|
| Unequalized (sign of r at target delay) | n/a | 0.4585 |
| Wiener (closed-form MMSE from sample autocorrelation) | 0.1302 | 0.00488 |
| LMS (one pass from w=0, μ=0.01) | 0.1309 | 0.00488 |

### 2. `lasso` and `lasso_dyn` (`lasso.py`)

- Dictionary: `A ∈ R^{16×32}`, i.i.d. Gaussian entries (seed 0), unit-norm columns.
- Ground truth: 3 or 4 nonzeros per code, amplitudes U(0.5, 1.5) with random sign. Measurements `x = A z + N(0, 0.02²)`.
- Target: `z_λ(x)` with λ = 0.1, computed by FISTA in float64 for 5000 iterations from zero. The KKT residual is checked during `build()` and must be below 1e-6. Measured max KKT residual is about 1e-8.
- Input: `d = 16`. Output: `k = 32`, normalized with one global scalar mean/std (`y_mean`, `y_std`). The raw codes are also stored in `A`.
- Splits: 16k train, 4k val, 8k test. The LASSO baselines are `ista(x, A, lam, K)` and `fista(x, A, lam, K)` (batched torch, step 1/‖A‖²), started from zero.
- `make_dynamic_stream(T, dt, seed, drift_rate)`: atoms p and q rotate with slow amplitude modulation, atom r fades in and out, plus measurement noise. Returns `t`, `x`, `z_star` (exact LASSO code per sample) and `z_true`.
- Baselines (test RMSE vs exact z_λ, raw units; normalized values are in the manifest):

| K | ISTA | FISTA |
|---:|---:|---:|
| 5 | 0.1919 | 0.1812 |
| 10 | 0.1658 | 0.1301 |
| 20 | 0.1303 | 0.0546 |
| 50 | 0.0719 | 0.00828 |
| 100 | 0.0362 | 0.00180 |

### 3. `heat1d` (`heat1d.py`)

- PDE: `−(κ(s) u′)′ + 10·u³ = f(s)` on (0,1), `u(0)=u(1)=0`. κ is positive, so the operator is monotone and the solution is unique.
- Input `x ∈ R^8`: `a ∈ R^3` gives `log κ = Σ a_m sin(mπs)`, and `b ∈ R^5` gives `f = Σ b_m sin(mπs)`.
- Target `y ∈ R^16`: `u` at `s = p/17`, `p = 1..16`.
- Solver: second-order finite differences on 272 cells (271 unknowns), damped Newton with banded solves.
- ID splits: `a ~ U(-1,1)`, `b ~ U(-4,4)`, with 8k train, 2k val, 4k test.
- OOD test (`X_test_ood`, `y_test_ood` in the same npz): `a ~ U(-2.5,2.5)`, `b ~ U(-8,8)`, 4k samples.
- Stopping rule: relative residual `max|R| / scale ≤ 1e-10`, where `scale = max(1, max|κ·Δu|/h², max|f|)`. The first version used an absolute 1e-10 and failed on one OOD sample. The float64 floor for κ up to e^24 sits above that absolute value.
- Conditioning (2-norm condition number of the dense linearized operator `K + 30·diag(u²)` at the solution):

| Split | Median | 95th pct | Max |
|---|---:|---:|---:|
| ID test | 6.56e4 | 1.50e5 | 2.74e5 |
| OOD test | 2.16e5 | 1.80e6 | 6.74e6 |

The OOD split is about 3 times worse at the median, and about 25 times worse at the max.

### Tests

`bench/test_equilibrium_benchmarks.py` contains 17 tests. All pass (`python -m pytest bench/test_equilibrium_benchmarks.py -q`, 104 s). They cover:

- regeneration matches stored hashes for each benchmark, and the stored `.npz` file hashes match the manifest
- shapes and the loader contract, with legacy datasets still loading
- the LASSO KKT check, and FISTA error falling with K
- heat residuals for ID and OOD samples, and conditioning recorded in the manifest
- Wiener beating the unequalized decision and LMS
- stream functions running, with finite and bounded differences

The `rmse_raw` round-trip test is weak: it only checks that a value is zero when prediction equals truth.


## Equilibrium-benchmark baselines

`baselines_equilibrium.py` writes `results/equilibrium_baselines.json`; logs are `results/eqb_<dataset>.log`. Settings: AdamW (weight decay 1e-4), cosine LR to zero, Huber(δ=1) on normalized targets, batch 256, 300 epochs (not reduced). Seed-0 selection over lr {0.003, 0.01} × act {tanh, SiLU}; LISTA selects lr only. Seeds 0–2 for the selected config. Equal-parameter MLPs are matched to CMOSMonDEQ(d, n, out) for n ∈ {16, 32, 64}, with 1- and 2-hidden-layer options. The 2-layer n=16 options for lms_eq (694 vs 721 params) and heat1d (936 vs 960) miss the 2% target. Test RMSE is the mean over seeds 0–2, in raw units. Mismatch: exp(σN(0,1)) per weight entry, 20 dies. Each die is evaluated before and after a last-layer ridge refit on 512 train samples (λ=1e-2).

Test RMSE raw (mean of seeds 0–2 for MLPs; ridge and LISTA are single runs for the reported config):

| Dataset | Model | Params | Test RMSE raw | Extra |
|---|---|---:|---:|---|
| lms_eq | Ridge (λ=10) | 10 | 0.3609 | SER n/a |
| lms_eq | MLP n=16, 1 hidden [65] | 716 | 0.07267 | SER 0.00137 |
| lms_eq | MLP n=16, 2 hidden [21,21] | 694 | 0.06863 | SER 0.00117 |
| lms_eq | MLP n=32, 1 hidden [224] | 2465 | 0.06875 | SER 0.00125 |
| lms_eq | MLP n=32, 2 hidden [44,44] | 2465 | 0.05076 | SER 0.00096 |
| lms_eq | MLP n=64, 1 hidden [820] | 9021 | 0.06839 | SER 0.00117 |
| lms_eq | MLP n=64, 2 hidden [89,89] | 8990 | 0.04505 | SER 0.00058 |
| lasso | Ridge (λ=0.1) | 544 | 0.2051 | |
| lasso | MLP n=16, 1 hidden [27] | 1355 | 0.1629 | |
| lasso | MLP n=16, 2 hidden [19,19] | 1343 | 0.2084 | |
| lasso | MLP n=32, 1 hidden [75] | 3707 | 0.1181 | |
| lasso | MLP n=32, 2 hidden [41,41] | 3763 | 0.0954 | |
| lasso | MLP n=64, 1 hidden [234] | 11498 | 0.1045 | |
| lasso | MLP n=64, 2 hidden [85,85] | 11507 | 0.0752 | |
| lasso | LISTA K=5 | 1541 | 0.0406 | ISTA-5 0.1919, FISTA-5 0.1812 |
| lasso | LISTA K=10 | 1546 | 0.0248 | ISTA-10 0.1658, FISTA-10 0.1301 |
| lasso | LISTA K=20 | 1556 | 0.0165 | ISTA-20 0.1303, FISTA-20 0.0546 |
| heat1d | Ridge (λ=1e-6) | 144 | 0.0815 | OOD 0.3421 |
| heat1d | MLP n=16, 1 hidden [38] | 966 | 0.00474 | OOD 0.1549 |
| heat1d | MLP n=16, 2 hidden [20,20] | 936 | 0.00388 | OOD 0.1374 |
| heat1d | MLP n=32, 1 hidden [116] | 2916 | 0.00219 | OOD 0.1325 |
| heat1d | MLP n=32, 2 hidden [43,43] | 2983 | 0.00161 | OOD 0.1196 |
| heat1d | MLP n=64, 1 hidden [397] | 9941 | 0.00162 | OOD 0.1242 |
| heat1d | MLP n=64, 2 hidden [87,87] | 9847 | 0.00089 | OOD 0.1127 |

The lms_eq ridge result matches the Wiener MSE in the manifest (0.1302, so RMSE 0.361), which checks the linear-solve path. The LISTA values are not compute-matched to ISTA/FISTA: LISTA learns its matrices and per-layer thresholds from 16k labeled samples.

Mismatch on the n=32-budget 2-hidden-layer MLP, weights only, test RMSE raw, mean over 20 dies (before refit / after refit):

| Dataset | σ=0.07 | σ=0.116 | σ=0.15 | σ=0.20 |
|---|---|---|---|---|
| lms_eq [44,44] | 0.273 / 0.059 | 0.454 / 0.080 | 0.595 / 0.096 | 0.816 / 0.119 |
| lasso [41,41] | 0.156 / 0.109 | 0.227 / 0.122 | 0.286 / 0.134 | 0.377 / 0.151 |
| heat1d [43,43] | 0.0102 / 0.0028 | 0.0172 / 0.0041 | 0.0228 / 0.0052 | 0.0323 / 0.0069 |

Weights+biases gives similar values, and per-die median and worst case are in the JSON.
