# Per-die calibration ladder: measured baseline and experiment status

## Question and protocol

This experiment asks how many per-die trim controls are needed to recover a fixed-device-mismatch equilibrium network, with trim wiring/codes treated as costly. Calibration is a one-time tester operation on each die, not chip-in-the-loop training: apply `N_cal` validation examples, read the chip outputs (optionally with measurement noise), and fit settings using only those inputs/outputs plus the nominal model. Test-split targets are never used for fitting. The emulator follows `runs/mm_diag/readout_recal.py`: fixed lognormal mismatch factors are applied to crossbar weights, leak, input projection `U`, and readout. The equilibrium is solved on the emulated device and predictions are scored in raw target units.

A trim is a `k`-bit code for multiplicative gain over `±R` or an additive node bias. Quantization and fit error remain after trim. Readout least-squares fitting is continuous in the measured baseline below; therefore its bit count is intentionally `not measured` (the requested 6-/8-bit quantized variants remain to be evaluated). For `n=21,d=4`, readout plus bias and optional skip controls cost `n + 1 + d = 26` analog/digital values (the current nominal checkpoint has no skip, so 22 coefficients). The L2/L3 nonlinear fits and L4 sensitivity-ranked allocation require separate implementations and are not represented by invented results in this report.

For L4 the requested first-order allocation objective is `Σ s_k² σ_res,k²`, with `σ_res(k)=(2R/2^k)/√12`, `R=3σ`, `k=0..5`; greedy bit assignment is subject to total budget `B={0,64,128,256,512,1024,2048}`. The optional 0.5% gain-measurement noise would add residual variance for each selected trim. This is a modeled sensitivity bound, not a measured network RMSE, and requires a per-OTA test mode to obtain gain measurements. The stated component count formula `n²+n·d+n+n+d` evaluates to 571 for `n=21,d=4` (441 W + 84 U + 21 leak + 21 readout + 4 skip), not the stated approximate 570. OTA group labels should distinguish crossbar W, leak, U, and output readout; do not claim group assignments until the sensitivities are computed.

## Measured results available

Ten-die, 256-example results already present in the workspace for `σ=0.116`:

| Checkpoint | Level | codes | bits | mean raw RMSE | worst raw RMSE |
|---|---|---:|---:|---:|---:|
| nominal-trained `u_lr01_seed0` | L0, no trims | 0 | 0 | 72.60 | 168.47 |
| nominal-trained `u_lr01_seed0` | L1, continuous readout refit | 22 | — | 9.96 | 19.81 |
| mismatch-aware `s0.116_m0.25` | L0, no trims | 0 | 0 | 51.58 | 91.45 |
| mismatch-aware `s0.116_m0.25` | L1, continuous readout refit | 22 | — | 7.91 | 10.76 |

The nominal test RMSEs without mismatch are 0.612 and 6.276, respectively. These L0/L1 rows are from pre-existing `readout_recal.py` result JSONs. They demonstrate substantial improvement from readout refit but do not approach either requested absolute target (`<2`, or the stricter `<1.27`) in the reported means or worst die. L1 is not bit-quantized.

The script `runs/calib/calibration_ladder.py` reproduces L0/L1, supports a small smoke test, and writes per-die JSON records under `runs/calib/`. The smoke test (`N_cal=16`, one die, nominal-trained checkpoint, `σ=.116`) ran successfully: L0 60.868 and L1 52.354 raw RMSE. Four full 10-die jobs were launched for both checkpoints and both requested sigmas; their JSON/log outputs are in `runs/calib/` when complete. These runs cover L0/L1 only.

## Decision / limits

No minimal-code scheme meeting `<2` or `<1.27` is established by the available measurements. L1 alone (22 continuous coefficients, or 6-/8-bit variants not yet measured) is insufficient. It would be misleading to recommend L2/L3/L4 without carrying out their measured-output-only optimization and test-set evaluation. In particular, L4's per-OTA measurement assumption is a substantial test-mode hardware cost that must be included in any area recommendation. The requested two-sigma L2/L3/L4 Pareto tables and group-wise sensitivity allocations remain unmeasured; this report is a transparent partial result rather than a claim of a completed ladder.
