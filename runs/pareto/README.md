# Yield-vs-accuracy Pareto sweep (Claim 1, Step 1B)

Everything below is produced by `runs/pareto/aggregate.py` from the 108 finished
runs of `runs/pareto/launch.py` (round 1: sections 1-11) and the 93 runs of
`runs/pareto/launch_r2.py` (round 2: section 12) and is stored machine-readable
in `runs/pareto/summary.json`.  All entries are a mean +- population std over
the three seeds (0, 1, 2) unless stated otherwise.

**Short answer: arm Y (yield-certified training with learnable per-unit margin)
is the only arm that is *certified*, but it does _not_ Pareto-dominate arm U.**
On `friedman2` and `lms_eq` arm U is strictly better at every operating point
that matters; on `lasso` the uniform-margin arm has no feasible operating point
at all (yield 0.000 everywhere) and arm Y is the only usable arm.  See section 11.

**Round 2 (section 12): fine-tuning the accurate arm-U checkpoint with the
yield objective removes most of arm Y's accuracy penalty (friedman2 RMSE
8.49 -> 2.79-4.40, lms_eq 0.1405 -> 0.0492-0.0507 at empirical yield 1.000) but
it does *not* recover the rigorous `split2` certificate, and no round-2 arm
Pareto-dominates arm U.**  The blocking reason is that the *differentiable
training surrogate* of the bound is 3.2-4.0x more conservative than the
rigorous post-hoc bound, so a model trained against the surrogate stops
short of the certificate.

## 1. Setup

| item | value |
|---|---|
| datasets | friedman2, lms_eq, lasso |
| hidden / threads | 32 / 4 |
| learning rate / epochs | 0.003 / 70 |
| seeds | 0, 1, 2 |
| arm U | uniform scalar margin m in {0.05, 0.1, 0.2, 0.35, 0.5, 0.75}, no yield penalty |
| arm Y | `--learn-margin --margin-min 0.01 --margin 0.1 --margin-l1 0.01 --yield-kind split --yield-sigma 0.116 --yield-delta {0.05,0.01,0.001} --yield-lambda {0.1,1.0}` |
| die evaluation | 1000 dies per sigma, sigma in {0.07, 0.116, 0.15, 0.20}, mismatch components W+leak, per-die readout refit, Newton cap 40, 2000 test samples |
| post-hoc certificate kinds | split2, split, gaussian_taylor, worstcase_spectral, gauss_proxy |
| certificate used for the "certified" flags | `split2` (rigorous, and tighter than `split`) |

### How a certificate is read

`cmos_mondeq/yield_bound.py` provides

* `phi(model, sigma, delta, kind)` -> `Phi`, the certified perturbation threshold;
* `yield_margin(model, sigma, delta, kind)` -> `lambda_min(M_bar) - Phi`, the *certificate slack*.

By Theorem 1 of `docs/icml_mondeq/theory_thm1.md` the model is **certified** at
`(sigma, delta)` iff the slack is `> 0`; the certificate then guarantees
`Pr[lambda_min(M_die) > 0] >= 1 - delta`.  All certificates in this README are
recomputed *post hoc* from the saved checkpoints (`runs/pareto/ckpt/*.pt`) with
`leak_sigma = sigma`, i.e. the W-mismatch and leak-mismatch levels are tied
together.  A configuration is called *certified* below only when **all three
seeds** have a positive slack.

## 2. Headline numbers

Round-1 arms U and Y are described in section 1; the round-2 arms Y2a/Y2b/Y2c
are described in section 12.

| dataset | arm | best nominal test RMSE (raw) with empirical yield >= 0.99 @ sigma=0.116 | config | split2-certified @ sigma=0.116, delta=0.01? |
|---|---|---|---|---|
| friedman2 | U | 1.7508 +- 0.1811 | m0.2 | slack < 0 for every config |
| friedman2 | Y | 8.4916 +- 0.8081 | d0.05_l0.1 | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 |
| friedman2 | Y2a | 3.9308 +- 0.4055 | m0p2_d0.01_l0.01 | slack < 0 for every config |
| friedman2 | Y2b | 4.4028 +- 0.4258 | m0p2_d0.001_l0.1 | slack < 0 for every config |
| friedman2 | Y2c | 7.5743 +- 0.6647 | scratch_d0.01_l0.01 | scratch_d0.01_l0.01 |
| friedman2 | Y2d | 2.7914 +- 0.2445 | m0p2_d0.01_l0.1 | slack < 0 for every config |
| lasso | U | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lasso | Y | 0.1244 +- 0.0038 | d0.05_l0.1 | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 |
| lasso | Y2a | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lasso | Y2b | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lasso | Y2c | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lasso | Y2d | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lms_eq | U | 0.0477 +- 0.0004 | m0.2 | slack < 0 for every config |
| lms_eq | Y | 0.1405 +- 0.0069 | d0.05_l0.1 | d0.05_l0.1, d0.01_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 |
| lms_eq | Y2a | 0.0505 +- 0.0006 | m0p2_d0.01_l0.01 | slack < 0 for every config |
| lms_eq | Y2b | 0.0507 +- 0.0004 | m0p2_d0.01_l0.1 | slack < 0 for every config |
| lms_eq | Y2c | 0.0637 +- 0.0005 | scratch_d0.01_l0.01 | slack < 0 for every config |
| lms_eq | Y2d | 0.0492 +- 0.0004 | m0p2_d0.01_l0.1 | slack < 0 for every config |

## 3. (a) / (b) Best nominal test RMSE with empirical yield >= 0.99

### (a/b) sigma = 0.116

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.2 | 1.7508 +- 0.1811 | 0.00463 +- 0.00048 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 3.9308 +- 0.4055 | 0.01039 +- 0.00107 | 1.000 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 4.4028 +- 0.4258 | 0.01164 +- 0.00113 | 1.000 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 2.7914 +- 0.2445 | 0.00738 +- 0.00065 | 1.000 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.2 | 0.0477 +- 0.0004 | 0.04771 +- 0.00042 | 0.999 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 | 0.0505 +- 0.0006 | 0.05046 +- 0.00061 | 1.000 |
| lms_eq | Y2b | m0p2_d0.01_l0.1 | 0.0507 +- 0.0004 | 0.05066 +- 0.00040 | 1.000 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.0637 +- 0.0005 | 0.06369 +- 0.00047 | 1.000 |
| lms_eq | Y2d | m0p2_d0.01_l0.1 | 0.0492 +- 0.0004 | 0.04924 +- 0.00041 | 1.000 |

### (a/b) sigma = 0.15

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 3.9308 +- 0.4055 | 0.01039 +- 0.00107 | 0.994 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 4.4028 +- 0.4258 | 0.01164 +- 0.00113 | 0.999 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 2.7914 +- 0.2445 | 0.00738 +- 0.00065 | 0.990 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 1.000 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.1 | 0.0563 +- 0.0005 | 0.05627 +- 0.00049 | 0.991 |
| lms_eq | Y2b | m0p2_d0.01_l1 | 0.0563 +- 0.0003 | 0.05627 +- 0.00028 | 1.000 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.0637 +- 0.0005 | 0.06369 +- 0.00047 | 0.998 |
| lms_eq | Y2d | (none reaches yield >= 0.99) | - | - | - |

### (a/b) sigma = 0.2

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | (none reaches yield >= 0.99) | - | - | - |
| friedman2 | Y2b | m0p2_d0.01_l1 | 10.4065 +- 1.5303 | 0.02751 +- 0.00405 | 0.999 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 0.996 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2d | (none reaches yield >= 0.99) | - | - | - |

## 4. (c) Smallest `split2`-certified (delta = 0.01) nominal test RMSE at sigma = 0.116

| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |
|---|---|---|---|---|
| friedman2 | U | m0.05 slack -0.505 (0/3 seeds); m0.1 slack -0.444 (0/3 seeds); m0.2 slack -0.346 (0/3 seeds); m0.35 slack -0.231 (0/3 seeds); m0.5 slack -0.172 (0/3 seeds); m0.75 slack -0.126 (0/3 seeds) | (none certified) | - |
| friedman2 | Y | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 8.4916 +- 0.8081 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 slack -0.270 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.255 (0/3 seeds) | (none certified) | - |
| friedman2 | Y2b | m0p2_d0.001_l0.1 slack -0.302 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.303 (0/3 seeds); m0p2_d0.01_l1 slack 0.227 (1/3 seeds); m0p2_d0.001_l1 slack -0.186 (0/3 seeds) | (none certified) | - |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 slack -0.295 (0/3 seeds) | (none certified) | - |
| lasso | U | m0.1 slack -3.750 (0/3 seeds); m0.2 slack -5.346 (0/3 seeds); m0.35 slack -6.692 (0/3 seeds); m0.05 slack -3.160 (0/3 seeds); m0.5 slack -8.275 (0/3 seeds); m0.75 slack -8.639 (0/3 seeds) | (none certified) | - |
| lasso | Y | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 | 0.1244 +- 0.0038 | 1.000 |
| lasso | Y2a | m0p05_d0.01_l0.01 slack -1.152 (0/3 seeds); m0p2_d0.01_l0.01 slack -1.368 (0/3 seeds); m0p2_d0.01_l0.1 slack -2.726 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.729 (0/3 seeds) | (none certified) | - |
| lasso | Y2b | m0p2_d0.01_l0.1 slack -3.062 (0/3 seeds); m0p2_d0.001_l0.1 slack -3.026 (0/3 seeds); m0p05_d0.001_l0.1 slack -1.530 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.553 (0/3 seeds); m0p05_d0.01_l1 slack -1.328 (0/3 seeds); m0p05_d0.001_l1 slack -1.322 (0/3 seeds); m0p2_d0.01_l1 slack -2.316 (0/3 seeds); m0p2_d0.001_l1 slack -2.310 (0/3 seeds) | (none certified) | - |
| lasso | Y2c | scratch_d0.01_l0.01 slack -0.597 (0/3 seeds) | (none certified) | - |
| lasso | Y2d | m0p2_d0.01_l0.1 slack -4.897 (0/3 seeds); m0p05_d0.01_l0.1 slack -2.869 (0/3 seeds) | (none certified) | - |
| lms_eq | U | m0.05 slack -0.724 (0/3 seeds); m0.1 slack -0.652 (0/3 seeds); m0.2 slack -0.601 (0/3 seeds); m0.35 slack -0.537 (0/3 seeds); m0.5 slack -0.592 (0/3 seeds); m0.75 slack -1.073 (0/3 seeds) | (none certified) | - |
| lms_eq | Y | d0.05_l0.1, d0.01_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 0.1405 +- 0.0069 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 slack -0.518 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.416 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2b | m0p2_d0.01_l0.1 slack -0.517 (0/3 seeds); m0p2_d0.001_l0.1 slack -0.514 (0/3 seeds); m0p2_d0.01_l1 slack -0.405 (0/3 seeds); m0p2_d0.001_l1 slack -0.402 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2c | scratch_d0.01_l0.01 slack -0.146 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2d | m0p2_d0.01_l0.1 slack -0.506 (0/3 seeds) | (none certified) | - |

### Where does arm U certify at all?

`split2` slack (mean over seeds, delta = 0.01) for every arm-U configuration and
every sigma.  Positive = certified.

| dataset | config | sigma=0.07 | sigma=0.116 | sigma=0.15 | sigma=0.2 |
|---|---|---|---|---|---|
| friedman2 | m0.05 | -0.279 | -0.505 | -0.696 | -0.984 |
| friedman2 | m0.1 | -0.221 | -0.444 | -0.617 | -0.887 |
| friedman2 | m0.2 | -0.127 | -0.346 | -0.511 | -0.764 |
| friedman2 | m0.35 | -0.005 | -0.231 | -0.396 | -0.642 |
| friedman2 | m0.5 | +0.091* | -0.172 | -0.365 | -0.653 |
| friedman2 | m0.75 | +0.218* | -0.126 | -0.377 | -0.751 |
| lasso | m0.05 | -1.887 | -3.160 | -4.085 | -5.467 |
| lasso | m0.1 | -2.228 | -3.750 | -4.854 | -6.503 |
| lasso | m0.2 | -3.144 | -5.346 | -6.928 | -9.280 |
| lasso | m0.35 | -3.907 | -6.692 | -8.702 | -11.693 |
| lasso | m0.5 | -4.819 | -8.275 | -10.773 | -14.487 |
| lasso | m0.75 | -4.946 | -8.639 | -11.296 | -15.232 |
| lms_eq | m0.05 | -0.411 | -0.724 | -0.973 | -1.357 |
| lms_eq | m0.1 | -0.347 | -0.652 | -0.883 | -1.245 |
| lms_eq | m0.2 | -0.282 | -0.601 | -0.838 | -1.198 |
| lms_eq | m0.35 | -0.183 | -0.537 | -0.796 | -1.187 |
| lms_eq | m0.5 | -0.156 | -0.592 | -0.911 | -1.391 |
| lms_eq | m0.75 | -0.350 | -1.073 | -1.610 | -2.387 |

`*` = certified for all three seeds.  No arm-U configuration is certified at any
`sigma >= 0.116` on any dataset; on `friedman2` only `m = 0.5` and `m = 0.75`
certify at `sigma = 0.07`.  Every arm-Y configuration is certified at every sigma
and every delta, with the single exception of `lms_eq d=0.001 lambda=0.1`,
which certifies for 2 of 3 seeds.

## 5. (d) Does arm Y Pareto-dominate arm U?

A configuration `a` dominates `b` when it has a **higher** empirical yield and a
**lower** nominal test RMSE (raw) than `b`.

### sigma = 0.07

| dataset | arm | config | empirical yield | test RMSE (raw) | dominated by the other arm? |
|---|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.113 | 1.3899 | no |
| friedman2 | U | m0.1 | 0.978 | 1.4781 | no |
| friedman2 | U | m0.2 | 1.000 | 1.7508 | no |
| friedman2 | U | m0.35 | 1.000 | 2.2376 | no |
| friedman2 | U | m0.5 | 1.000 | 2.6094 | no |
| friedman2 | U | m0.75 | 1.000 | 3.1525 | no |
| friedman2 | Y | d0.001_l0.1 | 1.000 | 10.0273 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.001_l1 | 1.000 | 13.4752 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l0.1 | 1.000 | 9.2623 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l1 | 1.000 | 11.5846 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l0.1 | 1.000 | 8.4916 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l1 | 1.000 | 11.3212 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lasso | U | m0.05 | 0.000 | 0.0521 | no |
| lasso | U | m0.1 | 0.000 | 0.0428 | no |
| lasso | U | m0.2 | 0.000 | 0.0512 | no |
| lasso | U | m0.35 | 0.000 | 0.0517 | no |
| lasso | U | m0.5 | 0.002 | 0.0560 | no |
| lasso | U | m0.75 | 0.068 | 0.0615 | no |
| lasso | Y | d0.001_l0.1 | 1.000 | 0.1360 | no |
| lasso | Y | d0.001_l1 | 1.000 | 0.1351 | no |
| lasso | Y | d0.01_l0.1 | 1.000 | 0.1288 | no |
| lasso | Y | d0.01_l1 | 1.000 | 0.1296 | no |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 | no |
| lasso | Y | d0.05_l1 | 1.000 | 0.1251 | no |
| lms_eq | U | m0.05 | 0.097 | 0.0433 | no |
| lms_eq | U | m0.1 | 0.985 | 0.0452 | no |
| lms_eq | U | m0.2 | 1.000 | 0.0477 | no |
| lms_eq | U | m0.35 | 1.000 | 0.0532 | no |
| lms_eq | U | m0.5 | 1.000 | 0.0603 | no |
| lms_eq | U | m0.75 | 1.000 | 0.0800 | no |
| lms_eq | Y | d0.001_l0.1 | 1.000 | 0.1606 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.001_l1 | 1.000 | 0.1731 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.01_l0.1 | 1.000 | 0.1517 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.01_l1 | 1.000 | 0.1688 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.05_l0.1 | 1.000 | 0.1405 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.05_l1 | 1.000 | 0.1650 | yes, by m0.2, m0.35, m0.5, m0.75 |

Pareto front over **both** arms (higher yield, lower RMSE):

| dataset | arm | config | empirical yield | test RMSE (raw) |
|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.113 | 1.3899 |
| friedman2 | U | m0.1 | 0.978 | 1.4781 |
| friedman2 | U | m0.2 | 1.000 | 1.7508 |
| lasso | U | m0.1 | 0.000 | 0.0428 |
| lasso | U | m0.5 | 0.002 | 0.0560 |
| lasso | U | m0.75 | 0.068 | 0.0615 |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 |
| lms_eq | U | m0.05 | 0.097 | 0.0433 |
| lms_eq | U | m0.1 | 0.985 | 0.0452 |
| lms_eq | U | m0.2 | 1.000 | 0.0477 |

### sigma = 0.116

| dataset | arm | config | empirical yield | test RMSE (raw) | dominated by the other arm? |
|---|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 | no |
| friedman2 | U | m0.1 | 0.289 | 1.4781 | no |
| friedman2 | U | m0.2 | 1.000 | 1.7508 | no |
| friedman2 | U | m0.35 | 1.000 | 2.2376 | no |
| friedman2 | U | m0.5 | 1.000 | 2.6094 | no |
| friedman2 | U | m0.75 | 1.000 | 3.1525 | no |
| friedman2 | Y | d0.001_l0.1 | 1.000 | 10.0273 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.001_l1 | 1.000 | 13.4752 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l0.1 | 1.000 | 9.2623 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l1 | 1.000 | 11.5846 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l0.1 | 1.000 | 8.4916 | yes, by m0.2, m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l1 | 1.000 | 11.3212 | yes, by m0.2, m0.35, m0.5, m0.75 |
| lasso | U | m0.05 | 0.000 | 0.0521 | no |
| lasso | U | m0.1 | 0.000 | 0.0428 | no |
| lasso | U | m0.2 | 0.000 | 0.0512 | no |
| lasso | U | m0.35 | 0.000 | 0.0517 | no |
| lasso | U | m0.5 | 0.000 | 0.0560 | no |
| lasso | U | m0.75 | 0.000 | 0.0615 | no |
| lasso | Y | d0.001_l0.1 | 1.000 | 0.1360 | no |
| lasso | Y | d0.001_l1 | 1.000 | 0.1351 | no |
| lasso | Y | d0.01_l0.1 | 1.000 | 0.1288 | no |
| lasso | Y | d0.01_l1 | 1.000 | 0.1296 | no |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 | no |
| lasso | Y | d0.05_l1 | 1.000 | 0.1251 | no |
| lms_eq | U | m0.05 | 0.000 | 0.0433 | no |
| lms_eq | U | m0.1 | 0.205 | 0.0452 | no |
| lms_eq | U | m0.2 | 0.999 | 0.0477 | no |
| lms_eq | U | m0.35 | 1.000 | 0.0532 | no |
| lms_eq | U | m0.5 | 1.000 | 0.0603 | no |
| lms_eq | U | m0.75 | 1.000 | 0.0800 | no |
| lms_eq | Y | d0.001_l0.1 | 1.000 | 0.1606 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.001_l1 | 1.000 | 0.1731 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.01_l0.1 | 1.000 | 0.1517 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.01_l1 | 1.000 | 0.1688 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.05_l0.1 | 1.000 | 0.1405 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.05_l1 | 1.000 | 0.1650 | yes, by m0.35, m0.5, m0.75 |

Pareto front over **both** arms (higher yield, lower RMSE):

| dataset | arm | config | empirical yield | test RMSE (raw) |
|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 |
| friedman2 | U | m0.1 | 0.289 | 1.4781 |
| friedman2 | U | m0.2 | 1.000 | 1.7508 |
| lasso | U | m0.1 | 0.000 | 0.0428 |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 |
| lms_eq | U | m0.05 | 0.000 | 0.0433 |
| lms_eq | U | m0.1 | 0.205 | 0.0452 |
| lms_eq | U | m0.2 | 0.999 | 0.0477 |
| lms_eq | U | m0.35 | 1.000 | 0.0532 |

### sigma = 0.15

| dataset | arm | config | empirical yield | test RMSE (raw) | dominated by the other arm? |
|---|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 | no |
| friedman2 | U | m0.1 | 0.025 | 1.4781 | no |
| friedman2 | U | m0.2 | 0.985 | 1.7508 | no |
| friedman2 | U | m0.35 | 1.000 | 2.2376 | no |
| friedman2 | U | m0.5 | 1.000 | 2.6094 | no |
| friedman2 | U | m0.75 | 1.000 | 3.1525 | no |
| friedman2 | Y | d0.001_l0.1 | 1.000 | 10.0273 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.001_l1 | 1.000 | 13.4752 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l0.1 | 1.000 | 9.2623 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l1 | 1.000 | 11.5846 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l0.1 | 1.000 | 8.4916 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l1 | 1.000 | 11.3212 | yes, by m0.35, m0.5, m0.75 |
| lasso | U | m0.05 | 0.000 | 0.0521 | no |
| lasso | U | m0.1 | 0.000 | 0.0428 | no |
| lasso | U | m0.2 | 0.000 | 0.0512 | no |
| lasso | U | m0.35 | 0.000 | 0.0517 | no |
| lasso | U | m0.5 | 0.000 | 0.0560 | no |
| lasso | U | m0.75 | 0.000 | 0.0615 | no |
| lasso | Y | d0.001_l0.1 | 1.000 | 0.1360 | no |
| lasso | Y | d0.001_l1 | 1.000 | 0.1351 | no |
| lasso | Y | d0.01_l0.1 | 1.000 | 0.1288 | no |
| lasso | Y | d0.01_l1 | 1.000 | 0.1296 | no |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 | no |
| lasso | Y | d0.05_l1 | 1.000 | 0.1251 | no |
| lms_eq | U | m0.05 | 0.000 | 0.0433 | no |
| lms_eq | U | m0.1 | 0.008 | 0.0452 | no |
| lms_eq | U | m0.2 | 0.955 | 0.0477 | no |
| lms_eq | U | m0.35 | 1.000 | 0.0532 | no |
| lms_eq | U | m0.5 | 1.000 | 0.0603 | no |
| lms_eq | U | m0.75 | 0.999 | 0.0800 | no |
| lms_eq | Y | d0.001_l0.1 | 0.991 | 0.1606 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.001_l1 | 1.000 | 0.1731 | yes, by m0.35 |
| lms_eq | Y | d0.01_l0.1 | 1.000 | 0.1517 | yes, by m0.35 |
| lms_eq | Y | d0.01_l1 | 1.000 | 0.1688 | yes, by m0.35 |
| lms_eq | Y | d0.05_l0.1 | 1.000 | 0.1405 | yes, by m0.35 |
| lms_eq | Y | d0.05_l1 | 1.000 | 0.1650 | yes, by m0.35 |

Pareto front over **both** arms (higher yield, lower RMSE):

| dataset | arm | config | empirical yield | test RMSE (raw) |
|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 |
| friedman2 | U | m0.1 | 0.025 | 1.4781 |
| friedman2 | U | m0.2 | 0.985 | 1.7508 |
| friedman2 | U | m0.35 | 1.000 | 2.2376 |
| lasso | U | m0.1 | 0.000 | 0.0428 |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 |
| lms_eq | U | m0.05 | 0.000 | 0.0433 |
| lms_eq | U | m0.1 | 0.008 | 0.0452 |
| lms_eq | U | m0.2 | 0.955 | 0.0477 |
| lms_eq | U | m0.35 | 1.000 | 0.0532 |

### sigma = 0.2

| dataset | arm | config | empirical yield | test RMSE (raw) | dominated by the other arm? |
|---|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 | no |
| friedman2 | U | m0.1 | 0.000 | 1.4781 | no |
| friedman2 | U | m0.2 | 0.701 | 1.7508 | no |
| friedman2 | U | m0.35 | 1.000 | 2.2376 | no |
| friedman2 | U | m0.5 | 1.000 | 2.6094 | no |
| friedman2 | U | m0.75 | 1.000 | 3.1525 | no |
| friedman2 | Y | d0.001_l0.1 | 1.000 | 10.0273 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.001_l1 | 1.000 | 13.4752 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l0.1 | 1.000 | 9.2623 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.01_l1 | 1.000 | 11.5846 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l0.1 | 1.000 | 8.4916 | yes, by m0.35, m0.5, m0.75 |
| friedman2 | Y | d0.05_l1 | 1.000 | 11.3212 | yes, by m0.35, m0.5, m0.75 |
| lasso | U | m0.05 | 0.000 | 0.0521 | no |
| lasso | U | m0.1 | 0.000 | 0.0428 | no |
| lasso | U | m0.2 | 0.000 | 0.0512 | no |
| lasso | U | m0.35 | 0.000 | 0.0517 | no |
| lasso | U | m0.5 | 0.000 | 0.0560 | no |
| lasso | U | m0.75 | 0.000 | 0.0615 | no |
| lasso | Y | d0.001_l0.1 | 1.000 | 0.1360 | no |
| lasso | Y | d0.001_l1 | 1.000 | 0.1351 | no |
| lasso | Y | d0.01_l0.1 | 1.000 | 0.1288 | no |
| lasso | Y | d0.01_l1 | 1.000 | 0.1296 | no |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 | no |
| lasso | Y | d0.05_l1 | 1.000 | 0.1251 | no |
| lms_eq | U | m0.05 | 0.000 | 0.0433 | no |
| lms_eq | U | m0.1 | 0.000 | 0.0452 | no |
| lms_eq | U | m0.2 | 0.372 | 0.0477 | no |
| lms_eq | U | m0.35 | 0.996 | 0.0532 | no |
| lms_eq | U | m0.5 | 0.996 | 0.0603 | no |
| lms_eq | U | m0.75 | 0.985 | 0.0800 | no |
| lms_eq | Y | d0.001_l0.1 | 0.940 | 0.1606 | yes, by m0.35, m0.5, m0.75 |
| lms_eq | Y | d0.001_l1 | 1.000 | 0.1731 | no |
| lms_eq | Y | d0.01_l0.1 | 1.000 | 0.1517 | no |
| lms_eq | Y | d0.01_l1 | 1.000 | 0.1688 | no |
| lms_eq | Y | d0.05_l0.1 | 1.000 | 0.1405 | no |
| lms_eq | Y | d0.05_l1 | 1.000 | 0.1650 | no |

Pareto front over **both** arms (higher yield, lower RMSE):

| dataset | arm | config | empirical yield | test RMSE (raw) |
|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 |
| friedman2 | U | m0.1 | 0.000 | 1.4781 |
| friedman2 | U | m0.2 | 0.701 | 1.7508 |
| friedman2 | U | m0.35 | 1.000 | 2.2376 |
| lasso | U | m0.1 | 0.000 | 0.0428 |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 |
| lms_eq | U | m0.05 | 0.000 | 0.0433 |
| lms_eq | U | m0.2 | 0.372 | 0.0477 |
| lms_eq | U | m0.35 | 0.996 | 0.0532 |
| lms_eq | U | m0.5 | 0.996 | 0.0603 |
| lms_eq | Y | d0.05_l0.1 | 1.000 | 0.1405 |

## 6. (e) How does arm Y allocate the margin?

Per-unit quantities are pooled over the 18 runs of each arm (6 configs x 3
seeds); correlations are averaged **within** a run (the margin is constant
inside an arm-U run, so arm-U correlations are undefined by construction).

| quantity | friedman2 | lasso | lms_eq |
|---|---|---|---|
| arm U: swept margins (m_i constant inside a run) | {0.05, 0.1, 0.2, 0.35, 0.5, 0.75} | {0.05, 0.1, 0.2, 0.35, 0.5, 0.75} | {0.05, 0.1, 0.2, 0.35, 0.5, 0.75} |
| arm Y: min m_i / mean m_i / max m_i | 0.0706 / 0.1582 / 0.5889 | 0.0804 / 0.1376 / 0.2885 | 0.1032 / 0.1638 / 0.6766 |
| arm Y: CV of m_i (within run) | 0.255 +- 0.175 | 0.087 +- 0.021 | 0.158 +- 0.116 |
| arm Y: m_i / mean(m) spread (min .. max) | 0.45 .. 3.72 | 0.58 .. 2.10 | 0.63 .. 4.13 |
| arm Y: gamma min / mean / max | 0.135 / 0.333 / 0.448 | 0.292 / 0.396 / 0.619 | 0.157 / 0.429 / 0.608 |
| arm U: gamma min / mean / max | 0.369 / 0.454 / 0.531 | 0.204 / 0.302 / 0.690 | 0.277 / 0.476 / 0.610 |
| arm Y: abs(W_ii) mean / max | 0.935 / 1.376 | 0.844 / 1.095 | 0.667 / 1.347 |
| arm U: abs(W_ii) mean / max | 0.249 / 0.718 | 3.554 / 10.096 | 0.289 / 2.441 |
| arm Y: lambda_min(nominal operator) | 1.267 +- 0.173 | 1.193 +- 0.127 | 1.071 +- 0.272 |
| arm U: lambda_min(nominal operator) | 0.325 +- 0.243 | 0.325 +- 0.243 | 0.325 +- 0.243 |
| arm Y: lambda_min(a^T a) | 0.959 +- 0.199 | 1.029 +- 0.100 | 0.817 +- 0.283 |
| arm U: lambda_min(a^T a) | 0.000 +- 0.000 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm Y: corr(m_i, r_i) Pearson / Spearman (within run) | 0.571 / 0.476 | 0.157 / 0.112 | 0.226 / 0.188 |
| arm Y: corr(m_i, gamma_i) (within run) | -0.550 | -0.157 | -0.286 |
| arm Y: corr(m_i, abs(W_ii)) (within run) | 0.549 | 0.153 | 0.208 |
| arm Y: corr(m_i, (a^T a)_ii) (within run) | -0.995 | -0.632 | -0.943 |
| arm Y: units with m_i >= r_i (rigorous per-unit requirement) | 0.7 % | 0.0 % | 1.4 % |
| arm Y: median m_i / r_i | 0.41 | 0.36 | 0.50 |

`r_i = z * sigma * sqrt(gamma_i^2 + (s_max W_ii)^2)` with `z = Phi^{-1}(1-delta/n) = 3.42`
(`delta = 0.01`, `n = 32`, `sigma = 0.116`) is the diagonal-only Gaussian requirement of
Theorem 1, i.e. the same expression the repo's differentiable surrogate uses.

## 7. (f) Yield phase transition (arm U)

* `empirical crossing` = the margin at which the seed-mean 1000-die yield of arm U
  crosses the level (linear interpolation over the swept margins).
* `split2 m*` = the margin at which the post-hoc `split2` certificate slack
  `lambda_min(M_bar) - Phi_split2` (`delta = 0.01`) becomes zero, with the margin
  treated as a free parameter of the *trained* arm-U weights (root search over
  m in [0.0, 0.25, 0.5, 0.75, 1.25], mean +- std over the 18 arm-U checkpoints).
* `diag-Gauss m*` = the diagonal-only Gaussian prediction
  `m* ~ z * sigma * max_i sqrt(gamma_i^2 + (s_max W_ii)^2)` with the union-bound
  quantile `z = Phi^{-1}(1 - delta/n)`, solved by a fixed point because `W_ii`
  itself depends on the margin.

### friedman2

| sigma | yield=0.5 crossing | yield=0.9 crossing | yield=0.99 crossing | split2 m* (delta=0.01) | diag-Gauss m* | split2 / 0.99-crossing | diag-Gauss / 0.99-crossing |
|---|---|---|---|---|---|---|---|
| 0.07 | 0.072 | 0.096 | 0.155 | 0.362 +- 0.071 | 0.147 +- 0.007 | 2.33x | 0.94x |
| 0.116 | 0.130 | 0.186 | 0.199 | 0.625 +- 0.164 | 0.228 +- 0.011 | 3.14x | 1.15x |
| 0.15 | 0.149 | 0.191 | 0.250 | 0.786 +- 0.160 | 0.285 +- 0.014 | 3.14x | 1.14x |
| 0.2 | 0.171 | 0.300 | 0.345 | 1.004 +- 0.043 | 0.367 +- 0.018 | 2.91x | 1.07x |

Arm-U empirical yield vs margin (seed mean):

| margin | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 |
|---|---|---|---|---|
| 0.05 | 0.113 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.978 | 0.289 | 0.025 | 0.000 |
| 0.2 | 1.000 | 1.000 | 0.985 | 0.701 |
| 0.35 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.5 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.75 | 1.000 | 1.000 | 1.000 | 1.000 |

### lasso

| sigma | yield=0.5 crossing | yield=0.9 crossing | yield=0.99 crossing | split2 m* (delta=0.01) | diag-Gauss m* | split2 / 0.99-crossing | diag-Gauss / 0.99-crossing |
|---|---|---|---|---|---|---|---|
| 0.07 | no crossing (m <= 0.75) | no crossing (m <= 0.75) | no crossing (m <= 0.75) | - | 1.898 +- 0.708 | - | - |
| 0.116 | no crossing (m <= 0.75) | no crossing (m <= 0.75) | no crossing (m <= 0.75) | - | 3.966 +- 1.478 | - | - |
| 0.15 | no crossing (m <= 0.75) | no crossing (m <= 0.75) | no crossing (m <= 0.75) | - | 6.352 +- 2.368 | - | - |
| 0.2 | no crossing (m <= 0.75) | no crossing (m <= 0.75) | no crossing (m <= 0.75) | - | 13.053 +- 4.865 | - | - |

Arm-U empirical yield vs margin (seed mean):

| margin | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 |
|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.2 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.35 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.5 | 0.002 | 0.000 | 0.000 | 0.000 |
| 0.75 | 0.068 | 0.000 | 0.000 | 0.000 |

### lms_eq

| sigma | yield=0.5 crossing | yield=0.9 crossing | yield=0.99 crossing | split2 m* (delta=0.01) | diag-Gauss m* | split2 / 0.99-crossing | diag-Gauss / 0.99-crossing |
|---|---|---|---|---|---|---|---|
| 0.07 | 0.073 | 0.095 | 0.132 | 0.612 +- 0.191 | 0.204 +- 0.092 | 4.64x | 1.55x |
| 0.116 | 0.137 | 0.187 | 0.199 | 0.992 +- 0.125 | 0.379 +- 0.210 | 4.99x | 1.91x |
| 0.15 | 0.152 | 0.194 | 0.317 | 1.155 +- 0.011 | 0.571 +- 0.350 | 3.64x | 1.80x |
| 0.2 | 0.231 | 0.327 | 0.349 | - | 1.088 +- 0.750 | - | 3.12x |

Arm-U empirical yield vs margin (seed mean):

| margin | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 |
|---|---|---|---|---|
| 0.05 | 0.097 | 0.000 | 0.000 | 0.000 |
| 0.1 | 0.985 | 0.205 | 0.008 | 0.000 |
| 0.2 | 1.000 | 0.999 | 0.955 | 0.372 |
| 0.35 | 1.000 | 1.000 | 1.000 | 0.996 |
| 0.5 | 1.000 | 1.000 | 1.000 | 0.996 |
| 0.75 | 1.000 | 1.000 | 0.999 | 0.985 |

## 8. Die-level accuracy (before / after the per-die readout refit)

Die-mean test RMSE (raw) over the 50 dies that are evaluated with an RMSE, at
sigma = 0.116.  The refit re-fits the readout on 512 calibration samples of the
same die; the columns are seed means.

| dataset | arm | config | nominal test RMSE | die RMSE (no refit) | die RMSE (after refit) |
|---|---|---|---|---|---|
| friedman2 | U | m0.05 | 1.3899 | 61.248 | 6.473 |
| friedman2 | U | m0.1 | 1.4781 | 55.438 | 4.808 |
| friedman2 | U | m0.2 | 1.7508 | 47.972 | 3.256 |
| friedman2 | U | m0.35 | 2.2376 | 42.974 | 3.423 |
| friedman2 | U | m0.5 | 2.6094 | 44.913 | 3.697 |
| friedman2 | U | m0.75 | 3.1525 | 48.829 | 4.495 |
| friedman2 | Y | d0.001_l0.1 | 10.0273 | 102.007 | 11.714 |
| friedman2 | Y | d0.001_l1 | 13.4752 | 108.547 | 12.688 |
| friedman2 | Y | d0.01_l0.1 | 9.2623 | 90.271 | 10.271 |
| friedman2 | Y | d0.01_l1 | 11.5846 | 101.532 | 11.341 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 | 82.028 | 9.396 |
| friedman2 | Y | d0.05_l1 | 11.3212 | 93.818 | 10.973 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 3.9308 | 42.754 | 4.476 |
| friedman2 | Y2a | m0p2_d0.01_l0.1 | 6.6911 | 42.086 | 5.596 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 4.4028 | 41.949 | 4.327 |
| friedman2 | Y2b | m0p2_d0.001_l1 | 11.4249 | 40.121 | 6.408 |
| friedman2 | Y2b | m0p2_d0.01_l0.1 | 4.4759 | 42.026 | 4.346 |
| friedman2 | Y2b | m0p2_d0.01_l1 | 10.4065 | 71.450 | 8.134 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 | 52.675 | 6.501 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 2.7914 | 46.545 | 3.673 |
| lasso | U | m0.05 | 0.0521 | 0.429 | 0.291 |
| lasso | U | m0.1 | 0.0428 | 0.448 | 0.307 |
| lasso | U | m0.2 | 0.0512 | 0.381 | 0.268 |
| lasso | U | m0.35 | 0.0517 | 0.374 | 0.272 |
| lasso | U | m0.5 | 0.0560 | 0.383 | 0.269 |
| lasso | U | m0.75 | 0.0615 | 0.276 | 0.205 |
| lasso | Y | d0.001_l0.1 | 0.1360 | 0.151 | 0.138 |
| lasso | Y | d0.001_l1 | 0.1351 | 0.151 | 0.138 |
| lasso | Y | d0.01_l0.1 | 0.1288 | 0.144 | 0.132 |
| lasso | Y | d0.01_l1 | 0.1296 | 0.146 | 0.133 |
| lasso | Y | d0.05_l0.1 | 0.1244 | 0.140 | 0.128 |
| lasso | Y | d0.05_l1 | 0.1251 | 0.142 | 0.129 |
| lasso | Y2a | m0p05_d0.01_l0.01 | 0.0460 | 0.324 | 0.235 |
| lasso | Y2a | m0p05_d0.01_l0.1 | 0.0566 | 9.779 | 6.816 |
| lasso | Y2a | m0p2_d0.01_l0.01 | 0.0479 | 0.244 | 0.165 |
| lasso | Y2a | m0p2_d0.01_l0.1 | 0.0561 | 0.274 | 0.206 |
| lasso | Y2b | m0p05_d0.001_l0.1 | 0.0554 | 0.249 | 0.193 |
| lasso | Y2b | m0p05_d0.001_l1 | 0.0638 | 0.211 | 0.168 |
| lasso | Y2b | m0p05_d0.01_l0.1 | 0.0557 | 0.367 | 0.257 |
| lasso | Y2b | m0p05_d0.01_l1 | 0.0635 | 0.184 | 0.147 |
| lasso | Y2b | m0p2_d0.001_l0.1 | 0.0551 | 0.333 | 0.238 |
| lasso | Y2b | m0p2_d0.001_l1 | 0.0646 | 0.169 | 0.125 |
| lasso | Y2b | m0p2_d0.01_l0.1 | 0.0550 | 0.509 | 0.328 |
| lasso | Y2b | m0p2_d0.01_l1 | 0.0644 | 0.160 | 0.121 |
| lasso | Y2c | scratch_d0.01_l0.01 | 0.0551 | 0.127 | 0.100 |
| lasso | Y2d | m0p05_d0.01_l0.1 | 0.0525 | 0.478 | 0.299 |
| lasso | Y2d | m0p2_d0.01_l0.1 | 0.0515 | 0.405 | 0.281 |
| lms_eq | U | m0.05 | 0.0433 | 0.200 | 0.046 |
| lms_eq | U | m0.1 | 0.0452 | 0.217 | 0.047 |
| lms_eq | U | m0.2 | 0.0477 | 0.239 | 0.051 |
| lms_eq | U | m0.35 | 0.0532 | 0.258 | 0.054 |
| lms_eq | U | m0.5 | 0.0603 | 0.265 | 0.062 |
| lms_eq | U | m0.75 | 0.0800 | 0.299 | 0.094 |
| lms_eq | Y | d0.001_l0.1 | 0.1606 | 0.233 | 0.145 |
| lms_eq | Y | d0.001_l1 | 0.1731 | 0.269 | 0.169 |
| lms_eq | Y | d0.01_l0.1 | 0.1517 | 0.252 | 0.146 |
| lms_eq | Y | d0.01_l1 | 0.1688 | 0.278 | 0.165 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 | 0.261 | 0.134 |
| lms_eq | Y | d0.05_l1 | 0.1650 | 0.283 | 0.161 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 | 0.0505 | 0.221 | 0.051 |
| lms_eq | Y2a | m0p2_d0.01_l0.1 | 0.0563 | 0.216 | 0.054 |
| lms_eq | Y2b | m0p2_d0.001_l0.1 | 0.0507 | 0.220 | 0.052 |
| lms_eq | Y2b | m0p2_d0.001_l1 | 0.0565 | 0.216 | 0.054 |
| lms_eq | Y2b | m0p2_d0.01_l0.1 | 0.0507 | 0.220 | 0.052 |
| lms_eq | Y2b | m0p2_d0.01_l1 | 0.0563 | 0.217 | 0.054 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.0637 | 0.270 | 0.061 |
| lms_eq | Y2d | m0p2_d0.01_l0.1 | 0.0492 | 0.235 | 0.051 |

## 9. Full per-dataset tables

### friedman2 - arm U (uniform scalar margin)

| margin | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.00367 +- 0.00067 | 1.3899 +- 0.2538 | 0.113 | 0.000 | 0.000 | 0.000 | -0.440/-0.505/-0.601 | 0.555 |
| 0.1 | 0.00391 +- 0.00037 | 1.4781 +- 0.1381 | 0.978 | 0.289 | 0.025 | 0.000 | -0.378/-0.444/-0.533 | 0.544 |
| 0.2 | 0.00463 +- 0.00048 | 1.7508 +- 0.1811 | 1.000 | 1.000 | 0.985 | 0.701 | -0.283/-0.346/-0.429 | 0.547 |
| 0.35 | 0.00591 +- 0.00037 | 2.2376 +- 0.1384 | 1.000 | 1.000 | 1.000 | 1.000 | -0.165/-0.231/-0.321 | 0.584 |
| 0.5 | 0.00690 +- 0.00032 | 2.6094 +- 0.1192 | 1.000 | 1.000 | 1.000 | 1.000 | -0.095/-0.172/-0.276 | 0.675 |
| 0.75 | 0.00833 +- 0.00027 | 3.1525 +- 0.1028 | 1.000 | 1.000 | 1.000 | 1.000 | -0.025/-0.126/-0.261 | 0.881 |

### friedman2 - arm Y (learnable per-unit margin + yield certificate)

| delta | lambda | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 0.1 | 0.02651 +- 0.00359 | 10.0273 +- 1.3566 | 1.000 | 1.000 | 1.000 | 1.000 | 1.071/1.024/0.967 | 0.397 | 0.107 / 0.147 / 0.419 |
| 0.001 | 1 | 0.03562 +- 0.00471 | 13.4752 +- 1.7818 | 1.000 | 1.000 | 1.000 | 1.000 | 1.177/1.128/1.069 | 0.423 | 0.169 / 0.220 / 0.283 |
| 0.01 | 0.1 | 0.02448 +- 0.00249 | 9.2623 +- 0.9404 | 1.000 | 1.000 | 1.000 | 1.000 | 0.893/0.854/0.805 | 0.333 | 0.083 / 0.128 / 0.365 |
| 0.01 | 1 | 0.03062 +- 0.00453 | 11.5846 +- 1.7148 | 1.000 | 1.000 | 1.000 | 1.000 | 0.994/0.953/0.903 | 0.357 | 0.150 / 0.178 / 0.217 |
| 0.05 | 0.1 | 0.02245 +- 0.00214 | 8.4916 +- 0.8081 | 1.000 | 1.000 | 1.000 | 1.000 | 0.769/0.732/0.686 | 0.313 | 0.072 / 0.119 / 0.372 |
| 0.05 | 1 | 0.02993 +- 0.00586 | 11.3212 +- 2.2152 | 1.000 | 1.000 | 1.000 | 1.000 | 0.860/0.823/0.778 | 0.317 | 0.133 / 0.156 / 0.196 |

### lasso - arm U (uniform scalar margin)

| margin | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.17412 +- 0.01459 | 0.0521 +- 0.0044 | 0.000 | 0.000 | 0.000 | 0.000 | -2.756/-3.160/-3.694 | 3.211 |
| 0.1 | 0.14321 +- 0.01019 | 0.0428 +- 0.0030 | 0.000 | 0.000 | 0.000 | 0.000 | -3.274/-3.750/-4.383 | 3.850 |
| 0.2 | 0.17104 +- 0.03712 | 0.0512 +- 0.0111 | 0.000 | 0.000 | 0.000 | 0.000 | -4.657/-5.346/-6.256 | 5.547 |
| 0.35 | 0.17291 +- 0.02140 | 0.0517 +- 0.0064 | 0.000 | 0.000 | 0.000 | 0.000 | -5.824/-6.692/-7.846 | 7.044 |
| 0.5 | 0.18733 +- 0.01054 | 0.0560 +- 0.0032 | 0.002 | 0.000 | 0.000 | 0.000 | -7.211/-8.275/-9.696 | 8.778 |
| 0.75 | 0.20554 +- 0.01582 | 0.0615 +- 0.0047 | 0.068 | 0.000 | 0.000 | 0.000 | -7.523/-8.639/-10.124 | 9.394 |

### lasso - arm Y (learnable per-unit margin + yield certificate)

| delta | lambda | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 0.1 | 0.45466 +- 0.01855 | 0.1360 +- 0.0055 | 1.000 | 1.000 | 1.000 | 1.000 | 0.975/0.929/0.872 | 0.399 | 0.098 / 0.120 / 0.148 |
| 0.001 | 1 | 0.45152 +- 0.01493 | 0.1351 +- 0.0045 | 1.000 | 1.000 | 1.000 | 1.000 | 1.071/1.027/0.976 | 0.375 | 0.157 / 0.193 / 0.268 |
| 0.01 | 0.1 | 0.43054 +- 0.01755 | 0.1288 +- 0.0053 | 1.000 | 1.000 | 1.000 | 1.000 | 0.805/0.759/0.701 | 0.398 | 0.088 / 0.103 / 0.129 |
| 0.01 | 1 | 0.43302 +- 0.01520 | 0.1296 +- 0.0045 | 1.000 | 1.000 | 1.000 | 1.000 | 0.890/0.849/0.800 | 0.349 | 0.142 / 0.164 / 0.195 |
| 0.05 | 0.1 | 0.41566 +- 0.01258 | 0.1244 +- 0.0038 | 1.000 | 1.000 | 1.000 | 1.000 | 0.679/0.632/0.572 | 0.411 | 0.083 / 0.096 / 0.113 |
| 0.05 | 1 | 0.41796 +- 0.01060 | 0.1251 +- 0.0032 | 1.000 | 1.000 | 1.000 | 1.000 | 0.767/0.727/0.677 | 0.352 | 0.129 / 0.149 / 0.176 |

### lms_eq - arm U (uniform scalar margin)

| margin | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.04332 +- 0.00185 | 0.0433 +- 0.0019 | 0.097 | 0.000 | 0.000 | 0.000 | -0.631/-0.724/-0.855 | 0.775 |
| 0.1 | 0.04515 +- 0.00078 | 0.0452 +- 0.0008 | 0.985 | 0.205 | 0.008 | 0.000 | -0.560/-0.652/-0.777 | 0.753 |
| 0.2 | 0.04771 +- 0.00042 | 0.0477 +- 0.0004 | 1.000 | 0.999 | 0.955 | 0.372 | -0.502/-0.601/-0.735 | 0.803 |
| 0.35 | 0.05316 +- 0.00056 | 0.0532 +- 0.0006 | 1.000 | 1.000 | 1.000 | 0.996 | -0.423/-0.537/-0.689 | 0.889 |
| 0.5 | 0.06032 +- 0.00180 | 0.0603 +- 0.0018 | 1.000 | 1.000 | 1.000 | 0.996 | -0.449/-0.592/-0.782 | 1.095 |
| 0.75 | 0.07996 +- 0.00313 | 0.0800 +- 0.0031 | 1.000 | 1.000 | 0.999 | 0.985 | -0.839/-1.073/-1.392 | 1.828 |

### lms_eq - arm Y (learnable per-unit margin + yield certificate)

| delta | lambda | test RMSE (norm) | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.001 | 0.1 | 0.16059 +- 0.00556 | 0.1606 +- 0.0056 | 1.000 | 1.000 | 0.991 | 0.940 | 0.609/0.571/0.523 | 0.306 | 0.123 / 0.162 / 0.270 |
| 0.001 | 1 | 0.17312 +- 0.01205 | 0.1731 +- 0.0121 | 1.000 | 1.000 | 1.000 | 1.000 | 1.095/1.051/0.996 | 0.377 | 0.156 / 0.200 / 0.242 |
| 0.01 | 0.1 | 0.15171 +- 0.00989 | 0.1517 +- 0.0099 | 1.000 | 1.000 | 1.000 | 1.000 | 0.771/0.735/0.690 | 0.303 | 0.117 / 0.160 / 0.403 |
| 0.01 | 1 | 0.16882 +- 0.01488 | 0.1688 +- 0.0149 | 1.000 | 1.000 | 1.000 | 1.000 | 0.908/0.872/0.827 | 0.309 | 0.141 / 0.167 / 0.193 |
| 0.05 | 0.1 | 0.14054 +- 0.00687 | 0.1405 +- 0.0069 | 1.000 | 1.000 | 1.000 | 1.000 | 0.651/0.612/0.562 | 0.320 | 0.110 / 0.144 / 0.268 |
| 0.05 | 1 | 0.16504 +- 0.01397 | 0.1650 +- 0.0140 | 1.000 | 1.000 | 1.000 | 1.000 | 0.772/0.740/0.701 | 0.272 | 0.128 / 0.150 / 0.169 |

## 10. Figures

![friedman2](pareto_friedman2.png)

![friedman2 refit](pareto_refit_friedman2.png)

![lasso](pareto_lasso.png)

![lasso refit](pareto_refit_lasso.png)

![lms_eq](pareto_lms_eq.png)

![lms_eq refit](pareto_refit_lms_eq.png)

## 11. Interpretation

### 11.1 What arm Y buys, and what it costs

Arm Y is the only arm that produces a **rigorous certificate**: with
`split2` at `delta = 0.01` every arm-Y configuration is certified at every
`sigma in {0.07, 0.116, 0.15, 0.2}` on all three datasets (one exception:
`lms_eq d=0.001 lambda=0.1` certifies for 2 of 3 seeds), and the empirical
1000-die yield is 1.000 everywhere.  The price is a **2.9-4.9x larger nominal
test RMSE**:

| dataset | best arm-U config @ yield>=0.99, sigma=0.116 | RMSE (raw) | best arm-Y config | RMSE (raw) | arm-Y penalty |
|---|---|---|---|---|---|
| friedman2 | m0.2 | 1.7508 | d0.05_l0.1 | 8.4916 | 4.9x |
| lasso | (no feasible config) | - | d0.05_l0.1 | 0.1244 | - |
| lms_eq | m0.2 | 0.0477 | d0.05_l0.1 | 0.1405 | 2.9x |

### 11.2 Does arm Y Pareto-dominate arm U?  No.

* **friedman2, sigma = 0.116**: arm U *dominates* arm Y - every arm-Y
  configuration is dominated by arm U at `m = 0.2, 0.35, 0.5, 0.75`
  (yield 1.000 vs 1.000, RMSE 1.75-3.15 vs 8.49-13.48).  The Pareto front
  consists of arm-U points only.
* **lms_eq, sigma = 0.116**: same picture - arm U dominates every arm-Y
  configuration (`m = 0.35, 0.5, 0.75`; RMSE 0.053-0.080 vs 0.141-0.173).
  At `sigma = 0.2` the picture is mixed: `m = 0.35` and `m = 0.5` reach
  yield 0.996 at RMSE 0.053-0.060, which dominates 1 of the 6 arm-Y points
  (`d=0.001 lambda=0.1`, yield 0.940); the two best arm-Y points
  (`d=0.05 lambda=0.1` and `d=0.01 lambda=0.1`) are strictly better in yield
  (1.000 vs 0.996) but 2.3-2.6x worse in RMSE, so they stay on the front.
* **lasso**: *neither* arm dominates.  Arm U has yield 0.000 at every swept
  margin and every sigma (its trained crossbar is enormous: mean |W_ii| = 3.55,
  max 10.1, so the mismatch destroys stability), while arm Y reaches yield
  1.000 at RMSE 0.124 vs 0.043.  The two arms sit on opposite ends of the
  front: arm U at (yield 0, RMSE 0.043), arm Y at (yield 1.000, RMSE 0.124).
  A uniform margin in {0.05 ... 0.75} simply cannot buy stability here, so
  arm Y is the only usable arm - but it does not dominate arm U in the
  Pareto sense because its RMSE is 2.9x larger.

So the correct statement is: **arm Y does not Pareto-dominate arm U anywhere.**
It dominates in the *yield* dimension exactly where the uniform-margin arm has
no feasible operating point (lasso, and the `sigma = 0.2` tail of lms_eq), and it
is dominated everywhere else.  What arm Y uniquely provides is the
**certificate**; what arm U uniquely provides is **accuracy**.

### 11.3 Why is arm Y so much less accurate?  The margin is not the mechanism.

The post-hoc operator statistics show that arm Y does **not** buy its stability
with the construction margin.  The nominal certified operator is
`diag(m) + a^T a` (up to the skew part), so `lambda_min(nominal)` is essentially
the margin itself for arm U, while for arm Y:

| dataset | arm | lambda_min(nominal) | lambda_min(a^T a) | mean margin | mean abs(W_ii) | mean gamma |
|---|---|---|---|---|---|---|
| friedman2 | U | 0.325 | 0.000 | 0.325 | 0.249 | 0.454 |
| friedman2 | Y | 1.267 | 0.959 | 0.158 | 0.935 | 0.333 |
| lasso | U | 0.325 | 0.000 | 0.325 | 3.554 | 0.302 |
| lasso | Y | 1.193 | 1.029 | 0.138 | 0.844 | 0.396 |
| lms_eq | U | 0.325 | 0.000 | 0.325 | 0.289 | 0.476 |
| lms_eq | Y | 1.071 | 0.817 | 0.164 | 0.667 | 0.429 |

* Arm U: `lambda_min(nominal) = m` exactly (`lambda_min(a^T a) ~ 1e-10`, the
  feedback matrix is numerically singular), so the swept margin *is* the
  stability budget.
* Arm Y: `lambda_min(nominal) = 1.07-1.27` while the learned margins are only
  `m_i ~ 0.14-0.16`; the extra slack comes from `lambda_min(a^T a) = 0.82-1.03`,
  i.e. from a learned feedback matrix with a large positive-definite part.
  At the same time the crossbar shrinks (mean |W_ii| 0.94/0.84/0.67 for arm Y
  vs 0.25/3.55/0.29 for arm U on friedman2/lasso/lms_eq) and the leak is reduced
  (mean gamma 0.33/0.40/0.43 vs 0.45/0.30/0.48).  Both changes are exactly
  what the yield penalty asks for - and both cost accuracy, which is where the
  2.9-4.9x RMSE penalty comes from.
* Consequence: for arm U, *increasing* the margin does not monotonically help.
  On lasso the `split2` slack gets **worse** with a larger margin
  (-3.16 at m=0.05 -> -8.64 at m=0.75) because the trained crossbar grows with
  the margin, and on `lms_eq` the slack is best at `m = 0.35` (-0.537) and
  degrades again at `m = 0.75` (-1.073).  A uniform margin is therefore *not*
  a cheap substitute for yield-certified training.

### 11.4 Is the arm-Y margin allocation selective?  Weakly.

The learned margins are genuinely heterogeneous (CV 0.09-0.26;
`m_i / mean(m)` spans 0.45-4.13), but the allocation only *weakly* follows the
mismatch drivers:

* within a run, `corr(m_i, r_i)` with the diagonal-only requirement
  `r_i = z sigma sqrt(gamma_i^2 + (s_max W_ii)^2)` is 0.57 / 0.23 / 0.16
  (Pearson) and 0.48 / 0.19 / 0.11 (Spearman) on friedman2 / lms_eq / lasso.
  The direction is right but the effect is weak.
* `corr(m_i, gamma_i)` is **negative** (-0.55 / -0.29 / -0.16): arm Y gives
  *more* margin to the units with the *smaller* leak, not to the leak-heavy
  ones.  The reason is structural.  Writing `c_i = gamma_i - s_max W_ii` for the
  diagonal entry of the nominal operator, the model algebra gives
  `(a^T a)_ii = c_i - m_i` (verified to 3e-7 on every checkpoint).  Inside an
  arm-Y model `c_i` is essentially *constant* over the 32 units (relative
  spread 0.4 % / 2.2 % / 8.2 % on friedman2 / lasso / lms_eq, versus 37 % /
  58 % / 60 % for arm U): arm Y **equalises the diagonal budget** across units
  and then splits it between the construction margin and the learned
  self-feedback, `(a^T a)_ii = c - m_i` (e.g. `c = 1.138` for
  `friedman2 d=0.01 lambda=0.1`).  Hence
  `corr(m_i, (a^T a)_ii) = -0.99 / -0.94 / -0.63` and
  `|W_ii| = c - gamma_i` (anti-correlated with the leak).  The margin is a
  *complement of the learned self-feedback*, not a protective allocation on
  fragile units.
* the learned margins do **not** meet the rigorous per-unit diagonal
  requirement: `m_i >= r_i` holds for 0.7 % / 1.4 % / 0.0 % of the units and
  the median `m_i / r_i` is 0.41 / 0.50 / 0.36.  The certificate is obtained
  through the *global* spectral structure (`lambda_min(a^T a) ~ 0.8-1.0`), not
  through the per-unit margins.

Honest summary: the per-unit margin is a real but *secondary* knob in Algorithm 1;
the dominant effect of the yield-certified objective is the wholesale
re-scaling of the crossbar (smaller |W_ii|, smaller leak, a large positive
`a^T a` part).  A claim that "the learned margin is selectively allocated to the
mismatch-fragile units" is **not** supported by this sweep.

### 11.5 The yield phase transition and how good the predictions are

For arm U the empirical yield is a sharp function of the margin (friedman2,
`sigma = 0.116`: 0.000 at m=0.05, 0.289 at m=0.1, 1.000 at m=0.2).  The
yield=0.5 crossing is at m = 0.072 / 0.130 / 0.149 / 0.171 for
`sigma = 0.07 / 0.116 / 0.15 / 0.2` (friedman2) and 0.073 / 0.137 / 0.152 /
0.231 (lms_eq).

* The **diagonal-only Gaussian approximation**
  `m* ~ z sigma max_i sqrt(gamma_i^2 + (s_max W_ii)^2)` predicts the
  transition surprisingly well: 0.147 / 0.228 / 0.285 / 0.367 (friedman2)
  against empirical yield=0.99 crossings of 0.155 / 0.199 / 0.250 / 0.345 -
  i.e. within 5-15 %.  It is a good *predictive* model, but it is not a
  certificate.
* The **rigorous `split2` certificate** needs `m* = 0.362 / 0.625 / 0.786 /
  1.004` (friedman2), i.e. 2.3-3.1x the empirical yield=0.99 crossing and
  4.8-5.9x the yield=0.5 crossing: it is a valid but clearly conservative guarantee
  (it also pays for the off-diagonal part and for the worst case over the 32
  diagonal coordinates).  On `lms_eq` at `sigma = 0.2` the required margin
  exceeds the search range (m* > 1.25).
* On **lasso** there is no transition inside the swept range: the empirical
  yield is 0.000 at every margin, and both predictions agree - the
  diagonal-Gaussian requirement is 1.9-13.1 and the `split2` root is above
  1.25, far outside the swept range {0.05 ... 0.75}.

### 11.6 Die-level behaviour

Without a per-die readout refit the die-mean test RMSE is up to 27x the
nominal RMSE (friedman2 arm U `m=0.2`: 47.97 vs 1.75; typically 3-10x).  The
ridge refit on 512 calibration samples of the same die recovers most of it
(3.26 for that run), and the residual gap tracks the nominal RMSE of each arm.
For lasso arm U the die RMSE stays ~6-7x the nominal value (0.29-0.31 vs
0.043-0.052) because the dies are unstable and the Newton solver does not
converge, whereas arm Y keeps its die RMSE at the nominal level
(0.128-0.138 vs 0.124-0.136).

### 11.7 Threats to validity / what this sweep does not show

* One training run per (dataset, arm, config, seed) with a single learning
  rate (3e-3) and 70 epochs; the accuracy differences between the arms are
  large (2.9-4.9x) so they are not seed noise, but the *optimal* uniform margin
  for lasso was never in the swept range, so arm U may look worse than it is.
* The certificate is evaluated on the *same* checkpoint that produced the
  empirical yield (in-sample for the certificate, out-of-sample only over the
  1000 Monte-Carlo dies).
* The mismatch model is the same log-normal one the certificate is proved
  for (W and leak inflated by `exp(sigma Z)`, `sigma` tied for W and leak);
  `sigma = 0.2` is outside the calibrated range of the mismatch model used
  elsewhere in the repo.
* Only `split2`, `split`, `gaussian_taylor` and `worstcase_spectral` were
  re-evaluated post hoc; `bernstein`, `worstcase_frobenius`, `proxy` and `bvh`
  are available in `cmos_mondeq/yield_bound.py` but were not needed here
  (`proxy` and `bvh` are not certificates).
* `split2` is uniformly the tightest of the four rigorous bounds measured
  here (e.g. friedman2 arm Y `d=0.01 lambda=0.1` at sigma=0.116, delta=0.01:
  `Phi_split2 = 0.333`, `Phi_split = 0.337`, `Phi_gaussian_taylor = 0.946`,
  `Phi_worstcase_spectral = 1.210`).

## 12. Round 2: closing arm Y's accuracy gap

Round 1 left one clear problem: the yield-certified arm Y is the only arm
that is *certified*, but it pays a 2.9-4.9x nominal-RMSE penalty.  Round 2
asks whether that penalty can be removed.  Four new arms were trained
(93 runs: 81 of the specified round-2 grid + 12 of the diagnostic arm Y2d,
`runs/pareto/launch_r2.py`, outputs `runs/pareto/R2_*.json`):

| arm | what it is | training objective | epochs |
|---|---|---|---|
| Y2a | **fine-tune** of the arm-U checkpoint (uniform margin `m = 0.2`, the
  accurate model) with a learnable per-unit margin initialised at the same
  `m = 0.2` | rigorous `split2` certificate, `delta = 0.01`, `sigma = 0.116`,
  `lambda in {0.01, 0.1}`, **5-epoch warm-up** of the yield weight, no
  margin-L1 cost | 30 |
| Y2b | same fine-tune | **non-rigorous** calibrated `gauss_proxy` predictor,
  `delta in {0.01, 0.001}`, `lambda in {0.1, 1.0}`, 5-epoch warm-up | 30 |
| Y2c | **from scratch** (control for "the fine-tune start is what helps") |
  rigorous `split2`, `delta = 0.01`, `lambda = 0.01`, `margin = 0.2` | 70 |
| Y2d | *diagnostic arm added beyond the specified grid*: Y2a with a
  **fine-tuning** learning rate (`lr = 3e-4`) and 70 epochs, to separate the
  effect of the learning rate from the effect of the objective |
  rigorous `split2`, `delta = 0.01`, `lambda = 0.1`, 5-epoch warm-up | 70 |

Everything else is identical to round 1: hidden 32, lr 3e-3 (except the
diagnostic arm Y2d, which uses lr 3e-4), batch 256,
`ift-dense`, 1000 dies per sigma, sigma in {0.07, 0.116, 0.15, 0.20}, mismatch
components W+leak, per-die readout refit, Newton cap 40, 2000 test samples.
On `lasso` the fine-tunes are run from **two** arm-U checkpoints (`m = 0.2`
and `m = 0.05`) because the uniform-margin arm has yield 0 at every margin
there; the arm-U checkpoints are the *same* weights that produced the round-1
numbers, so the fine-tunes start from the accurate operating point.  (Note
that the *best nominal* arm-U lasso checkpoint is actually `m = 0.1`
(RMSE 0.0428) rather than `m = 0.05` (0.0521); the `m = 0.05` start was the
one prescribed for round 2, and `m = 0.1` was not swept.)

### 12.1 (a)/(b) Best nominal test RMSE with empirical yield >= 0.99

#### sigma = 0.116

| dataset | arm | config | test RMSE (raw) | test RMSE (norm) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.2 | 1.7508 +- 0.1811 | 0.00463 +- 0.00048 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 3.9308 +- 0.4055 | 0.01039 +- 0.00107 | 1.000 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 4.4028 +- 0.4258 | 0.01164 +- 0.00113 | 1.000 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 2.7914 +- 0.2445 | 0.00738 +- 0.00065 | 1.000 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.2 | 0.0477 +- 0.0004 | 0.04771 +- 0.00042 | 0.999 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 | 0.0505 +- 0.0006 | 0.05046 +- 0.00061 | 1.000 |
| lms_eq | Y2b | m0p2_d0.01_l0.1 | 0.0507 +- 0.0004 | 0.05066 +- 0.00040 | 1.000 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.0637 +- 0.0005 | 0.06369 +- 0.00047 | 1.000 |
| lms_eq | Y2d | m0p2_d0.01_l0.1 | 0.0492 +- 0.0004 | 0.04924 +- 0.00041 | 1.000 |

#### sigma = 0.15

| dataset | arm | config | test RMSE (raw) | test RMSE (norm) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 3.9308 +- 0.4055 | 0.01039 +- 0.00107 | 0.994 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 4.4028 +- 0.4258 | 0.01164 +- 0.00113 | 0.999 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 2.7914 +- 0.2445 | 0.00738 +- 0.00065 | 0.990 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 1.000 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.1 | 0.0563 +- 0.0005 | 0.05627 +- 0.00049 | 0.991 |
| lms_eq | Y2b | m0p2_d0.01_l1 | 0.0563 +- 0.0003 | 0.05627 +- 0.00028 | 1.000 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.0637 +- 0.0005 | 0.06369 +- 0.00047 | 0.998 |
| lms_eq | Y2d | (none reaches yield >= 0.99) | - | - | - |

#### sigma = 0.2

| dataset | arm | config | test RMSE (raw) | test RMSE (norm) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| friedman2 | Y2a | (none reaches yield >= 0.99) | - | - | - |
| friedman2 | Y2b | m0p2_d0.01_l1 | 10.4065 +- 1.5303 | 0.02751 +- 0.00405 | 0.999 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 0.02002 +- 0.00176 | 1.000 |
| friedman2 | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lasso | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y2d | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 0.996 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |
| lms_eq | Y2a | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2b | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2c | (none reaches yield >= 0.99) | - | - | - |
| lms_eq | Y2d | (none reaches yield >= 0.99) | - | - | - |

### 12.2 (c) Best `split2`-certified (delta = 0.01) nominal test RMSE

The certificate is the *rigorous* `split2` slack recomputed post hoc from the
saved checkpoint, i.e. the same quantity that certifies arm Y in round 1.
A configuration counts as certified only when **all three seeds** have a
positive slack.

#### sigma = 0.07

| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |
|---|---|---|---|---|
| friedman2 | U | m0.5, m0.75 | 2.6094 +- 0.1192 | 1.000 |
| friedman2 | Y | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 8.4916 +- 0.8081 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 slack -0.082 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.072 (0/3 seeds) | (none certified) | - |
| friedman2 | Y2b | m0p2_d0.001_l0.1 slack -0.096 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.096 (0/3 seeds); m0p2_d0.01_l1 slack 0.448 (1/3 seeds); m0p2_d0.001_l1 slack -0.009 (1/3 seeds) | (none certified) | - |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 slack -0.096 (0/3 seeds) | (none certified) | - |
| lasso | U | m0.1 slack -2.228 (0/3 seeds); m0.2 slack -3.144 (0/3 seeds); m0.35 slack -3.907 (0/3 seeds); m0.05 slack -1.887 (0/3 seeds); m0.5 slack -4.819 (0/3 seeds); m0.75 slack -4.946 (0/3 seeds) | (none certified) | - |
| lasso | Y | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 | 0.1244 +- 0.0038 | 1.000 |
| lasso | Y2a | m0p05_d0.01_l0.01 slack -0.680 (0/3 seeds); m0p2_d0.01_l0.01 slack -0.791 (0/3 seeds); m0p2_d0.01_l0.1 slack -1.572 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.025 (0/3 seeds) | (none certified) | - |
| lasso | Y2b | m0p2_d0.01_l0.1 slack -1.775 (0/3 seeds); m0p2_d0.001_l0.1 slack -1.753 (0/3 seeds); m0p05_d0.001_l0.1 slack -0.895 (0/3 seeds); m0p05_d0.01_l0.1 slack -0.909 (0/3 seeds); m0p05_d0.01_l1 slack -0.773 (0/3 seeds); m0p05_d0.001_l1 slack -0.769 (0/3 seeds); m0p2_d0.01_l1 slack -1.301 (0/3 seeds); m0p2_d0.001_l1 slack -1.297 (0/3 seeds) | (none certified) | - |
| lasso | Y2c | scratch_d0.01_l0.01 slack -0.342 (0/3 seeds) | (none certified) | - |
| lasso | Y2d | m0p2_d0.01_l0.1 slack -2.874 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.712 (0/3 seeds) | (none certified) | - |
| lms_eq | U | m0.05 slack -0.411 (0/3 seeds); m0.1 slack -0.347 (0/3 seeds); m0.2 slack -0.282 (0/3 seeds); m0.35 slack -0.183 (0/3 seeds); m0.5 slack -0.156 (0/3 seeds); m0.75 slack -0.350 (0/3 seeds) | (none certified) | - |
| lms_eq | Y | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 0.1405 +- 0.0069 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 slack -0.233 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.172 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2b | m0p2_d0.01_l0.1 slack -0.229 (0/3 seeds); m0p2_d0.001_l0.1 slack -0.227 (0/3 seeds); m0p2_d0.01_l1 slack -0.158 (0/3 seeds); m0p2_d0.001_l1 slack -0.156 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2c | scratch_d0.01_l0.01 slack -0.029 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2d | m0p2_d0.01_l0.1 slack -0.224 (0/3 seeds) | (none certified) | - |

#### sigma = 0.116

| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |
|---|---|---|---|---|
| friedman2 | U | m0.05 slack -0.505 (0/3 seeds); m0.1 slack -0.444 (0/3 seeds); m0.2 slack -0.346 (0/3 seeds); m0.35 slack -0.231 (0/3 seeds); m0.5 slack -0.172 (0/3 seeds); m0.75 slack -0.126 (0/3 seeds) | (none certified) | - |
| friedman2 | Y | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 8.4916 +- 0.8081 | 1.000 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 slack -0.270 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.255 (0/3 seeds) | (none certified) | - |
| friedman2 | Y2b | m0p2_d0.001_l0.1 slack -0.302 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.303 (0/3 seeds); m0p2_d0.01_l1 slack 0.227 (1/3 seeds); m0p2_d0.001_l1 slack -0.186 (0/3 seeds) | (none certified) | - |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 1.000 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 slack -0.295 (0/3 seeds) | (none certified) | - |
| lasso | U | m0.1 slack -3.750 (0/3 seeds); m0.2 slack -5.346 (0/3 seeds); m0.35 slack -6.692 (0/3 seeds); m0.05 slack -3.160 (0/3 seeds); m0.5 slack -8.275 (0/3 seeds); m0.75 slack -8.639 (0/3 seeds) | (none certified) | - |
| lasso | Y | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 | 0.1244 +- 0.0038 | 1.000 |
| lasso | Y2a | m0p05_d0.01_l0.01 slack -1.152 (0/3 seeds); m0p2_d0.01_l0.01 slack -1.368 (0/3 seeds); m0p2_d0.01_l0.1 slack -2.726 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.729 (0/3 seeds) | (none certified) | - |
| lasso | Y2b | m0p2_d0.01_l0.1 slack -3.062 (0/3 seeds); m0p2_d0.001_l0.1 slack -3.026 (0/3 seeds); m0p05_d0.001_l0.1 slack -1.530 (0/3 seeds); m0p05_d0.01_l0.1 slack -1.553 (0/3 seeds); m0p05_d0.01_l1 slack -1.328 (0/3 seeds); m0p05_d0.001_l1 slack -1.322 (0/3 seeds); m0p2_d0.01_l1 slack -2.316 (0/3 seeds); m0p2_d0.001_l1 slack -2.310 (0/3 seeds) | (none certified) | - |
| lasso | Y2c | scratch_d0.01_l0.01 slack -0.597 (0/3 seeds) | (none certified) | - |
| lasso | Y2d | m0p2_d0.01_l0.1 slack -4.897 (0/3 seeds); m0p05_d0.01_l0.1 slack -2.869 (0/3 seeds) | (none certified) | - |
| lms_eq | U | m0.05 slack -0.724 (0/3 seeds); m0.1 slack -0.652 (0/3 seeds); m0.2 slack -0.601 (0/3 seeds); m0.35 slack -0.537 (0/3 seeds); m0.5 slack -0.592 (0/3 seeds); m0.75 slack -1.073 (0/3 seeds) | (none certified) | - |
| lms_eq | Y | d0.05_l0.1, d0.01_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 0.1405 +- 0.0069 | 1.000 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 slack -0.518 (0/3 seeds); m0p2_d0.01_l0.1 slack -0.416 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2b | m0p2_d0.01_l0.1 slack -0.517 (0/3 seeds); m0p2_d0.001_l0.1 slack -0.514 (0/3 seeds); m0p2_d0.01_l1 slack -0.405 (0/3 seeds); m0p2_d0.001_l1 slack -0.402 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2c | scratch_d0.01_l0.01 slack -0.146 (0/3 seeds) | (none certified) | - |
| lms_eq | Y2d | m0p2_d0.01_l0.1 slack -0.506 (0/3 seeds) | (none certified) | - |

### 12.3 (d) Does any round-2 arm Pareto-dominate arm U?

`a` dominates `b` when it has a **higher** empirical yield and a **lower**
nominal test RMSE (raw).  "dominates all of U" means that *every* arm-U
configuration of that dataset is dominated by at least one configuration of
the round-2 arm.

| dataset | sigma | round-2 arm | dominates all of arm U? | dominates some of arm U? | dominated by arm U? | best RMSE of the arm |
|---|---|---|---|---|---|---|
| friedman2 | 0.07 | Y2a | no | no | yes | 3.9308 |
| friedman2 | 0.07 | Y2b | no | no | yes | 4.4028 |
| friedman2 | 0.07 | Y2c | no | no | yes | 7.5743 |
| friedman2 | 0.07 | Y2d | no | yes (1/6) | yes | 2.7914 |
| friedman2 | 0.116 | Y2a | no | no | yes | 3.9308 |
| friedman2 | 0.116 | Y2b | no | no | yes | 4.4028 |
| friedman2 | 0.116 | Y2c | no | no | yes | 7.5743 |
| friedman2 | 0.116 | Y2d | no | yes (1/6) | yes | 2.7914 |
| friedman2 | 0.15 | Y2a | no | no | yes | 3.9308 |
| friedman2 | 0.15 | Y2b | no | no | yes | 4.4028 |
| friedman2 | 0.15 | Y2c | no | no | yes | 7.5743 |
| friedman2 | 0.15 | Y2d | no | no | yes | 2.7914 |
| friedman2 | 0.2 | Y2a | no | no | yes | 3.9308 |
| friedman2 | 0.2 | Y2b | no | no | yes | 4.4028 |
| friedman2 | 0.2 | Y2c | no | no | yes | 7.5743 |
| friedman2 | 0.2 | Y2d | no | no | yes | 2.7914 |
| lasso | 0.07 | Y2a | no | yes (3/6) | yes | 0.0460 |
| lasso | 0.07 | Y2b | no | yes (2/6) | partly | 0.0550 |
| lasso | 0.07 | Y2c | no | no | yes | 0.0551 |
| lasso | 0.07 | Y2d | no | yes (2/6) | yes | 0.0515 |
| lasso | 0.116 | Y2a | no | yes (5/6) | yes | 0.0460 |
| lasso | 0.116 | Y2b | no | yes (2/6) | partly | 0.0550 |
| lasso | 0.116 | Y2c | no | yes (2/6) | yes | 0.0551 |
| lasso | 0.116 | Y2d | no | yes (4/6) | yes | 0.0515 |
| lasso | 0.15 | Y2a | no | yes (5/6) | yes | 0.0460 |
| lasso | 0.15 | Y2b | no | yes (2/6) | yes | 0.0550 |
| lasso | 0.15 | Y2c | no | yes (2/6) | yes | 0.0551 |
| lasso | 0.15 | Y2d | no | yes (4/6) | yes | 0.0515 |
| lasso | 0.2 | Y2a | no | yes (5/6) | yes | 0.0460 |
| lasso | 0.2 | Y2b | no | yes (2/6) | yes | 0.0550 |
| lasso | 0.2 | Y2c | no | yes (2/6) | yes | 0.0551 |
| lasso | 0.2 | Y2d | no | yes (4/6) | yes | 0.0515 |
| lms_eq | 0.07 | Y2a | no | yes (3/6) | yes | 0.0505 |
| lms_eq | 0.07 | Y2b | no | yes (3/6) | yes | 0.0507 |
| lms_eq | 0.07 | Y2c | no | yes (1/6) | yes | 0.0637 |
| lms_eq | 0.07 | Y2d | no | yes (3/6) | yes | 0.0492 |
| lms_eq | 0.116 | Y2a | no | yes (3/6) | partly | 0.0505 |
| lms_eq | 0.116 | Y2b | no | yes (3/6) | partly | 0.0507 |
| lms_eq | 0.116 | Y2c | no | yes (1/6) | yes | 0.0637 |
| lms_eq | 0.116 | Y2d | no | yes (3/6) | no | 0.0492 |
| lms_eq | 0.15 | Y2a | no | no | partly | 0.0505 |
| lms_eq | 0.15 | Y2b | no | yes (2/6) | partly | 0.0507 |
| lms_eq | 0.15 | Y2c | no | no | yes | 0.0637 |
| lms_eq | 0.15 | Y2d | no | no | no | 0.0492 |
| lms_eq | 0.2 | Y2a | no | no | partly | 0.0505 |
| lms_eq | 0.2 | Y2b | no | no | partly | 0.0507 |
| lms_eq | 0.2 | Y2c | no | no | yes | 0.0637 |
| lms_eq | 0.2 | Y2d | no | no | no | 0.0492 |

*On `lasso` the "dominates some of arm U" entries are degenerate: every
arm-U lasso configuration has yield 0.000, so a round-2 configuration with
a slightly lower RMSE at the same (zero) yield mechanically dominates it.
No round-2 arm reaches a positive yield on lasso, so this is not a real
Pareto improvement - it is the zero-yield tie of section 11.2.*

Pareto front over **all** arms (higher yield, lower RMSE), sigma = 0.116:

| dataset | arm | config | empirical yield | test RMSE (raw) |
|---|---|---|---|---|
| friedman2 | U | m0.05 | 0.000 | 1.3899 |
| friedman2 | U | m0.1 | 0.289 | 1.4781 |
| friedman2 | U | m0.2 | 1.000 | 1.7508 |
| lasso | U | m0.1 | 0.000 | 0.0428 |
| lasso | Y | d0.05_l0.1 | 1.000 | 0.1244 |
| lasso | Y2b | m0p05_d0.01_l0.1 | 0.002 | 0.0557 |
| lms_eq | U | m0.05 | 0.000 | 0.0433 |
| lms_eq | U | m0.1 | 0.205 | 0.0452 |
| lms_eq | U | m0.2 | 0.999 | 0.0477 |
| lms_eq | Y2d | m0p2_d0.01_l0.1 | 1.000 | 0.0492 |

### 12.4 (e) How do the round-2 arms allocate the margin?

Per-unit quantities pooled over the runs of each arm; the correlations are
averaged **within** a run.

| quantity | friedman2 | lasso | lms_eq |
|---|---|---|---|
| arm U: min m_i / mean m_i / max m_i | 0.0500 / 0.3250 / 0.7500 | 0.0500 / 0.3250 / 0.7500 | 0.0500 / 0.3250 / 0.7500 |
| arm U: CV of m_i (within run) | 0.000 +- 0.000 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm U: lambda_min(nominal operator) | 0.325 +- 0.243 | 0.325 +- 0.243 | 0.325 +- 0.243 |
| arm U: lambda_min(a^T a) | 0.000 +- 0.000 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm U: mean abs(W_ii) / mean gamma | 0.249 / 0.454 | 3.554 / 0.302 | 0.289 / 0.476 |
| arm U: corr(m_i, r_i) Pearson (within run) | - | - | - |
| arm U: units with m_i >= r_i | 60.1 % | 1.7 % | 56.9 % |
| arm Y: min m_i / mean m_i / max m_i | 0.0706 / 0.1582 / 0.5889 | 0.0804 / 0.1376 / 0.2885 | 0.1032 / 0.1638 / 0.6766 |
| arm Y: CV of m_i (within run) | 0.255 +- 0.175 | 0.087 +- 0.021 | 0.158 +- 0.116 |
| arm Y: lambda_min(nominal operator) | 1.267 +- 0.173 | 1.193 +- 0.127 | 1.071 +- 0.272 |
| arm Y: lambda_min(a^T a) | 0.959 +- 0.199 | 1.029 +- 0.100 | 0.817 +- 0.283 |
| arm Y: mean abs(W_ii) / mean gamma | 0.935 / 0.333 | 0.844 / 0.396 | 0.667 / 0.429 |
| arm Y: corr(m_i, r_i) Pearson (within run) | 0.571 | 0.157 | 0.226 |
| arm Y: units with m_i >= r_i | 0.7 % | 0.0 % | 1.4 % |
| arm Y2a: min m_i / mean m_i / max m_i | 0.2006 / 0.2045 / 0.2127 | 0.0365 / 0.0919 / 0.2001 | 0.1987 / 0.2025 / 0.2083 |
| arm Y2a: CV of m_i (within run) | 0.011 +- 0.001 | 0.046 +- 0.070 | 0.007 +- 0.002 |
| arm Y2a: lambda_min(nominal operator) | 0.204 +- 0.001 | 0.091 +- 0.060 | 0.202 +- 0.002 |
| arm Y2a: lambda_min(a^T a) | 0.000 +- 0.000 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm Y2a: mean abs(W_ii) / mean gamma | 0.144 / 0.432 | 0.823 / 0.178 | 0.139 / 0.465 |
| arm Y2a: corr(m_i, r_i) Pearson (within run) | -0.295 | -0.400 | 0.161 |
| arm Y2a: units with m_i >= r_i | 84.4 % | 1.8 % | 55.2 % |
| arm Y2b: min m_i / mean m_i / max m_i | 0.2021 / 0.2268 / 0.3916 | 0.0439 / 0.1270 / 0.2263 | 0.2012 / 0.2113 / 0.2284 |
| arm Y2b: CV of m_i (within run) | 0.034 +- 0.017 | 0.046 +- 0.020 | 0.018 +- 0.005 |
| arm Y2b: lambda_min(nominal operator) | 0.373 +- 0.461 | 0.145 +- 0.079 | 0.215 +- 0.007 |
| arm Y2b: lambda_min(a^T a) | 0.136 +- 0.414 | 0.015 +- 0.016 | 0.000 +- 0.000 |
| arm Y2b: mean abs(W_ii) / mean gamma | 0.194 / 0.415 | 1.040 / 0.195 | 0.105 / 0.445 |
| arm Y2b: corr(m_i, r_i) Pearson (within run) | -0.401 | -0.719 | -0.337 |
| arm Y2b: units with m_i >= r_i | 88.0 % | 8.1 % | 85.9 % |
| arm Y2c: min m_i / mean m_i / max m_i | 0.2052 / 0.2878 / 0.7487 | 0.0342 / 0.0398 / 0.0778 | 0.0981 / 0.1782 / 0.2428 |
| arm Y2c: CV of m_i (within run) | 0.269 +- 0.056 | 0.159 +- 0.055 | 0.164 +- 0.039 |
| arm Y2c: lambda_min(nominal operator) | 0.611 +- 0.088 | 0.037 +- 0.001 | 0.155 +- 0.020 |
| arm Y2c: lambda_min(a^T a) | 0.035 +- 0.042 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm Y2c: mean abs(W_ii) / mean gamma | 0.359 / 0.260 | 0.113 / 0.116 | 0.088 / 0.338 |
| arm Y2c: corr(m_i, r_i) Pearson (within run) | 0.150 | 0.309 | 0.525 |
| arm Y2c: units with m_i >= r_i | 99.0 % | 12.5 % | 93.8 % |
| arm Y2d: min m_i / mean m_i / max m_i | 0.2005 / 0.2018 / 0.2039 | 0.0494 / 0.1242 / 0.1995 | 0.2003 / 0.2012 / 0.2022 |
| arm Y2d: CV of m_i (within run) | 0.003 +- 0.001 | 0.002 +- 0.000 | 0.002 +- 0.000 |
| arm Y2d: lambda_min(nominal operator) | 0.202 +- 0.000 | 0.124 +- 0.074 | 0.201 +- 0.000 |
| arm Y2d: lambda_min(a^T a) | 0.000 +- 0.000 | 0.000 +- 0.000 | 0.000 +- 0.000 |
| arm Y2d: mean abs(W_ii) / mean gamma | 0.176 / 0.458 | 1.983 / 0.203 | 0.141 / 0.462 |
| arm Y2d: corr(m_i, r_i) Pearson (within run) | 0.120 | -0.663 | -0.162 |
| arm Y2d: units with m_i >= r_i | 70.8 % | 0.5 % | 57.3 % |

`r_i = z * sigma * sqrt(gamma_i^2 + (s_max W_ii)^2)` with
`z = Phi^{-1}(1-delta/n) = 3.42` (`delta = 0.01`, `n = 32`, `sigma = 0.116`).

### 12.5 The `gauss_proxy` predictor (non-rigorous) and its calibration

`gauss_proxy` is **not** a certificate.  It predicts the eigenvalue deficit
`lambda_min(M_nominal) - lambda_min(M_die)` with
`Phi = z * max_i sqrt(sigma_l^2 gamma_i^2 + sigma^2 (s_max W_ii)^2) + 2 nu_off`
(`z = Phi_N^{-1}(1 - delta/(2n))`, `nu_off` the semicircle edge of the
off-diagonal perturbation).  Two things are checked here: how close the
predicted `Phi` is to the *empirical* `1-delta` quantile of the deficit, and
how the proxy slack compares with the rigorous `split2` slack.

| dataset | arm | config | Phi_gauss_proxy | empirical q_{0.99} deficit | Phi / q | split2 slack@0.116 (d=0.01) | gauss_proxy slack@0.116 (d=0.01) |
|---|---|---|---|---|---|---|---|
| friedman2 | Y | d0.001_l0.1 | 0.549 | 0.385 | 1.43x | 1.024 | 0.863 |
| friedman2 | Y | d0.001_l1 | 0.572 | 0.402 | 1.42x | 1.128 | 0.968 |
| friedman2 | Y | d0.01_l0.1 | 0.455 | 0.317 | 1.44x | 0.854 | 0.724 |
| friedman2 | Y | d0.01_l1 | 0.481 | 0.341 | 1.41x | 0.953 | 0.819 |
| friedman2 | Y | d0.05_l0.1 | 0.402 | 0.276 | 1.46x | 0.732 | 0.635 |
| friedman2 | Y | d0.05_l1 | 0.417 | 0.294 | 1.42x | 0.823 | 0.716 |
| friedman2 | Y2a | m0p2_d0.01_l0.01 | 0.326 | 0.153 | 2.13x | -0.270 | -0.123 |
| friedman2 | Y2a | m0p2_d0.01_l0.1 | 0.321 | 0.153 | 2.10x | -0.255 | -0.117 |
| friedman2 | Y2b | m0p2_d0.001_l0.1 | 0.336 | 0.144 | 2.33x | -0.302 | -0.122 |
| friedman2 | Y2b | m0p2_d0.001_l1 | 0.305 | 0.127 | 2.41x | -0.186 | -0.043 |
| friedman2 | Y2b | m0p2_d0.01_l0.1 | 0.337 | 0.146 | 2.31x | -0.303 | -0.122 |
| friedman2 | Y2b | m0p2_d0.01_l1 | 0.478 | 0.254 | 2.13x | 0.227 | 0.323 |
| friedman2 | Y2c | scratch_d0.01_l0.01 | 0.240 | 0.153 | 1.58x | 0.385 | 0.371 |
| friedman2 | Y2d | m0p2_d0.01_l0.1 | 0.333 | 0.157 | 2.12x | -0.295 | -0.131 |
| lasso | Y | d0.001_l0.1 | 0.469 | 0.314 | 1.50x | 0.929 | 0.849 |
| lasso | Y | d0.001_l1 | 0.462 | 0.344 | 1.34x | 1.027 | 0.931 |
| lasso | Y | d0.01_l0.1 | 0.433 | 0.259 | 1.67x | 0.759 | 0.716 |
| lasso | Y | d0.01_l1 | 0.407 | 0.284 | 1.43x | 0.849 | 0.783 |
| lasso | Y | d0.05_l0.1 | 0.415 | 0.228 | 1.82x | 0.632 | 0.620 |
| lasso | Y | d0.05_l1 | 0.384 | 0.242 | 1.59x | 0.727 | 0.688 |
| lasso | Y2a | m0p05_d0.01_l0.01 | 0.604 | 0.305 | 1.98x | -1.152 | -0.566 |
| lasso | Y2a | m0p05_d0.01_l0.1 | 1.069 | 0.432 | 2.48x | -1.729 | -1.019 |
| lasso | Y2a | m0p2_d0.01_l0.01 | 0.738 | 0.383 | 1.93x | -1.368 | -0.652 |
| lasso | Y2a | m0p2_d0.01_l0.1 | 1.966 | 0.761 | 2.59x | -2.726 | -1.775 |
| lasso | Y2b | m0p05_d0.001_l0.1 | 0.883 | 0.388 | 2.15x | -1.530 | -0.811 |
| lasso | Y2b | m0p05_d0.001_l1 | 0.812 | 0.290 | 2.79x | -1.322 | -0.744 |
| lasso | Y2b | m0p05_d0.01_l0.1 | 0.898 | 0.394 | 2.16x | -1.553 | -0.824 |
| lasso | Y2b | m0p05_d0.01_l1 | 0.816 | 0.292 | 2.78x | -1.328 | -0.747 |
| lasso | Y2b | m0p2_d0.001_l0.1 | 2.026 | 0.811 | 2.50x | -3.026 | -1.835 |
| lasso | Y2b | m0p2_d0.001_l1 | 1.752 | 0.597 | 2.96x | -2.310 | -1.504 |
| lasso | Y2b | m0p2_d0.01_l0.1 | 2.042 | 0.821 | 2.49x | -3.062 | -1.851 |
| lasso | Y2b | m0p2_d0.01_l1 | 1.756 | 0.601 | 2.95x | -2.316 | -1.508 |
| lasso | Y2c | scratch_d0.01_l0.01 | 0.319 | 0.154 | 2.06x | -0.597 | -0.282 |
| lasso | Y2d | m0p05_d0.01_l0.1 | 1.820 | 0.659 | 2.75x | -2.869 | -1.770 |
| lasso | Y2d | m0p2_d0.01_l0.1 | 3.354 | 1.309 | 2.58x | -4.897 | -3.156 |
| lms_eq | Y | d0.001_l0.1 | 0.389 | 0.259 | 1.53x | 0.571 | 0.482 |
| lms_eq | Y | d0.001_l1 | 0.537 | 0.358 | 1.50x | 1.051 | 0.881 |
| lms_eq | Y | d0.01_l0.1 | 0.390 | 0.260 | 1.50x | 0.735 | 0.641 |
| lms_eq | Y | d0.01_l1 | 0.432 | 0.299 | 1.44x | 0.872 | 0.741 |
| lms_eq | Y | d0.05_l0.1 | 0.374 | 0.231 | 1.62x | 0.612 | 0.552 |
| lms_eq | Y | d0.05_l1 | 0.366 | 0.254 | 1.44x | 0.740 | 0.640 |
| lms_eq | Y2a | m0p2_d0.01_l0.01 | 0.416 | 0.163 | 2.54x | -0.518 | -0.215 |
| lms_eq | Y2a | m0p2_d0.01_l0.1 | 0.371 | 0.156 | 2.38x | -0.416 | -0.168 |
| lms_eq | Y2b | m0p2_d0.001_l0.1 | 0.406 | 0.158 | 2.56x | -0.514 | -0.197 |
| lms_eq | Y2b | m0p2_d0.001_l1 | 0.362 | 0.142 | 2.55x | -0.402 | -0.141 |
| lms_eq | Y2b | m0p2_d0.01_l0.1 | 0.408 | 0.159 | 2.57x | -0.517 | -0.200 |
| lms_eq | Y2b | m0p2_d0.01_l1 | 0.364 | 0.143 | 2.55x | -0.405 | -0.144 |
| lms_eq | Y2c | scratch_d0.01_l0.01 | 0.231 | 0.087 | 2.66x | -0.146 | -0.076 |
| lms_eq | Y2d | m0p2_d0.01_l0.1 | 0.417 | 0.160 | 2.59x | -0.506 | -0.215 |

### 12.6 Full round-2 per-dataset tables

#### friedman2 - arm Y2a

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.01_l0.01 | 3.9308 +- 0.4055 | 1.000 | 1.000 | 0.994 | 0.862 | -0.214/-0.270/-0.351 | 0.475 | -0.123 | 0.201 / 0.204 / 0.210 |
| m0p2_d0.01_l0.1 | 6.6911 +- 1.5263 | 1.000 | 1.000 | 0.995 | 0.868 | -0.199/-0.255/-0.334 | 0.461 | -0.117 | 0.202 / 0.205 / 0.211 |

#### friedman2 - arm Y2b

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.001_l0.1 | 4.4028 +- 0.4258 | 1.000 | 1.000 | 0.999 | 0.943 | -0.238/-0.302/-0.386 | 0.518 | -0.122 | 0.203 / 0.211 / 0.223 |
| m0p2_d0.001_l1 | 11.4249 +- 2.4757 | 1.000 | 1.000 | 1.000 | 1.000 | -0.134/-0.186/-0.255 | 0.450 | -0.043 | 0.209 / 0.222 / 0.244 |
| m0p2_d0.01_l0.1 | 4.4759 +- 0.4456 | 1.000 | 1.000 | 0.999 | 0.939 | -0.239/-0.303/-0.387 | 0.519 | -0.122 | 0.203 / 0.210 / 0.223 |
| m0p2_d0.01_l1 | 10.4065 +- 1.5303 | 1.000 | 1.000 | 1.000 | 0.999 | 0.292/0.227/0.139 | 0.579 | 0.323 | 0.234 / 0.264 / 0.291 |

#### friedman2 - arm Y2c

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| scratch_d0.01_l0.01 | 7.5743 +- 0.6647 | 1.000 | 1.000 | 1.000 | 1.000 | 0.413/0.385/0.351 | 0.230 | 0.371 | 0.213 / 0.288 / 0.585 |

#### friedman2 - arm Y2d

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.01_l0.1 | 2.7914 +- 0.2445 | 1.000 | 1.000 | 0.990 | 0.772 | -0.233/-0.295/-0.374 | 0.498 | -0.131 | 0.201 / 0.202 / 0.203 |

#### lasso - arm Y2a

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p05_d0.01_l0.01 | 0.0460 +- 0.0010 | 0.000 | 0.000 | 0.000 | 0.000 | -1.008/-1.152/-1.347 | 1.190 | -0.566 | 0.038 / 0.038 / 0.039 |
| m0p05_d0.01_l0.1 | 0.0566 +- 0.0040 | 0.000 | 0.000 | 0.000 | 0.000 | -1.515/-1.729/-2.014 | 1.780 | -1.019 | 0.046 / 0.050 / 0.051 |
| m0p2_d0.01_l0.01 | 0.0479 +- 0.0062 | 0.000 | 0.000 | 0.000 | 0.000 | -1.195/-1.368/-1.601 | 1.454 | -0.652 | 0.086 / 0.090 / 0.138 |
| m0p2_d0.01_l0.1 | 0.0561 +- 0.0096 | 0.000 | 0.000 | 0.000 | 0.000 | -2.373/-2.726/-3.189 | 2.918 | -1.775 | 0.173 / 0.190 / 0.199 |

#### lasso - arm Y2b

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p05_d0.001_l0.1 | 0.0554 +- 0.0031 | 0.331 | 0.000 | 0.000 | 0.000 | -1.328/-1.530/-1.799 | 1.601 | -0.811 | 0.047 / 0.055 / 0.060 |
| m0p05_d0.001_l1 | 0.0638 +- 0.0046 | 0.000 | 0.000 | 0.000 | 0.000 | -1.142/-1.322/-1.559 | 1.391 | -0.744 | 0.044 / 0.052 / 0.056 |
| m0p05_d0.01_l0.1 | 0.0557 +- 0.0037 | 0.333 | 0.002 | 0.000 | 0.000 | -1.349/-1.553/-1.827 | 1.628 | -0.824 | 0.048 / 0.055 / 0.061 |
| m0p05_d0.01_l1 | 0.0635 +- 0.0046 | 0.000 | 0.000 | 0.000 | 0.000 | -1.148/-1.328/-1.567 | 1.398 | -0.747 | 0.044 / 0.053 / 0.056 |
| m0p2_d0.001_l0.1 | 0.0551 +- 0.0098 | 0.000 | 0.000 | 0.000 | 0.000 | -2.626/-3.026/-3.560 | 3.218 | -1.835 | 0.173 / 0.190 / 0.199 |
| m0p2_d0.001_l1 | 0.0646 +- 0.0087 | 0.616 | 0.000 | 0.000 | 0.000 | -1.979/-2.310/-2.742 | 2.560 | -1.504 | 0.173 / 0.210 / 0.225 |
| m0p2_d0.01_l0.1 | 0.0550 +- 0.0098 | 0.000 | 0.000 | 0.000 | 0.000 | -2.658/-3.062/-3.600 | 3.254 | -1.851 | 0.174 / 0.190 / 0.199 |
| m0p2_d0.01_l1 | 0.0644 +- 0.0087 | 0.606 | 0.000 | 0.000 | 0.000 | -1.984/-2.316/-2.749 | 2.565 | -1.508 | 0.174 / 0.211 / 0.225 |

#### lasso - arm Y2c

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| scratch_d0.01_l0.01 | 0.0551 +- 0.0027 | 0.000 | 0.000 | 0.000 | 0.000 | -0.510/-0.597/-0.713 | 0.634 | -0.282 | 0.036 / 0.040 / 0.066 |

#### lasso - arm Y2d

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p05_d0.01_l0.1 | 0.0525 +- 0.0043 | 0.000 | 0.000 | 0.000 | 0.000 | -2.505/-2.869/-3.348 | 2.919 | -1.770 | 0.050 / 0.050 / 0.050 |
| m0p2_d0.01_l0.1 | 0.0515 +- 0.0110 | 0.000 | 0.000 | 0.000 | 0.000 | -4.267/-4.897/-5.729 | 5.097 | -3.156 | 0.197 / 0.199 / 0.199 |

#### lms_eq - arm Y2a

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.01_l0.01 | 0.0505 +- 0.0006 | 1.000 | 1.000 | 0.971 | 0.461 | -0.433/-0.518/-0.638 | 0.720 | -0.215 | 0.199 / 0.202 / 0.206 |
| m0p2_d0.01_l0.1 | 0.0563 +- 0.0005 | 1.000 | 1.000 | 0.991 | 0.676 | -0.345/-0.416/-0.519 | 0.621 | -0.168 | 0.201 / 0.204 / 0.207 |

#### lms_eq - arm Y2b

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.001_l0.1 | 0.0507 +- 0.0004 | 1.000 | 1.000 | 0.985 | 0.612 | -0.428/-0.514/-0.632 | 0.724 | -0.197 | 0.203 / 0.207 / 0.213 |
| m0p2_d0.001_l1 | 0.0565 +- 0.0001 | 1.000 | 1.000 | 1.000 | 0.950 | -0.329/-0.402/-0.502 | 0.625 | -0.141 | 0.205 / 0.216 / 0.225 |
| m0p2_d0.01_l0.1 | 0.0507 +- 0.0004 | 1.000 | 1.000 | 0.984 | 0.606 | -0.430/-0.517/-0.635 | 0.727 | -0.200 | 0.203 / 0.207 / 0.213 |
| m0p2_d0.01_l1 | 0.0563 +- 0.0003 | 1.000 | 1.000 | 1.000 | 0.943 | -0.332/-0.405/-0.506 | 0.627 | -0.144 | 0.205 / 0.215 / 0.226 |

#### lms_eq - arm Y2c

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| scratch_d0.01_l0.01 | 0.0637 +- 0.0005 | 1.000 | 1.000 | 0.998 | 0.983 | -0.107/-0.146/-0.197 | 0.302 | -0.076 | 0.123 / 0.178 / 0.232 |

#### lms_eq - arm Y2d

| config | test RMSE (raw) | yield@0.07 | yield@0.116 | yield@0.15 | yield@0.2 | split2 slack@0.116 (d=0.05/0.01/0.001) | Phi_split2@0.116 (d=0.01) | gauss_proxy slack@0.116 | m_i min/mean/max |
|---|---|---|---|---|---|---|---|---|---|
| m0p2_d0.01_l0.1 | 0.0492 +- 0.0004 | 1.000 | 1.000 | 0.983 | 0.522 | -0.420/-0.506/-0.620 | 0.709 | -0.215 | 0.201 / 0.201 / 0.202 |

### 12.7 Interpretation

**Short answer: the round-2 fine-tunes remove most of arm Y's accuracy
penalty (2.2-3.0x lower nominal RMSE at empirical yield 1.000), but they do
*not* recover the rigorous `split2` certificate, and no round-2 arm
Pareto-dominates arm U.**  The reason is visible in the certificate
arithmetic and not in the yield: the *differentiable training surrogate* of
the `split2` bound is 3.2-4.0x larger than the rigorous post-hoc `split2`
bound, so a model trained against the surrogate stops far short of the
rigorous certificate.

**1. The fine-tune start is worth 2-3x of RMSE.**  Starting from the
accurate arm-U checkpoint and applying the same yield penalty for 30 epochs
gives, at empirical yield 1.000 and sigma = 0.116:

| dataset | arm U (best @ yield>=0.99) | arm Y | Y2a | Y2b | Y2c (scratch) | Y2d (low lr) |
|---|---|---|---|---|---|---|
| friedman2 | 1.7508 | 8.4916 | 3.9308 | 4.4028 | 7.5743 | 2.7914 |
| lms_eq | 0.0477 | 0.1405 | 0.0505 | 0.0507 | 0.0637 | 0.0492 |
| lasso | (no feasible config) | 0.1244 | (no feasible config) | (no feasible config) | (no feasible config) | (no feasible config) |

So the accuracy penalty of the yield-certified objective drops from
4.9x to 2.2x (friedman2) and from 2.9x to 1.06x (lms_eq) - on `lms_eq`
the fine-tuned model is within 3-6 % of the *uncertified* arm-U model while
its empirical yield is 1.000 instead of 0.999.

**2. The certificate is not recovered, and the reason is the surrogate.**
At sigma = 0.116, delta = 0.01 the rigorous `split2` bound of the
fine-tuned models is 0.46-0.49, while the *differentiable surrogate* used
during training (`split2` with `smooth_tau = 0.05`) is 1.47-1.62 for the
same checkpoints - a factor 3.2-3.3.  The surrogate is conservative on
purpose (the Gaussian diagonal quantile over-estimates the log-normal
tail, and the off-diagonal part is paid for with a Bernstein bound), but
that means the training objective asks for `lambda_min(M_nominal) > 1.5`
where the certificate only needs `> 0.5`.  The fine-tunes reach
`lambda_min(M_nominal) = 0.20-0.37` (the margin itself; their `a^T a` part
stays numerically singular at 0.00-0.14) and therefore end up with a
`split2` slack of -0.07 to -0.52: *empirically* stable (1000-die yield
1.000) but *not* certified.  The one round-2 arm that is certified is Y2c,
the from-scratch run, and only on friedman2 (slack +0.385 at sigma = 0.116,
RMSE 7.57) - it buys the certificate the way arm Y does, by growing the
margin to 0.75, and it pays the usual price.

**3. The learning rate is a second, independent lever.**  At lr = 3e-3
Adam's step size (lr per step, independent of the gradient scale) is large
enough to move a *converged* arm-U model: the validation RMSE of the
fine-tunes is already 4.7x worse after **one** epoch (0.0047 -> 0.0221 on
friedman2), and the best validation epoch of every round-2 fine-tune is
epoch 0-2.  The diagnostic arm Y2d (lr 3e-4, 70 epochs) keeps the
accuracy of the start much better (friedman2 RMSE 2.79 instead of 8.85 at
the same lambda = 0.1) but does not change the certification picture: the
surrogate still dominates the loss, and the rigorous `split2` slack stays
negative (-0.30).  The trade-off curve is therefore not limited by the
schedule but by *where the objective asks the model to sit*.

**4. On `lasso` no round-2 arm helps.**  Every arm-U lasso checkpoint has
an enormous crossbar (mean |W_ii| = 3.55), so every die is unstable at
every margin; a 30-epoch fine-tune cannot repair that (all round-2 lasso
runs have yield 0.000 at every sigma, and the rigorous slacks are -0.6 to
-4.9).  The only way to get a stable lasso model is to *train* it with the
certificate in the objective from scratch, which is exactly what arm Y
does (yield 1.000 at RMSE 0.124).  Note that the arm-U lasso checkpoints
are also the ones with the *best nominal* RMSE (0.043), so the lasso
round-2 arms are not a Pareto improvement over arm U either - they simply
inherit its (zero-yield) operating point.

**5. The fine-tunes do not re-allocate the margin.**  The learned margins
of Y2a/Y2b/Y2d stay at the arm-U value with a tiny spread
(mean 0.202-0.227, CV 0.002-0.034, versus CV 0.09-0.26 for arm Y): the
fine-tune has no reason to move a margin that is already uniform, and the
per-unit margin is not the mechanism that buys the stability.  What the
fine-tune does change is the crossbar: mean |W_ii| drops from 0.25 (arm U)
to 0.10-0.19 (Y2a/Y2b/Y2d) and the leak from 0.45 to 0.42-0.47, i.e. the
penalty buys stability the same way as in round 1 (a smaller crossbar),
just less aggressively, because it starts from a model that already has a
small crossbar and because the surrogate is the only thing that moves.
A side observation: unlike arm Y (0.7 % of the units meet the per-unit
diagonal requirement `m_i >= r_i`), the round-2 fine-tunes meet it for
55-88 % of the units (friedman2/lms_eq) because their crossbar is small;
the binding constraint is the *global* off-diagonal part of the
perturbation, not the per-unit margin.

**6. `gauss_proxy` is a predictor, not a certificate - and it must stay
that way.**  On the trained checkpoints its `Phi` is 1.3-3.0x (median
~2.1x) the empirical 1-delta quantile of the eigenvalue deficit, so it is
a *safe but loose* predictor of the deficit (on a small random model it is
within 1.2-1.5x, which is the regime the new unit test pins down).  Its
*slack*, however, must not be read as a stability certificate: for the
arm-U checkpoints it is already positive at margins 0.5/0.75 (friedman2)
where the empirical yield is 0.000, because the proxy only models the
random part of the mismatch and ignores the deterministic mean shift of
the log-normal inflation (`W -> e^{sigma^2/2} W`).  A useful extension
would be to add that mean shift to the proxy; as implemented here the
proxy is only used as a training objective and as a predictor.

**7. What would actually close the gap.**  In order of expected effect:
(i) make the *training* objective the rigorous bound instead of its 3.3x
surrogate (or calibrate the surrogate against the rigorous evaluation, which
is possible because the rigorous path is available); (ii) re-introduce a
data term that the yield penalty cannot swamp - the Huber term is O(0.005)
while `lambda * penalty` is O(0.1-1), so the objective is currently almost
purely "maximise the slack"; (iii) train longer at a fine-tuning learning
rate so that the margin can grow to the level the rigorous bound needs.
None of these is tested here: round 2 answers the question it was asked
and the answer is that the *fine-tuning start alone* recovers most of the
accuracy but none of the certificate.

### 12.8 Threats to validity

* The round-2 arms use the *same* arm-U checkpoints as round 1, so the
  fine-tunes inherit their operating point; on `lasso` that point is
  unusable (yield 0) and no amount of fine-tuning rescues it.
* One fine-tune per (dataset, arm, config, seed) with a single learning
  rate; the differences between Y2a/Y2b/Y2d (1.6x in RMSE) are larger
  than the seed spread (+-0.25 on 2.79), but the Y2a vs Y2b difference on
  `lms_eq` (0.0505 vs 0.0507) is *not* significant.
* Y2d (lr 3e-4, 70 epochs) is a **diagnostic arm added beyond the
  specified round-2 grid**; it isolates the effect of the learning rate
  and is reported separately from the specified arms.
* The `split2` certificate is still evaluated on the same checkpoint that
  produced the empirical yield, and the empirical yield is a 1000-die
  Monte-Carlo estimate, so a slack of -0.07 (the closest any round-2
  fine-tune gets) is within the noise of the certificate itself.
* `gauss_proxy` was calibrated against the empirical deficit of the
  *nominal* operator; it ignores the mean shift of the log-normal
  mismatch, which is why its slack is not a certificate.

