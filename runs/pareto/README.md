# Yield-vs-accuracy Pareto sweep (Claim 1, Step 1B)

Everything below is produced by `runs/pareto/aggregate.py` from the 108 finished
runs of `runs/pareto/launch.py` and is stored machine-readable in
`runs/pareto/summary.json`.  All entries are a mean +- population std over the
three seeds (0, 1, 2) unless stated otherwise.

**Short answer: arm Y (yield-certified training with learnable per-unit margin)
is the only arm that is *certified*, but it does _not_ Pareto-dominate arm U.**
On `friedman2` and `lms_eq` arm U is strictly better at every operating point
that matters; on `lasso` the uniform-margin arm has no feasible operating point
at all (yield 0.000 everywhere) and arm Y is the only usable arm.  See section 11.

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
| post-hoc certificate kinds | split2, split, gaussian_taylor, worstcase_spectral |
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

| dataset | arm | best nominal test RMSE (raw) with empirical yield >= 0.99 @ sigma=0.116 | config | split2-certified @ sigma=0.116, delta=0.01? |
|---|---|---|---|---|
| friedman2 | U | 1.7508 +- 0.1811 | m0.2 | slack < 0 for every config |
| friedman2 | Y | 8.4916 +- 0.8081 | d0.05_l0.1 | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 |
| lasso | U | (no config reaches yield >= 0.99) | - | slack < 0 for every config |
| lasso | Y | 0.1244 +- 0.0038 | d0.05_l0.1 | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 |
| lms_eq | U | 0.0477 +- 0.0004 | m0.2 | slack < 0 for every config |
| lms_eq | Y | 0.1405 +- 0.0069 | d0.05_l0.1 | d0.05_l0.1, d0.01_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 |

## 3. (a) / (b) Best nominal test RMSE with empirical yield >= 0.99

### (a/b) sigma = 0.116

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.2 | 1.7508 +- 0.1811 | 0.00463 +- 0.00048 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lms_eq | U | m0.2 | 0.0477 +- 0.0004 | 0.04771 +- 0.00042 | 0.999 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |

### (a/b) sigma = 0.15

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 1.000 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |

### (a/b) sigma = 0.2

| dataset | arm | config | test RMSE (raw) | test RMSE (normalized) | empirical yield |
|---|---|---|---|---|---|
| friedman2 | U | m0.35 | 2.2376 +- 0.1384 | 0.00591 +- 0.00037 | 1.000 |
| friedman2 | Y | d0.05_l0.1 | 8.4916 +- 0.8081 | 0.02245 +- 0.00214 | 1.000 |
| lasso | U | (none reaches yield >= 0.99) | - | - | - |
| lasso | Y | d0.05_l0.1 | 0.1244 +- 0.0038 | 0.41566 +- 0.01258 | 1.000 |
| lms_eq | U | m0.35 | 0.0532 +- 0.0006 | 0.05316 +- 0.00056 | 0.996 |
| lms_eq | Y | d0.05_l0.1 | 0.1405 +- 0.0069 | 0.14054 +- 0.00687 | 1.000 |

## 4. (c) Smallest `split2`-certified (delta = 0.01) nominal test RMSE at sigma = 0.116

| dataset | arm | certified configs (split2, delta=0.01) | smallest certified test RMSE (raw) | empirical yield of that config |
|---|---|---|---|---|
| friedman2 | U | m0.05 slack -0.505 (0/3 seeds); m0.1 slack -0.444 (0/3 seeds); m0.2 slack -0.346 (0/3 seeds); m0.35 slack -0.231 (0/3 seeds); m0.5 slack -0.172 (0/3 seeds); m0.75 slack -0.126 (0/3 seeds) | (none certified) | - |
| friedman2 | Y | d0.05_l0.1, d0.01_l0.1, d0.001_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 8.4916 +- 0.8081 | 1.000 |
| lasso | U | m0.1 slack -3.750 (0/3 seeds); m0.2 slack -5.346 (0/3 seeds); m0.35 slack -6.692 (0/3 seeds); m0.05 slack -3.160 (0/3 seeds); m0.5 slack -8.275 (0/3 seeds); m0.75 slack -8.639 (0/3 seeds) | (none certified) | - |
| lasso | Y | d0.05_l0.1, d0.05_l1, d0.01_l0.1, d0.01_l1, d0.001_l1, d0.001_l0.1 | 0.1244 +- 0.0038 | 1.000 |
| lms_eq | U | m0.05 slack -0.724 (0/3 seeds); m0.1 slack -0.652 (0/3 seeds); m0.2 slack -0.601 (0/3 seeds); m0.35 slack -0.537 (0/3 seeds); m0.5 slack -0.592 (0/3 seeds); m0.75 slack -1.073 (0/3 seeds) | (none certified) | - |
| lms_eq | Y | d0.05_l0.1, d0.01_l0.1, d0.05_l1, d0.01_l1, d0.001_l1 | 0.1405 +- 0.0069 | 1.000 |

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

