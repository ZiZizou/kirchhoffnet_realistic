# CMOSMonDEQ mismatch Monte-Carlo results

Runs: 20 dies per checkpoint/split/leak, three scales; entrywise lognormal conductance mismatch σ_gm=0.10×scale. Raw RMSE and margin aggregates use the evaluator JSON; solver cap-hit columns are summed across all 20 dies (Newton / Anderson). “Bad-margin convergence” reports negative/nonpositive-margin dies with zero Newton cap hits; Anderson iteration cap hits are also possible and counted separately.

| Checkpoint | Split | Leak σ | Scale | Nominal raw | Mismatch raw mean ± std (worst) | Degradation mean (worst) | Margin mean / min | Positive dies | Newton/Anderson cap hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m=0.02 | test | 0.05 | 0.5 | 1.103 | 26.61 ± 10.03 (50.02) | 2312.7% (4436.2%) | -0.0271 / -0.0602 | 0/20 | 0/3411 |
| m=0.02 | test | 0.05 | 1.0 | 1.103 | 45.23 ± 16.38 (76.29) | 4001.2% (6817.9%) | -0.0656 / -0.1155 | 0/20 | 0/6904 |
| m=0.02 | test | 0.05 | 2.0 | 1.103 | 92.41 ± 35.36 (170.11) | 8279.7% (15325.2%) | -0.1655 / -0.2492 | 0/20 | 71/20589 |
| m=0.02 | test | 0 | 0.5 | 1.103 | 20.15 ± 8.14 (47.46) | 1727.3% (4203.9%) | -0.0147 / -0.0284 | 0/20 | 0/2223 |
| m=0.02 | test | 0 | 1.0 | 1.103 | 41.69 ± 16.94 (95.25) | 3680.7% (8537.2%) | -0.0577 / -0.0860 | 0/20 | 0/4927 |
| m=0.02 | test | 0 | 2.0 | 1.103 | 90.73 ± 39.18 (194.51) | 8127.2% (17538.1%) | -0.1602 / -0.2224 | 0/20 | 11/19503 |
| m=0.02 | val | 0.05 | 0.5 | 1.030 | 26.53 ± 10.05 (50.46) | 2476.2% (4799.4%) | -0.0271 / -0.0602 | 0/20 | 0/3543 |
| m=0.02 | val | 0.05 | 1.0 | 1.030 | 45.09 ± 16.41 (77.02) | 4277.7% (7378.7%) | -0.0656 / -0.1155 | 0/20 | 0/7118 |
| m=0.02 | val | 0.05 | 2.0 | 1.030 | 92.05 ± 35.45 (168.43) | 8837.2% (16253.5%) | -0.1655 / -0.2492 | 0/20 | 66/20869 |
| m=0.02 | val | 0 | 0.5 | 1.030 | 20.07 ± 8.12 (46.99) | 1849.1% (4462.2%) | -0.0147 / -0.0284 | 0/20 | 0/2421 |
| m=0.02 | val | 0 | 1.0 | 1.030 | 41.53 ± 16.92 (94.27) | 3932.1% (9053.4%) | -0.0577 / -0.0860 | 0/20 | 0/5214 |
| m=0.02 | val | 0 | 2.0 | 1.030 | 90.29 ± 39.20 (192.26) | 8667.1% (18567.8%) | -0.1602 / -0.2224 | 0/20 | 8/19726 |
| m=0.05 | test | 0.05 | 0.5 | 1.380 | 25.85 ± 11.73 (59.38) | 1772.6% (4201.8%) | 0.0077 / -0.0142 | 17/20 | 0/1076 |
| m=0.05 | test | 0.05 | 1.0 | 1.380 | 41.52 ± 18.57 (92.25) | 2908.3% (6583.5%) | -0.0294 / -0.0549 | 1/20 | 0/2631 |
| m=0.05 | test | 0.05 | 2.0 | 1.380 | 81.11 ± 30.35 (154.98) | 5776.2% (11127.9%) | -0.1255 / -0.1938 | 0/20 | 0/13526 |
| m=0.05 | test | 0 | 0.5 | 1.380 | 19.21 ± 6.53 (36.65) | 1291.8% (2555.3%) | 0.0165 / 0.0071 | 20/20 | 0/643 |
| m=0.05 | test | 0 | 1.0 | 1.380 | 38.37 ± 13.24 (70.94) | 2679.8% (5039.5%) | -0.0256 / -0.0465 | 1/20 | 0/2275 |
| m=0.05 | test | 0 | 2.0 | 1.380 | 80.34 ± 27.02 (131.07) | 5720.5% (9395.5%) | -0.1239 / -0.1879 | 0/20 | 0/13029 |
| m=0.05 | val | 0.05 | 0.5 | 1.231 | 25.76 ± 11.74 (59.17) | 1992.5% (4706.9%) | 0.0077 / -0.0142 | 17/20 | 0/994 |
| m=0.05 | val | 0.05 | 1.0 | 1.231 | 41.42 ± 18.63 (92.12) | 3265.5% (7384.0%) | -0.0294 / -0.0549 | 1/20 | 0/2591 |
| m=0.05 | val | 0.05 | 2.0 | 1.231 | 80.97 ± 30.78 (156.19) | 6478.0% (12589.1%) | -0.1255 / -0.1938 | 0/20 | 0/13367 |
| m=0.05 | val | 0 | 0.5 | 1.231 | 19.14 ± 6.59 (36.73) | 1455.4% (2884.3%) | 0.0165 / 0.0071 | 20/20 | 0/672 |
| m=0.05 | val | 0 | 1.0 | 1.231 | 38.27 ± 13.36 (71.07) | 3009.4% (5673.9%) | -0.0256 / -0.0465 | 1/20 | 0/2255 |
| m=0.05 | val | 0 | 2.0 | 1.231 | 80.22 ± 27.43 (131.36) | 6417.1% (10571.8%) | -0.1239 / -0.1879 | 0/20 | 0/12942 |
| m=0.2 | test | 0.05 | 0.5 | 1.898 | 27.84 ± 10.39 (48.21) | 1366.5% (2439.6%) | 0.1554 / 0.1296 | 20/20 | 0/0 |
| m=0.2 | test | 0.05 | 1.0 | 1.898 | 44.29 ± 16.61 (75.44) | 2232.7% (3873.5%) | 0.1209 / 0.0842 | 20/20 | 0/0 |
| m=0.2 | test | 0.05 | 2.0 | 1.898 | 81.31 ± 26.03 (129.65) | 4182.8% (6729.2%) | 0.0323 / -0.0182 | 18/20 | 0/0 |
| m=0.2 | test | 0 | 0.5 | 1.898 | 19.03 ± 7.08 (31.64) | 902.2% (1566.7%) | 0.1671 / 0.1576 | 20/20 | 0/0 |
| m=0.2 | test | 0 | 1.0 | 1.898 | 37.92 ± 13.30 (61.35) | 1897.3% (3131.7%) | 0.1270 / 0.1070 | 20/20 | 0/0 |
| m=0.2 | test | 0 | 2.0 | 1.898 | 77.02 ± 23.57 (116.10) | 3957.1% (6015.5%) | 0.0361 / -0.0067 | 19/20 | 0/0 |
| m=0.2 | val | 0.05 | 0.5 | 1.684 | 27.70 ± 10.39 (47.81) | 1544.7% (2738.4%) | 0.1554 / 0.1296 | 20/20 | 0/0 |
| m=0.2 | val | 0.05 | 1.0 | 1.684 | 44.12 ± 16.60 (74.69) | 2519.0% (4334.4%) | 0.1209 / 0.0842 | 20/20 | 0/0 |
| m=0.2 | val | 0.05 | 2.0 | 1.684 | 81.06 ± 25.95 (128.13) | 4712.5% (7507.0%) | 0.0323 / -0.0182 | 18/20 | 0/0 |
| m=0.2 | val | 0 | 0.5 | 1.684 | 18.95 ± 7.10 (31.66) | 1025.0% (1779.5%) | 0.1671 / 0.1576 | 20/20 | 0/0 |
| m=0.2 | val | 0 | 1.0 | 1.684 | 37.79 ± 13.35 (61.37) | 2143.6% (3543.5%) | 0.1270 / 0.1070 | 20/20 | 0/0 |
| m=0.2 | val | 0 | 2.0 | 1.684 | 76.79 ± 23.62 (114.36) | 4458.9% (6689.2%) | 0.0361 / -0.0067 | 19/20 | 0/0 |

## Convergence notes
For each row, every die with realized margin ≤0 converged under the equilibrium solver except those counted as Newton cap hits in the table. In the tested negative-margin dies, 0 Newton cap hits means convergence; Anderson cap hits are not equilibrium-solver failures. At scale 2, some m=0.02 runs had Newton cap hits (see counts).

## Conclusions
- The nominal accuracy versus certificate trade-off is substantial: m=0.02 has the best nominal RMSE (val 1.030), m=0.05 is intermediate (val 1.231), and m=0.2 is much worse (val 1.684).
- At 10% entry mismatch (scale 1), m=0.02 loses the realized structural certificate on all dies; m=0.05 retains it on only 1/20 dies; m=0.2 retains it on all 20 dies, with mean margin about 0.127 (zero leak) or 0.121 (leak σ=0.05).
- At scale 2 (20% mismatch), even m=0.2 is not fully robust: the certificate fraction falls to 19/20 or 18/20; m=0.02 and m=0.05 lose it on every die.
- Accuracy degrades severely under the prescribed mismatch for every model, with raw RMSE often tens of units. Larger nominal margin improves certificate survival but does not prevent large mismatch-induced accuracy loss.
- Leak variation σ=0.05 changes margins little in this sample; it slightly increases RMSE, while mismatch scale is the dominant effect.

## Method notes
Each die is seeded deterministically by die index. Raw RMSE nominal is the evaluator’s clean-device baseline for that split. The supplied evaluator reports per-die `newton_cap_hits` and `anderson_cap_hits`; Anderson cap hits can occur even when the equilibrium solve converges. The report includes aggregated cap-hit counts, not per-die iteration traces.
