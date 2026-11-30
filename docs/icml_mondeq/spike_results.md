# CMOS monDEQ feasibility spike: go/no-go report

**Decision: GO-with-conditions for a focused research continuation; NO-GO for an ICML-ready hardware-robust claim today.** The nominal software model is feasible and competitive, but solver failures under aggressive training, mismatch/certificate collapse, and quantization currently fail important gates.

## 1. Verdict against handoff criteria

| Criterion | Result | Evidence / decision |
|---|---|---|
| (a) Solver converges well below max_iter, residual <1e-5, zero cap hits | **Conditional pass** | In the 4,000-sample checks, safeguarded Newton needed 7–10 iterations, had zero caps and mean residual about 3.4–4.0e-8. The 2e-2 LR training jobs did hit Newton's 200-iteration cap: F2 u-readout had max per-epoch batch cap counts 12/264/1; F1 uz-readout 7/2/1. Not a universal pass. Anderson-Euler at conservative beta and plain Euler frequently capped; Anderson-DR is the better fallback. `runs/robust/logs/conv_*.log`, `runs/solvers/m*_val.json`, `runs/f2_final/u_lr02_seed*.log`, `runs/f1_final/uz_lr02_seed*.log`. |
| (b) λ_min margin healthy throughout training | **Pass nominally; fail robustness** | Training minimum structural margin tracks configured m (0.02/0.05/0.2/0.5 sweep). Mismatch MC loses the realized certificate at small margins; 5-bit quantization also produces negative margin. Current m=0.2 still leaves 18–20/20 dies positive at 20% mismatch, but with severe accuracy loss. `runs/f2_final/pareto_m*.log`, `runs/robust/mc/*.json`, `runs/robust/mc_aware/*.json`. |
| (c) Gradients flow to all layers (FD-verified) | **Pass** | Dense IFT central finite differences check inputs and all named parameters, including frozen-die and output-compliance variants, with max relative error <1e-5; dense IFT/GMRES/unroll agree. `cmos_mondeq/tests/test_gradients.py`. |
| (d) Test RMSE competitive with Heun HR-KNet | **Pass on all three (Table I caveats)** | Three-seed F1 test 0.1162±0.0039 versus HR-KNet 0.1406; smooth2d 0.001039±0.000100 versus 0.0018. F2 u/LR=.01 val 0.5199±0.0142 and test 0.5906±0.0193 (rerun with per-job checkpoints) versus 1.2718, at 1,055 vs 1,069 params. Table I scale/split is uncertain and HR-KNet has not been retrained by us. LR=.02 runs are unstable (Newton caps). `runs/f1_final/*.log`, `runs/s2d_final/*.log`, `runs/f2_rerun/*.log`, `docs/icml_mondeq/baselines_and_protocol.md`. |

## 2. Method summary

The primary model is a shared-sense monotone Hopfield/crossbar DEQ: `du/dt = -Γu + Wσ(u) + Ux + b`, with positive diagonal leak Γ and leaky-tanh slope `0<σ'≤1`. The implementation parameterizes W so that `Γ−sym(W) ⪰ mI`: a Gram term supplies negative-semidefinite feedback, a skew term may represent reciprocal gyrator paths, and the structural margin m enforces a contraction/dissipativity certificate.

Important state-space distinction: the theorem is in **z=σ(u) space**, not a claim that `−sym(J_u)` is positive definite everywhere. For any monotone unit-Lipschitz σ, strong monotonicity of `Γσ⁻¹(z)−Wz` gives a unique equilibrium when `Γ−sym(W)⪰mI`; leaky tanh also yields global exponential ODE convergence. It is a Lyapunov/monotone-operator argument, not the false shortcut that the raw u-space Jacobian must be negative definite. Pointwise negative u-space eigenvalue fractions are diagnostics, not theorem violations.

Forward uses damped Newton with an analytic ideal Jacobian and residual-decreasing line search; compliance uses an autodiff Jacobian. Backward offers implicit dense transpose solve, matrix-free GMRES, and unrolled comparison. Solver uniqueness/ODE convergence does not guarantee Newton or Anderson convergence. Solvers compared include Newton, Anderson-accelerated Euler at three β values, Douglas–Rachford (DR), Peaceman–Rachford (PR), and Anderson-DR. Implementation detail/theorem: `docs/icml_mondeq/design.md` §B.4; `cmos_mondeq/model.py`, `cmos_mondeq/implicit.py`.

## 3. Accuracy: held-out test and validation RMSE

MonDEQ entries are mean±sample SD across completed seeds; raw and normalized metrics are separately reported. Paper Table I numbers are copied as supplied and are believed raw, but the table does not establish its scale/split. Tuned MLP scores are raw; the tuned JSON currently does not store normalized fields. Baseline MLP Table I is shown for context, not represented as our rerun.

| Dataset / configuration | Params | Val raw | Val norm | Test raw | Test norm |
|---|---:|---:|---:|---:|---:|
| F1 monDEQ, u, LR .01 (n=3) | 7,307 | 0.11329±0.00496 | 0.02277±0.00100 | 0.11625±0.00386 | 0.02337±0.00078 |
| F1 monDEQ, uz, LR .02 (n=3; caps occurred) | 7,364 | 0.09696±0.01572 | 0.01949±0.00316 | 0.09772±0.01477 | 0.01964±0.00297 |
| F1 HR-KNet Table I | 7,267 | 0.1406* | — | — | — |
| F1 Table I MLP | 6,821 | 0.1743* | — | — | — |
| F1 tuned MLP, SiLU, 400 ep (n=3) | 6,821 | 0.12329±0.00591 | — | 0.12355±0.00491 | — |
| F2 monDEQ, u, LR .01 (n=3; rerun†) | 1,055 | 0.51990±0.01423 | 0.001374±0.000038 | 0.59055±0.01932 | 0.001561±0.000051 |
| F2 monDEQ, uz, LR .01 (only 1 final evaluation) | 1,076 | 0.41880 | 0.001107 | 0.46976 | 0.001242 |
| F2 monDEQ, u, LR .02 (n=3; caps occurred) | 1,055 | 1.31080±0.16894 | 0.003465±0.000447 | 1.41869±0.20336 | 0.003750±0.000538 |
| F2 HR-KNet Table I | 1,069 | 1.2718* | — | — | — |
| F2 Table I MLP | 6,763 | 1.4310* | — | — | — |
| F2 tuned MLP, small budget, tanh (n=3) | 1,069 | 1.67596±0.13527 | — | 1.87981±0.18620 | — |
| F2 tuned MLP, large budget, tanh (n=3) | 6,763 | 0.46176±0.02933 | — | 0.51197±0.03187 | — |
| smooth2d monDEQ, u, LR .01 (n=3) | 8,063 | 0.001029±0.000107 | 0.003573±0.000371 | 0.001039±0.000100 | 0.003606±0.000346 |
| smooth2d HR-KNet Table I | 8,088 | 0.0018* | — | — | — |
| smooth2d Table I MLP | 9,937 | 0.0036* | — | — | — |
| smooth2d tuned MLP, SiLU (n=3) | 9,937 | 0.001150±0.000042 | — | 0.001171±0.000038 | — |

† Lead audit: the `runs/f2_final/*` runs (F2 u LR .01 and .02, uz LR .01 seed 1, and Pareto) were launched without `--checkpoint`, so they all saved to the shared default `cmos_mondeq_best.pt` while running concurrently. Their end-of-run test numbers may therefore come from another run's weights. Validation numbers are computed in the training loop and are valid. Reruns with per-job checkpoints are in `runs/f2_rerun/` (script `runs/rerun_f2_ckpt.sh`, summary `runs/f2_rerun/summarize.py`). Their validation numbers reproduce the originals exactly, which confirms the runs are deterministic. The F2 u/LR .01 row and the Pareto table now use the rerun test values. The F2 uz and LR .02 test values above were not rerun and remain unreliable. F1/smooth2d final runs used explicit checkpoints and are unaffected.
`*` Table I benchmark RMSE; protocol/source leaves scale and exact split uncertain. Normalized values use the run's standardized targets. Sources for our values: `runs/f1_final/u_lr01_seed*.log`, `runs/f1_final/uz_lr02_seed*.log`, `runs/f2_final/u_lr01_seed*.log`, `runs/f2_final/uz_lr01_seed*.log`, `runs/f2_final/u_lr02_seed*.log`, `runs/s2d_final/u_lr01_seed*.log`; MLP: `bench/results/mlp_tuned_friedman1.json`, `bench/results/mlp_tuned_friedman2.json`, `bench/results/mlp_tuned.json`, `bench/results/mlp_tuned_smooth2d.json`; Table I: `docs/icml_mondeq/baselines_and_protocol.md` and `docs/icml_mondeq/results_f2.md`.

## 4. Solver and convergence

The convergence check uses 4,000 samples/split, residual tolerance 1e-5 for iterative comparisons (Newton tightened to at most 1e-7), and six RK4 starts per sample. `−sym(J_u)` negativity is reported as a local diagnostic while the z-space structural certificate holds.

| m / split | Solver | Mean iters | p95 / max | cap hits | Residual / additional result |
|---|---|---:|---:|---:|---|
| .02 val | Newton | 9 | 9 / 9 | 0 | mean residual 3.74e-8 |
| .02 val | Anderson-Euler β=.485 | 74.96 | 95 / 100 | 77 | conservative beta stalls/caps |
| .02 val | Anderson-Euler β=.971 | 53.51 | 67 / 86 | 0 | max state error 2.11e-4 |
| .02 val | Anderson-Euler β=1 | 52.85 | 66 / 88 | 0 | max state error 2.05e-4 |
| .02 val | DR η=2.7016 / PR η=2.7016 | 34.36 / 20.84 | 46/51 / 27/34 | 0 / 0 | — |
| .02 val | Anderson-DR | 17.37 | 21 / 25 | 0 | max state error 1.62e-4 |
| .05 val | Newton | 9 | 9 / 9 | 0 | mean residual 3.81e-8 |
| .05 val | Anderson-Euler β=.432 | 72.00 | 88 / 100 | 9 | — |
| .05 val | Anderson-Euler β=.865 / 1 | 51.93 / 48.89 | 63/72 / 60/70 | 0 / 0 | — |
| .05 val | DR η=3.1765 / PR η=1.5883 | 34.52 / 19.37 | 48/54 / 22/24 | 0 / 0 | — |
| .05 val | Anderson-DR | 16.27 | 19 / 23 | 0 | max state error 1.84e-4 |
| .2 val | Newton | 7 | 7 / 7 | 0 | mean residual 4.03e-8 |
| .2 val | Anderson-Euler β=.366 / .732 / 1 | 44.59 / 31.34 / 27.93 | 53/64 / 36/42 / 33/37 | 0 / 0 / 0 | — |
| .2 val | DR η=1.4305 / PR η=1.4305 | 27.94 / 16.15 | 32/35 / 21/22 | 0 / 0 | — |
| .2 val | Anderson-DR | 15.26 | 17 / 18 | 0 | max state error 1.51e-4 |
| .02 / .05 / .2 test | RK4 ODE settle τ, mean (p95) | 24.74 (32.5) / 23.63 (28.5) / 10.30 (11.45) | — | 0 unsettled each | six starts/sample; time is dimensionless γmin·t |
| .02 / .05 / .2 test | Fraction with negative λmin(−sym Ju) | 100% / 99.075% / 39.25% | — | — | local sampled estimate; certificate remains in z-space |

Source: `runs/solvers/m{0.02,0.05,0.2}_val.json`, `runs/robust/logs/conv_*.log`, with method definitions in `cmos_mondeq/eval_convergence.py` and `cmos_mondeq/eval_solvers.py`. Anderson is not covered by the ODE theorem; its cap counts matter.

## 5. Margin Pareto (F2, 200 epochs, seed 0)

| Requested / observed minimum m | Best validation raw / norm | Test raw / norm | Newton max training-batch iters | Cap hits | Params |
|---:|---:|---:|---:|---:|---:|
| .005 / .0050 | .75973 / .002008 | .83425 / .002205 | 12 | 0 | 1,055 |
| .01 / .0100 | .74245 / .001963 | .81875 / .002164 | 12 | 0 | 1,055 |
| .02 / .0200 | .69997 / .001850 | .78089 / .002064 | 11 | 0 | 1,055 |
| .05 / .0500 | .83394 / .002205 | .96003 / .002538 | 10 | 0 | 1,055 |
| .1 / .1000 | .81658 / .002159 | .94265 / .002492 | 8 | 0 | 1,055 |
| .2 / .2000 | 1.19366 / .003155 | 1.40722 / .003720 | 7 | 0 | 1,055 |
| .5 / .5000 | 1.76190 / .004658 | 1.99750 / .005280 | 6 | 0 | 1,055 |

All are single-seed sweeps. The test column comes from the per-checkpoint rerun in `runs/f2_rerun/pareto_m*.log`. The original runs shared one default checkpoint file, which produced a bogus m=.2 test value of 48.16. The rerun validation numbers match the originals exactly. Accuracy is roughly flat for m ≤ 0.1 and degrades above that, so m=0.1 costs little nominal accuracy and buys mismatch headroom.

## 6. Mismatch, ablations, quantization, compliance

### Nominal-trained mismatch MC (20 dies; F2)

| Trained margin / die σ | Nominal test raw | Test raw under mismatch mean±SD (worst) | Positive certificate dies | Newton cap hits / Anderson cap hits |
|---|---:|---:|---:|---:|
| .02 / 5% | 1.103 | 26.61±10.03 (50.02) | 0/20 | 0 / 3,411 |
| .02 / 10% | 1.103 | 45.23±16.38 (76.29) | 0/20 | 0 / 6,904 |
| .05 / 5% | 1.380 | 25.85±11.73 (59.38) | 17/20 | 0 / 1,076 |
| .05 / 10% | 1.380 | 41.52±18.57 (92.25) | 1/20 | 0 / 2,631 |
| .2 / 5% | 1.898 | 27.84±10.39 (48.21) | 20/20 | 0 / 0 |
| .2 / 10% | 1.898 | 44.29±16.61 (75.44) | 20/20 | 0 / 0 |

At 20% mismatch, certificate survival falls to 0/20 (.02), 0/20 (.05), and 18/20 (.2); accuracy remains badly degraded. MC source/results: `runs/robust/mc/*.json`; detailed aggregation: `docs/icml_mondeq/results_mismatch.md`.

### Component ablation (20 dies, 10% variation)

| Trained margin | Nominal raw | Perturbation | Mismatch RMSE mean (worst) | Newton caps |
|---:|---:|---|---:|---:|
| .02 | .980 | all W | 33.95 (64.90) | 0 |
| .02 | .980 | diagonal W | 12.61 (21.44) | 0 |
| .02 | .980 | off-diagonal W | 34.72 (52.67) | 0 |
| .02 | .980 | leak | 31.18 (49.15) | 0 |
| .02 | .980 | input U | 41.81 (84.02) | 0 |
| .02 | .980 | readout | 24.67 (43.06) | 0 |
| .02 | .980 | all W+leak+U+readout | 54.93 (104.55) | 0 |
| .2 | 1.550 | all W | 36.53 (55.46) | 0 |

Source: `runs/mm_diag/diagnose.json`; these are component-isolated behavioral diagnostics, not a proof that non-W errors are harmless.

### Mismatch-aware training, mismatch-aware MC and stress modifications

Mismatch-aware training used fresh device perturbations; MC used 20 dies, held-out test, and listed independent lognormal σ_gm. `positive margin fraction` is certificate survival among dies.

| Model / trained m | MC σ | Nominal raw | MC RMSE raw mean±SD | Positive margin fraction |
|---|---:|---:|---:|---:|
| aware m=.02 | 3% | 4.201 | 5.459±0.693 | 10/20 |
| aware m=.02 | 5% | 4.201 | 7.075±1.279 | 0/20 |
| aware m=.02 | 10% | 4.201 | 12.074±2.792 | 0/20 |
| aware m=.1 | 3% | 4.604 | 5.735±0.862 | 20/20 |
| aware m=.1 | 5% | 4.604 | 7.189±1.513 | 20/20 |
| aware m=.1 | 10% | 4.604 | 11.817±3.198 | 15/20 |
| quantized m=.02, 5-bit | 3% | 4.230 | 7.618±2.169 | 0/20 |
| quantized m=.02, 5-bit | 10% | 4.230 | 21.891±7.682 | 0/20 |

Mismatch-aware training does not preserve nominal certificate reliably at m=.02; m=.1 improves survival but still loses 5/20 at 10%. Quantization breaks the certificate even before mismatch (realized margin negative; mean -0.0687 for 3% MC). Sources: `runs/robust/mc_aware/*.json`, `runs/robust/train_mismatch_m0.02.log`, `runs/robust/train_mismatch_m0.1.log`, `runs/robust/train_quantize_m0.02.log`.

Compliance-on training at m=.02 finished 200 epochs, had zero logged Newton cap hits and max 9 training-batch iterations; best validation raw RMSE 1.6869, held-out raw test 1.7934, minimum structural margin .02. This is an empirical result only: compliance breaks the nominal z-space proof and the implementation's provisional rail factors are not characterized. Source: `runs/robust/train_compliance_m0.02.log`; model constants/caveat: `docs/icml_mondeq/design.md` §B.4 implementation audit.

## 7. Caveats

- One fixed synthetic split; three seeds for primary accuracy runs, one seed for Pareto. F2 `uz` results are incomplete (only one of three logs has final test evaluation).
- HR-KNet Table I scale and split are uncertain; HR-KNet is not yet retrained on our frozen split. Tuned MLP helps show context but training/tuning protocol is not fully equalized.
- Repository default mismatch σ=10% is a stress assumption, not measured GF22FDX yield. The available illustrative Pelgrom-only estimate is ~3% single-device current or ~4.2% pair mismatch at the planned 3 μm² sizing, derived with assumed A_VT; it is not a measured full-OTA gm distribution. See `docs/icml_mondeq/mismatch_realism.md`.
- Newton has no global convergence guarantee despite damping/backtracking; actual cap hits occurred in the LR=.02 F1/F2 training jobs. Quantized W currently violates the structural margin, and compliance is only empirically checked.
- CPU-only runs; wall times are machine contention dependent. MC die counts are modest (20). Sampled Jacobian eigenvalues are diagnostics, not global certificates.
- Kaggle HR-KNet mismatch bundle is prepared but unrun (needs user credentials); Spectre MC deck is also unrun. `kaggle/hrknet_f2_mismatch/`, `spice_mc/`.

## 8. Next steps toward an ICML-quality result

1. Add Anderson-DR as damped/restarted training fallback and record residual/cap statistics per batch; fail runs closed on any non-converged equilibrium.
2. Design certificate-preserving quantization (project/round then restore structural margin), with leak trim only if physically observable and programmable; sweep margin against characterized mismatch rather than choosing it from nominal fit alone.
3. Retrain/evaluate HR-KNet head-to-head on identical data/splits, including the prepared Kaggle mismatch benchmark; verify paper Table I metric units.
4. Run Spectre MC and DC parity against the behavioral device model; extract full OTA gm/Isat/offset covariance and compliance behavior at target sizing/temperature.
5. Expand to multiple public UCI/MNIST tasks, multiple frozen splits, and ≥5 seeds; report normalized/raw metrics, exact parameter budgets, runtime and uncertainty.
6. Build the paper outline around the corrected z-space theorem, solver convergence evidence, and explicit hardware/mismatch limitations; make no hardware-yield claim before circuit MC.

## Reproduction / aggregation artifacts

`runs/aggregate_spike.py` parses epoch logs and JSON inputs and writes the machine-readable aggregate `runs/spike_tables.json`; invocation: `venv/bin/python runs/aggregate_spike.py`. Files above are cited at each result group; source protocol/theory: `docs/icml_mondeq/design.md`, `docs/icml_mondeq/baselines_and_protocol.md`.


## 9. HR-KNet head-to-head (added 2026-11-30, lead)

**How it was run.** HR-KNet was retrained by us on Kaggle (T4 GPU) with the historical Friedman2 recipe: 400 epochs, Huber loss, 1,049 trainable parameters in the current `hw-refactor` code (Table I lists 1,069). Two variants: nominal training, and mismatch-aware training (`--hw-mismatch-sigma isat=0.05,g=0.10,a=0.01,b=0.01,theta=0.1`). Both used our frozen data, with the same validation split and the held-out seed-2027 test split.
- Kernel: `awekill/hr-knet-friedman2-device-mismatch`.
- Code: shipped as the private dataset `awekill/kirchhoffnet-hw-refactor-code`, source commit `c39fc14`.
- Mismatch evaluation: the notebook's checkpoint lookup failed, so the 20-die evaluation was run afterwards on CPU with `kaggle/hrknet_f2_mismatch/run_eval_local.sh`.
- Outputs: `kaggle/hrknet_f2_mismatch/output/eval_{F2,F2mm}_{val,test}.json`; summary script `kaggle/hrknet_f2_mismatch/summarize_eval.py`.

**Nominal accuracy (raw RMSE)**

| Model (Friedman2) | Params | Val | Test |
|---|---:|---:|---:|
| HR-KNet, our rerun, nominal training | 1,049 | 5.84 | 6.30 |
| HR-KNet, our rerun, mismatch-aware training | 1,049 | 11.53 | 12.10 |
| HR-KNet, paper Table I | 1,069 | 1.27* | — |
| monDEQ, nominal (3 seeds) | 1,055 | 0.520 ± 0.014 | 0.591 ± 0.019 |

Our HR-KNet rerun with the paper recipe is about 4.6× worse than Table I. Either Table I used a different metric or split, or the current code branch does not reproduce that run. Against our own rerun on identical data, the monDEQ is about 10× more accurate at the same budget.

**Under mismatch (test split, 20 frozen dies, raw RMSE mean (worst)).** HR-KNet's "g-only" setting mismatches only OTA gm. That is the closest match to our per-crossbar-entry gm mismatch.

| Model | Nominal | 5% gm | 10% gm | default dict ×1 (gm 10%, Isat 5%, a/b 1%, θ 0.1) |
|---|---:|---:|---:|---:|
| HR-KNet, nominal training | 6.30 | 19.2 (40.0) | 36.4 (86.1) | 44.5 (151) |
| HR-KNet, mismatch-aware training | 12.10 | 15.2 (21.5) | 21.4 (36.2) | 24.3 (63.0) |
| monDEQ m=0.1, trained at 10% (val split†) | 4.60 | 7.19 (10.3) | 11.8 (18.9) | — |
| monDEQ m=0.15, trained at 11.6% | 4.82 | 7.78 (12.6) at 7% | 11.2 (20.6) at 11.6% | — |
| MLP 1,069, mismatch-aware (val, weights) | 15.8 | 23.6 | 38.5 (57.7) | — |

† from `runs/robust/mc_aware/train_mismatch_m0.1.json` (val split); the m=0.15 row is the test split from `runs/mm_sigma/mc/s0.116_m0.15.json`.

**Reading.** Under comparable gm mismatch, the mismatch-aware monDEQ has about half the error of mismatch-aware HR-KNet (≈11–12 vs 21.4 at 10–11.6%) and about a third of the error of a mismatch-aware MLP.

**Caveats.**
- The mismatch models are not identical. HR-KNet's per-edge OTA gm draw and our crossbar-entry draw represent the same physical effect at different granularity, and our model does not yet include Isat, offset or input/readout mismatch.
- HR-KNet is a single seed.
