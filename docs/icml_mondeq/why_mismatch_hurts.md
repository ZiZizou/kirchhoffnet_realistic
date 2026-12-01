# Why device mismatch hurts the CMOS monDEQ: how, where, and what to do

Lead write-up, 2026-11-30. All numbers are Friedman2 (target std ≈ 378 raw units) at about 1,055 parameters, in raw RMSE unless stated. Sources are cited per section.

## 1. Mismatch is not noise

- **Noise** (thermal, kT/C, flicker) changes from moment to moment. It averages out over time or repeated evaluations, and it is the same statistical process on every chip.
- **Mismatch** is drawn once at fabrication and then frozen. Each chip carries a slightly different *fixed* set of weights: every crossbar gm, leak, input and readout transconductor is off by its own percentage, forever.
- Averaging over time does not help. Each chip is effectively a *different network* that was never trained.
- "Neural networks are robust to noise" usually refers to input noise or dropout-like perturbations, and mostly to *classification*. There an output only has to stay on the right side of a decision boundary, so small errors cost nothing.

## 2. Our task is a precision task, so every bit of error shows

- The nominal monDEQ reaches 0.59 test RMSE. That is **0.16% of the target standard deviation**, comparable to a 10–11-bit regression.
- Any perturbation that moves the output by 1% of the target spread shows up as a 6× larger RMSE.
- After mismatch-aware training, 10.8 raw at 11.6% mismatch is **2.9% of target std (R² ≈ 0.9992)**. As an analog regressor that is good; it only looks "humongous" next to the hyper-precise nominal digital-equivalent model.
- An MLP collapses the same way under the same perturbation: 61.8 raw at 10% with nominal training, 38.5 mismatch-aware (`bench/results/mlp_mismatch.json`).

## 3. How it hurts: a first-order picture

Each weight w is realized as w·(1+ε) with ε ~ N(0, σ²) independent per device. To first order the output error is

δy ≈ Σ_i (∂y/∂w_i)·w_i·ε_i, so std(δy) ≈ σ · S, with S = sqrt(Σ_i (w_i ∂y/∂w_i)²).

Two consequences, both visible in the data:

1. **Error grows linearly with σ.** For the model trained at 3.5% (margin 0.1), the excess error over nominal is 4.5 / 9.1 / 18.8 raw at σ = 3.5 / 7 / 14% (`runs/mm_sigma/mc/s0.035_m0.1.json`). Halving σ halves the error.
2. **S is large when the output is a small difference of large terms.** A nominally trained network uses large, cancelling contributions to hit 0.16% precision, so S is big: ≈ 4 raw per 1% σ. Mismatch-aware training (a fresh die every batch) minimizes E[loss] ≈ nominal loss + σ²S². This acts as a regularizer that pushes the network to flatter, less cancelling solutions:
   - At margin 0.25, trained at 11.6%: S ≈ 0.76 raw per 1% σ, about 5× less sensitive.
   - The price is a higher nominal floor (0.59 → 6.3). With only about 1k parameters, robustness costs capacity.

## 4. Where it hurts: component ablation

10 dies, 1,000 validation samples, mismatch applied to one component at a time (`runs/mm_diag/diagnose.json`, `runs/mm_sigma/s0.116_m0.25_diag.json`).

| Mismatch on (σ) | Nominal-trained model (10%) | Mismatch-aware model, trained on W only (11.6%) |
|---|---:|---:|
| none | 0.98 | ≈6.3 |
| crossbar W, all | 34.0 | **11.1** |
| crossbar W, diagonal only | 12.6 | 6.1 |
| crossbar W, off-diagonal only | 34.7 | 11.1 |
| leak Γ | 31.2 | 23.2 |
| input transconductors U | 41.8 | **51.3** |
| readout transconductors | 24.7 | **26.4** |
| everything | 54.9 | **64.8** |

**Key finding.** Our mismatch-aware training only perturbed the crossbar W, so the network became robust *only to W* (34 → 11). The input, readout and leak transconductors were never perturbed during training, and they now dominate the error. "Are we doing noise-aware training?" Yes, but only for one of the four sets of devices. The 10.8 we reported covers W mismatch only. With everything mismatched it is about 52–65.

## 5. What the damage actually is: the features survive, the readout's coordinates don't

The experiment (`runs/mm_diag/readout_recal.py`): put mismatch on *all* components at 11.6%. Then, per die, refit only the linear readout (plus the skip path) by least squares on 256 calibration samples measured on that die, and test on the held-out split.

| Model | Nominal | All-component mismatch, before | After per-die readout refit |
|---|---:|---:|---:|
| Mismatch-aware (W-trained), m=0.25 | 6.28 | 51.6 mean / 91.5 worst | **7.9 / 10.8** |
| Nominal-trained, m=0.02 | 0.61 | 72.6 / 168 | **10.0 / 19.8** |

Results: `runs/mm_sigma/s0.116_m0.25_recal_s0.116.json`, `runs/f2_rerun/u_lr01_seed0_recal_s0.116.json`.

- About 85–90% of the damage is removed by re-learning ~26 output weights per chip.
- Interpretation: the mismatched equilibrium state is still a rich, informative feature map. Mismatch mostly *rotates and rescales* it relative to what the factory-trained readout expects.
- Because mismatch is static, a one-time per-chip calibration of the output layer (digital, or programmable output gm) can measure it and remove most of it. That is impossible for real noise.

## 6. Would moving to strong inversion help? Yes, by roughly the gm/Id ratio

From first principles, a mirror's current mismatch is σ(I)/I ≈ (gm/Id)·σ(ΔVth) (+ a small β term). Weak inversion maximizes gm/Id (≈34 /V), which maximizes the conversion of threshold mismatch into current mismatch. Spectre (`spice_mc/inv_sweep.scs`, `spice_mc/inv_extract.py`) on the same RVT 2 µm × 1 µm, nf=2 mirror, sweeping only the bias current, 200 mismatch runs each:

| Bias | Vgs − Vth | gm/Id | σ(I)/µ |
|---|---:|---:|---:|
| 28 nA | −184 mV | 33.9 /V | 11.9% |
| 280 nA | −113 mV | 30.4 /V | 12.0% |
| 2.8 µA | −20 mV | 19.1 /V | 6.9% |
| 14 µA | +91 mV | 11.0 /V | **3.7%** |
| reference 40u/300n NF16, 28 nA | | 34.4 /V | 10.8% |

The mismatch tracks gm/Id almost exactly, giving σ(ΔVth) ≈ 3.5 mV. Moving the OTAs into strong inversion cuts gm mismatch by about 3×, and mismatch error is linear in σ.

**Cost.** 500× more current per OTA (28 nA → 14 µA). With about 570 OTAs at 0.8 V that is ~13 µW → ~6 mW (rough; excludes bias generation). But gm rises about 160×, so settling (τ ≈ C/gm) is ~160× faster. **Energy per inference ∝ C/(gm/Id), so it rises only about 3×**, matching the 3× mismatch improvement, *if* the extra speed is used (or C is reduced, within kT/C-noise limits).

## 7. Recommended plan

1. **Train with mismatch on every component**: W, leak, U, readout, plus Isat/offset terms. This is the cheapest fix and directly addresses §4.
2. **Per-chip output calibration**: a least-squares refit of the readout on a few hundred samples. It recovers most of the loss (§5) and is cheap in hardware if the readout weights are programmable or digital. A natural paper story: certificate-guaranteed settling + factory-trained weights + a tiny per-die linear trim.
3. **Bias point**: weak inversion gives the lowest power but ~11% gm mismatch. Moderate/strong inversion (2.8–14 µA) gives 7%/3.7% at about 3× energy per inference if the speed is used. Choose after (1)+(2), since those may make weak inversion acceptable.
4. Then re-run the HR-KNet comparison with matched all-component mismatch.


## 8. Trim bits: what per-OTA trimming would buy (added 2026-11-30, lead)

**Model of a trim.** After fabrication, each OTA's gain is measured and corrected by a k-bit trim DAC spanning ±R around nominal. The residual mismatch is the trim quantization error: uniform with σ_res = (2R/2^k)/√12.

With R = ±35% (≈3σ of the 11.6% sign-off mismatch):

| Trim bits | Step | Residual σ |
|---:|---:|---:|
| 4 | 4.4% | 1.26% |
| 5 | 2.2% | 0.63% |
| 6 | 1.1% | 0.32% |

Gm-measurement error is ignored here.

**Result.** The nominal-trained model (test 0.61 raw) was evaluated with residual mismatch on *all* components (W, leak, U, readout), 10 dies. The per-die readout refit uses 256 calibration samples. Sources: `runs/mm_diag/readout_recal.py`, `runs/f2_rerun/u_lr01_seed0_recal_s*.json`.

| Residual σ (trim) | No further calibration, mean / worst | + per-die readout refit, mean / worst |
|---:|---:|---:|
| 11.6% (no trim) | 72.6 / 168 | 10.0 / 19.8 |
| 1.26% (4-bit) | 7.79 / 15.3 | **1.25 / 1.63** |
| 0.63% (5-bit) | 3.94 / 7.59 | **0.84 / 0.97** |
| 0.32% (6-bit) | 2.08 / 3.88 | 0.71 / 0.74 |

**Takeaways.**
- A 4–5-bit per-OTA trim plus a per-die readout refit brings the *nominally trained, most accurate* model to ≈0.8–1.3 raw RMSE under all-component mismatch. That beats our HR-KNet rerun's *nominal* 6.3 and matches Table I's 1.27.
- Error stays linear in σ_res, as predicted in §3.
- Trim and readout refit are complementary. Trim shrinks σ; the refit absorbs what is left.
