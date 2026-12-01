# Prior Art Audit & Positioning for CMOS Monotone Equilibrium Networks

**Date:** 1 December 2026  
**Target Venue:** ICML (Main Track)

---

## 1. Executive Verdict on Novelty

### What is NOT new (do not claim)
1. **The $z$-space uniqueness/stability condition itself.** Guaranteeing a unique, globally asymptotically stable equilibrium for a continuous-time recurrent circuit with monotonic activations and non-symmetric weights via a diagonal leak + symmetric-part margin is a special case of classical Lyapunov diagonal stability (Forti & Tesi, 1995; Kaszkurewicz & Bhaya, 2000) combined with monDEQ parameterization (Winston & Kolter, 2020).
2. **"Analog circuits solve equilibria for free."** Established across Hopfield/CNN circuits, analog sparse coding / LCA on FPAAs (Rozell et al., 2008; Shapero, Rozell, & Hasler), Equilibrium Propagation on resistive networks (Kendall et al., 2020; Dillavou et al., 2022, 2024), and passive RTGD realizations of monDEQs (Chaffey, 2025).
3. **"Monotonicity margin buffers weight perturbations."** Proven for bounded worst-case spectral perturbations (digital weight quantization on $W$) by Li, Leong, & Chaffey (2026).

### What IS genuinely open and defensible
No existing work addresses **disordered, standard-CMOS equilibrium networks** (integrable OTA-C / $g_m$-C circuits with weak-inversion $\tanh$ saturation and active gyrators—no ideal transformers or emerging memristors) with:
1. **Tight, non-asymptotic probabilistic yield certificates** via structured random matrix theory (RMT) for *random, static, multiplicative* device mismatch across all circuit blocks ($W$, leak, $U$, readout, skip), plus a **Differentiable Yield-Certified Training** objective that leapfrogs worst-case spectral bounds.
2. **Width-vs-Precision scaling in disordered equilibrium networks:** proving and demonstrating that once stability is certified, static internal disorder preserves feature expressivity, allowing **zero-trim** overparameterized disordered crossbars + lightweight per-die linear readout to match high-precision trimmed models at lower cost.
3. **Continuous-time streaming tracking DEQs:** leveraging global contraction ($\mu > 0$) so the circuit never resets and tracks moving equilibria $z^*(x(t))$ in real time with a closed-form **margin = tracking bandwidth** bound, validated with foundry-grounded GF22FDX Spectre Monte Carlo mismatch and end-to-end converter-inclusive energy.

---

## 2. Prior Art Breakdown (5 Buckets)

### Bucket A: Stability Theory for Continuous-Time Neural Circuits
- **Forti, M. & Tesi, A. (1995).** *"New conditions for global stability of neural networks with application to linear and quadratic programming problems."* *IEEE Transactions on Circuits and Systems I*, 42(7), 354–366.
  - Proves existence, uniqueness, and global asymptotic stability (GAS) for both symmetric and **non-symmetric** continuous-time neural circuits with general non-decreasing activations via **Lyapunov diagonal stability** and Lur'e–Postnikov Lyapunov functions.
- **Kaszkurewicz, E. & Bhaya, A. (2000; 2nd ed. 2012).** *Matrix Diagonal Stability in Systems and Computation.* Birkhäuser / Springer.
  - Formalizes diagonal stability ($A^T D + D A < 0$) and diagonal Lyapunov functions for Hopfield, Cohen–Grossberg, and Lur'e-type recurrent neural networks.
- **Positioning:** Cite explicitly; frame our parameterization as a trainable, CMOS-realizable instantiation of Lyapunov diagonal stability / monotone operators rather than a new stability theorem.

### Bucket B: Monotone & Contracting Implicit ML Models (Digital)
- **Winston, E. & Kolter, J. Z. (2020).** *"Monotone Operator Equilibrium Networks."* *NeurIPS 2020* (`arXiv:2006.08591`).
  - Introduces monDEQ: guaranteed unique fixed points and convergent operator-splitting solvers via monotone weight parameterization.
- **Revay, M., Wang, R., & Manchester, I. R. (2020).** *"Lipschitz Bounded Equilibrium Networks."* (`arXiv:2010.01732`).
  - Unconstrained parameterization enforcing well-posedness and strict Lipschitz bounds for equilibrium networks with monotone, slope-restricted activations.
- **Jafarpour, S., Davydov, A., Proskurnikov, A. V., & Bullo, F. (2021).** *"Robust Implicit Networks via Non-Euclidean Contractions."* *NeurIPS 2021* (`arXiv:2106.03194`).
  - Introduces NEMON using $\ell_\infty$ contraction theory for well-posedness and adversarial robustness.
- **Positioning:** Purely digital ML models; no physical circuit realization, no static multiplicative hardware disorder, no continuous-time streaming tracking, and no converter-inclusive energy comparison.

### Bucket C: Direct monDEQ $\leftrightarrow$ Hardware & Perturbation Prior Art (**Closest Competitors**)
- **Chaffey, T. L. (2025).** *"Circuit realization and hardware linearization of monotone operator equilibrium networks."* (`arXiv:2509.13793`, Sept 2025).
  - Proves a 1-to-1 correspondence between passive **RTGD** circuits (Resistors, ideal Transformers, Gyrators, Diodes) and **ReLU monDEQs**, and introduces *hardware linearization* for in-situ analog gradient computation.
  - **Key differences:** RTGD relies on passive LTI networks with **ideal transformers** and diodes (not standard integrable CMOS), assumes ReLU and ideal/nominal components, and focuses on in-situ gradient synthesis. We target **standard CMOS OTA-C** ($\tanh$, active gyrators), foundry-grounded 22FDX mismatch, probabilistic yield certification, and zero-trim / minimal-calibration inference.
- **Li, J., Leong, P. H. W., & Chaffey, T. L. (2026).** *"Quantization Robustness of Monotone Operator Equilibrium Networks."* (`arXiv:2603.10562`, March 2026).
  - Models digital weight quantization as a bounded spectral perturbation $\Delta W$: proves solver convergence persists when $\|\Delta W\|_2 < m$ (the monotonicity margin) and bounds fixed-point displacement by perturbation size $\times$ condition number.
  - **Key differences:** Analyzes deterministic, bounded *digital quantization* on $W$ only, using worst-case spectral-norm bounds. We address **random, static, multiplicative CMOS mismatch across every circuit block** ($W$, leak, $U$, readout, skip, $I_{\text{sat}}$, offset) at $\sigma_{gm} \approx 11.6\%$, derive tight **structured-RMT probabilistic yield bounds** + a **Differentiable Yield Objective**, and show how **width beats precision** when internal weights are left untrimmed.

### Bucket D: Physical / Analog Equilibrium & Continuous-Time Circuits
- **Locally Competitive Algorithm (LCA) / Analog Sparse Coding:** Rozell et al. (2008); Shapero, Rozell, & Hasler (CMOS / FPAA spiking & analog LCA).
  - Solves a *fixed* convex objective (LASSO) rather than a *learned* end-to-end DEQ with implicit differentiation and yield-certified weights.
- **Equilibrium Propagation & Deep Resistive Networks:** Scellier & Bengio (2017); **Kendall, J., Pantone, R., Manickavasagam, K., Bengio, Y., & Scellier, B. (2020)** (*"Training End-to-End Analog Neural Networks with Equilibrium Propagation"*); **Dillavou, S., Stern, M., Liu, A. J., & Durian, D. J.** (*Phys. Rev. Applied* 2022; *PNAS* 2024 Contrastive Local Learning Networks).
  - **Key differences:** Energy-based **symmetric/reciprocal** resistor or memristor networks trained via local contrastive updates. We support **non-symmetric** couplings (gyrators), use standard CMOS OTAs (no emerging memory), certify global uniqueness per mismatched die, and train via exact implicit differentiation.
- **KirchhoffNet:** **Gao, Z., Sun, F., Rohrer, R., & Boning, D. S. (2023/2024).** *"KirchhoffNet: A Scalable Ultra Fast Analog Neural Network."* *ICCAD 2024* (arXiv 2023).
  - Maps analog circuits to **finite-time Neural ODEs** sampled at fixed $t$, not equilibrium models. Unconstrained DEQ extensions of KirchhoffNet fail to converge.

### Bucket E: Analog AI Mismatch-Aware Training (Feedforward IMC)
- **Joshi, V., Le Gallo, M., Haensch, S., Sebastian, A., et al. (2020).** *"Accurate deep neural network inference using computational phase-change memory."* *Nature Communications*, 11, 2473.
  - Introduces noise-aware training and batch-normalization compensation for feedforward PCM crossbars.
- **Key differences:** Feedforward analog IMC requires **ADCs between every layer** (dominating energy), and mismatch only degrades accuracy. In a **recurrent equilibrium circuit**, mismatch can destroy **stability and uniqueness itself**, while continuous-time settling eliminates all internal ADCs.

---

## 3. Positioning Matrix

| Work | Hardware Model | Activation / Coupling | Guaranteed Uniqueness | Static Device Mismatch | Mismatch-Aware Train / Calib | End-to-End Energy (w/ Converters) |
|---|---|---|---|---|---|---|
| **Winston & Kolter (2020)** | Digital | ReLU / general | Yes | No | No | No |
| **Chaffey (2025)** | Passive RTGD (ideal xfmr + diodes) | ReLU / gyrator | Yes (nominal) | No | No | No |
| **Li, Leong & Chaffey (2026)** | Digital (quantized $W$) | ReLU / general | Yes ($\|\Delta W\|_2 < m$) | Digital quant only | No | No |
| **Kendall (2020) / Dillavou (2024)** | Resistive / memristor | Diode / symmetric | Energy min (symmetric) | Self-learning in-situ | In-situ EP / CLLN | No |
| **KirchhoffNet (2024)** | Analog ODE circuit | Finite-time ODE | No (not equilibrium) | Limited | No | Partial |
| **Joshi et al. (2020)** | Feedforward PCM IMC | Layered (ADC/layer) | N/A | Yes (PCM) | Yes (NAT + BN) | IMC only |
| **Ours (CMOS-monDEQ)** | **Standard CMOS OTA-C (22FDX)** | **$\tanh$ / sym + gyrator** | **Probabilistic RMT yield + per-die cert** | **Yes (all blocks, 22FDX MC)** | **Yield-cert train + zero-trim width scaling / readout refit** | **Yes (equal-accuracy, w/ DAC+ADC)** |
