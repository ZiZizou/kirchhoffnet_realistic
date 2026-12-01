# ICML Strategy & Selected Moonshots

**Date:** 1 December 2026  
**Deadlines:** ICML Abstract ~14 Jan | Full Paper ~22 Jan (~6.5 weeks)

---

## 1. Diagnosis: Why the Previous Scope Felt Incremental

An earlier framing centered on:
1. Porting monDEQ to a GF22FDX $g_m$-C OTA network with Spectre curves, and
2. Mitigating mismatch via noise-aware training + trim bits + readout refit

would read to an ICML Area Chair as a **strong circuits/CAD paper (TCAS-I / DAC / ICCAD)** or a **borderline ICML accept**, rather than a Strong Accept.

### Lessons from Non-LLM ICML Best / Outstanding Papers (2022–2024)
Surveying non-transformer winners—**D-Adaptation** (Defazio & Mishchenko, ICML 2023), **Discrete Diffusion via Data Ratios / SEDD** (Lou, Meng, & Ermon, ICML 2024), **Information Complexity of SCO** (Attias et al., ICML 2024), **Stable Conformal Prediction Sets** (Ndiaye, ICML 2022), and **Learning Mixtures of LDS** (Chen & Poor, ICML 2022)—reveals four consistent traits:
1. **A sharp, general mathematical principle or fundamental limit**—not a bag of engineering mitigations.
2. **Generality beyond a single hardware artifact**—the ML/dynamical-systems theory stands on its own and is grounded in real CMOS physics.
3. **Flipping a hardware bug into a theoretical/algorithmic insight** (e.g., a scaling law or phase transition).
4. **A capability or tradeoff digital baselines cannot match**—moving beyond "10× cheaper on a 1k-parameter toy regression."

---

## 2. The Three Selected Pillars for ICML

We combine three mutually reinforcing ideas into a single cohesive paper:

> **Working Title:** *Certified Computation in Disordered Equilibrium Networks: Random-Matrix Yield Bounds, Width-vs-Precision Scaling, and Real-Time CMOS Realization*

### Pillar 1 (Moonshot 2): Structured-RMT Yield Certification & Differentiable Yield-Certified Training
- **Gap addressed:** Li, Leong, & Chaffey (2026) give a worst-case spectral-norm perturbation bound $\|\Delta W\|_2 < m$ for digital quantization. For random, static, multiplicative device mismatch ($\tilde{W}_{ij} = W_{ij}(1 + \epsilon_{ij})$, $\tilde{\ell}_i = \ell_i(1 + \eta_i)$), worst-case bounds are overly conservative and ignore weight structure.
- **Core idea:**
  - Use **structured random matrix theory** (matrix Bernstein / Bandeira–van Handel bounds on $\Delta W = W \odot E$) to derive a **tight, closed-form, non-asymptotic probabilistic yield bound**:
    $$\mathbb{P}_{\text{die}}\Big(\lambda_{\min}\big(D_{\tilde{\ell}} - \tfrac{1}{2}(\tilde{W} + \tilde{W}^T)\big) > 0\Big) \ge 1 - \delta$$
    expressed directly in terms of the row/column $\ell_2$ norms of $W$, the diagonal leak $\ell$, and mismatch $\sigma$.
  - Convert this bound into a **Differentiable Yield Regularizer** during training: rather than imposing a blunt uniform margin $m$ (which sacrifices accuracy), training selectively regularizes the *high-leverage* weights that dominate the spectral perturbation variance.
  - Demonstrate a sharp **stability yield phase transition** vs. $\sigma$ and show that Yield-Certified Training dominates uniform-margin monDEQ on the accuracy–yield Pareto frontier across any disordered hardware (CMOS, memristive, photonic, quantized).

### Pillar 2 (Moonshot 1): Width Beats Precision — Certified Zero-Trim Disordered Equilibrium Networks
- **Empirical clue already observed:** Under 11.6% mismatch on *every* device, a nominal monDEQ collapsed from 0.61 $\to$ 72.6 raw RMSE, yet refitting **only the 26 linear readout weights** recovered 86% of the error ($\to$ 10.0; 7.9 with mismatch-aware training). Static disorder warps the equilibrium feature map $x \mapsto z^*(x;\tilde{\theta})$ without destroying its expressivity, *provided global monotonicity holds*.
- **Core idea:**
  - Establish a **Width-vs-Precision Scaling Law** for disordered monotone equilibrium networks: instead of spending area, wiring, and power on per-OTA trim DACs to force every internal device to high precision, keep internal OTAs **completely untrimmed** (at high mismatch $\sigma \approx 12\text{--}20\%$) and scale width $n$ with a lightweight per-die linear readout.
  - Compare **(wider untrimmed disordered network + linear readout)** vs. **(narrower high-precision trimmed network)** at matched total power/area and matched accuracy.
  - **ML takeaway:** In equilibrium networks, *stability* is fragile to static disorder, but *representation quality* is not—so certify stability via Pillar 1 and trade expensive precision for cheap width.

### Pillar 3 (Moonshot 3): Continuous-Time Tracking DEQs (No Reset, No Solver — Margin = Bandwidth)
- **Gap addressed:** Digital DEQs solve $z^*(x_t)$ from scratch for every discrete input $x_t$ (20–50 iterations). Evaluating an analog equilibrium circuit in discrete reset-and-settle mode discards its biggest physical advantage.
- **Core idea:**
  - Deploy CMOS-monDEQ on **continuous-time streaming problems** $x(t)$—specifically **real-time analog equalization (LMS/CTLE)** and **dynamic sparse recovery (streaming LASSO)**—where the circuit **never resets** and continuously tracks the moving equilibrium $z^*(x(t))$.
  - By contraction theory, the monotonicity margin $\mu > 0$ directly sets a **closed-form tracking error bound**:
    $$\|z(t) - z^*(x(t))\| \le \frac{L}{\mu}\,\sup_t \|\dot{x}(t)\|$$
  - Margin $\mu$ is no longer a mere stability hyperparameter: it is the **physical tracking bandwidth** of the learned analog solver, yielding a unified **Bandwidth–Accuracy–Yield–Power** tradeoff.

---

## 3. Parked for a Future Circuits Paper

- **Moonshot 4 (Feedback Gain-Insensitivity):** Structuring a high-gain monotone feedback loop with a low-sensitivity feedback path so the equilibrium $z^*(x)$ is algebraically desensitized to forward-path OTA mismatch by construction (analogous to op-amp negative feedback). Strong fit for **IEEE TCAS-I / JSSC** after ICML, where transistor-level loop gain, phase margin, and stability margins are central.
