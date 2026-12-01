# Continuous-time tracking and static recovery

Let a fixed die have field
\[
F(u,x)=-\Gamma u+W\sigma(u)+Ux+b,\qquad \tau\dot u=F(u,x),
\]
where \(\sigma_i(s)=\tanh((1-\alpha)s)+\alpha s\), so \(\alpha\leq\sigma_i'\leq1\). The implementation applies the die to W and leak before constructing the certificate. The theorem assumes the actual field matrix satisfies \(M_{field}=\Gamma-\operatorname{sym}(W_{field})\succeq\widetilde\mu I\). This matches the reported certificate for \(s_{max}=1\) (the default). For \(s_{max}\ne1\), certificate.py reports \(\Gamma-s_{max}\operatorname{sym}(W_{stored})\) while the field uses \(W_{stored}\); recompute \(M_{field}\) rather than infer the theorem from that reported value alone. Throughout, M denotes the matrix actually controlling the field (equal to the reported certificate matrix when \(s_{max}=1\)); this is a z-coordinate certificate, not a claim that the u-space Jacobian is negative definite. This is a z-coordinate certificate, not a claim that the u-space Jacobian is negative definite.

## Theorem 2 (tracking; theorem)
For each x, there is a unique equilibrium \(u^*(x)\), and put \(z^*(x)=\sigma(u^*(x))\). For a continuously differentiable input x(t), the solution satisfies
\[
\boxed{\|\sigma(u(t))-z^*(x(t))\|\leq \alpha^{-1/2}e^{-\alpha\widetilde\mu t/\tau}\|\sigma(u(0))-z^*(x(0))\|+{\tau\|U\|\over\alpha^2\widetilde\mu^2}\sup_{0\leq s\leq t}\|\dot x(s)\|.}
\]
Thus \(C_1=\alpha^{-1/2}, c=\alpha,C_2=\alpha^{-2}\) in the requested form. If Claim 1 guarantees \(\lambda_{\min}(M)\geq\widetilde\mu\) with probability at least \(1-\delta\) over dies, the bound holds simultaneously for all such input paths with probability at least \(1-\delta\).

### Proof
For any u,v, let \(\Delta u=u-v\), \(\Delta z=\sigma(u)-\sigma(v)\). Monotonicity and the 1-Lipschitz property give \(\Delta u_i\Delta z_i\geq(\Delta z_i)^2\). Consequently
\[
\langle F(u,x)-F(v,x),\Delta z\rangle=-\sum_i\gamma_i\Delta u_i\Delta z_i+\Delta z^TW\Delta z\leq-\Delta z^TM\Delta z\leq-\widetilde\mu\|\Delta z\|^2.
\]
Since \(\alpha>0\), each \(\sigma_i\) is a \(C^1\) bijection \(\mathbb R\to\mathbb R\). In z-coordinates the equilibrium equation is \(G(z)=\Gamma\sigma^{-1}(z)-Wz-(Ux+b)=0\). For any \(z_1,z_2\), the mean-value theorem and \((\sigma^{-1})'\geq1\) give \(\langle G(z_1)-G(z_2),z_1-z_2\rangle\geq(z_1-z_2)^T(\Gamma-\operatorname{sym}W)(z_1-z_2)\geq\widetilde\mu\|z_1-z_2\|^2\). Thus G is continuous and strongly monotone. A continuous strongly monotone map on finite-dimensional Euclidean space is onto (Browder--Minty/Zarantonello) and one-to-one, so a unique z* and u* exist.

At equilibrium set D=diag(sigma'(u*)). Implicit differentiation gives
\[
\dot z^*=D\dot u^*=(-JD^{-1})^{-1}U\dot x,\quad J=-\Gamma+WD.
\]
The symmetric part of \(-JD^{-1}=\Gamma D^{-1}-W\) is at least M (D^{-1}⪰I); hence its least singular value is at least \(\widetilde\mu\), and \(\|\dot z^*\|\leq\|U\|\|\dot x\|/\widetilde\mu\). The same argument on the difference of two equilibria, using the diagonal secant slopes, yields \(\|z^*(x_1)-z^*(x_2)\|\leq\|U\|\|x_1-x_2\|/\widetilde\mu\).

Use the Lur'e–Postnikov storage
\[
V(u,u^*)=\sum_i\int_{u_i^*}^{u_i}(\sigma(s)-\sigma(u_i^*))ds.
\]
The scalar storage is the Bregman divergence \(D_\Psi(u_i,u_i^*)\) of a primitive \(\Psi'=\sigma_i\); by Legendre duality it equals \(D_{\Psi^*}(z_i^*,z_i)\), where \(\Psi^{*\prime\prime}=1/\Psi''\in[1,1/\alpha]\). The standard second-order bounds for this divergence therefore give explicitly \(\Delta z_i^2/2\leq V_i\leq\Delta z_i^2/(2\alpha)\) (equivalently \(\alpha\Delta u_i^2/2\leq V_i\leq\Delta u_i^2/2\)). Differentiating while the reference moves gives
\[
\dot V=\tau^{-1}\langle\Delta z,F(u,x)-F(u^*,x)\rangle-\sum_i\sigma'(u_i^*)\Delta u_i\dot u_i^*\leq-\widetilde\mu\|\Delta z\|^2/\tau+\alpha^{-1}\|\Delta z\|\|\dot z^*\|.
\]
For y=sqrt(2V), the comparisons imply \(\|\Delta z\|\leq y\), \(y\leq\|\Delta z\|/\sqrt\alpha\), and hence (by regularization at y=0) \(\dot y\leq-\alpha\widetilde\mu y/\tau+\alpha^{-1}\|\dot z^*\|\). Grönwall and the drift estimate above prove the displayed claim. ∎

### Local corollary
If along the trajectory and equilibrium path \(\sigma'\geq d_{\min}>0\), replace \(\alpha\) everywhere in the tracking estimate by \(d_{\min}\): \(C_1=d_{\min}^{-1/2},c=d_{\min},C_2=d_{\min}^{-2}\). The proof uses \(d_{\min}|\Delta u|\leq|\Delta z|\) and the corresponding storage comparisons. This can be substantially sharper than the global guarantee at alpha=.01.

## Proposition 2 (static feature stability and readout recovery)
On a certified die, (i) \(x\mapsto z^*(x)\) is globally Lipschitz with constant \(\|\widetilde U\|/\widetilde\mu\). (ii) For a small parameter perturbation, at fixed x,
\[
 z^*(x;\widetilde\theta+\Delta\theta)-z^*(x;\widetilde\theta)=(-JD^{-1})^{-1}(\Delta Wz^*+\Delta Ux+\Delta b-\Delta\Gamma u^*)+R.
\]
Here \(J=-\Gamma+WD\), D=diag sigma'(u*); the first-order formula follows by differentiating F=0 and multiplying the u displacement by D. On a compact parameter neighborhood with certificate margin bounded below by mu0, bounded second derivatives and bounded parameter perturbation directions imply \(\|R\|\leq K\|\Delta\theta\|^2/\mu_0^2\), where K depends on that neighborhood and alpha. No uniform K independent of parameter magnitudes is asserted. (iii) The change in features/readout is a smooth, generally nonlinear warping. For realized feature matrix \(\Phi=[z\text{ or }u,\ x,\ 1]\) (the code may use u, z, or concatenated uz; a skip is another x block), let r be the die-induced target discrepancy on the calibration set. Unregularized least squares removes exactly \(\|P_{\mathrm{col}(\Phi)}r\|_2^2\) of its squared error; residual is \(\|(I-P_{\mathrm{col}(\Phi)})r\|_2^2\). Ridge has the analogous spectral shrinkage factors \(s_j^2/(s_j^2+\lambda)\) in the singular basis, and is not an exact projection.

### Proof and scope
The Lipschitz and derivative assertions follow from the equilibrium argument in Theorem 2. Taylor's theorem for the equilibrium equation, followed by the inverse bound \(\|(-JD^{-1})^{-1}\|\leq1/\widetilde\mu\), gives the stated local remainder (with a neighborhood lower bound and derivative bounds). The least-squares statement is the orthogonal projection theorem. Increasing width can enlarge the feature span and independent, spread-out row mismatch often averages at scale \(n^{-1/2}\) per unit; this is a heuristic requiring independent mismatch and fan-in assumptions, not a consequence of the certificate or a general theorem. No guaranteed monotone residual reduction with width is claimed. ∎

## Numerical interpretation
The scripts under `runs/theory` are empirical checks, not proofs. Margin violations are excluded from certified comparisons; failed Newton solves must be recorded, not silently interpreted as tracking error. Inputs, finite time steps, model parameterization, and finite die counts limit extrapolation.

### Empirical follow-up (2026-12-01)

The task-level readout diagnostic is in `runs/theory/verify_readout_recovery.py`; its full per-die output is `runs/theory/verify_readout_recovery.json`. All four currently available `runs/allmm/*.pt` checkpoints were evaluated on Friedman2, with 20 dies per mismatch level, 256 training-prefix calibration samples, and raw-unit test RMSE. The mean before/after refit RMSEs at σ=0.069 / 0.116 were respectively: m015_s069, 23.03/7.09 and 37.38/7.65; m025_s035, 24.13/6.05 and 41.41/7.06 (at its native σ=.035: 12.85/5.38); m025_s069, 34.50/6.83 and 48.94/7.25; m025_s116, 31.19/10.65 and 40.64/11.21. Each case had 20/20 successful equilibrium solves. These checkpoint nominal errors range from 5.64 to 28.11 raw RMSE, and refitted test errors can be below nominal; consequently fractions of excess error recovered can exceed 100% and are not directly comparable to the earlier 85–90% readout-only calibration result in `why_mismatch_hurts.md`. First-order output prediction error was 0.70–7.76 raw RMSE over the listed cases; refer to the JSON for exact levels/per-die values.

The continuous tracking experiment is `runs/theory/verify_tracking_bound.py`. It integrates the driven ODE with RK4, solves equilibria to residual 1e-10, and records the Newton floor and transient-discarded steady-state errors. Per-case data and the summary are in `runs/theory/verify_tracking_bound.json`, and the plot is `runs/theory/verify_tracking_bound.png`. The run took 917 s on 16 threads, with 384 cases over 8 values of omega*tau in [0.003, 1].

Results (empirical, not proofs):
- Small-slew log-log slope of sup error vs sup|xdot|: 1.01 to 1.03 for the four trained checkpoints; 0.86 to 1.00 for random nominal models at margins 0.02 to 0.35.
- Margin slope of lag at omega*tau = 0.0158 (nominal random models): -0.71 for sup error, -0.74 for the linearized prediction. The local bound scales as -1.98, so the bound is much looser than the measured dependence on margin.
- Empirical / linearized: median 1.00, range 0.06 to 1.76. The 0.06 low tail is not diagnosed.
- Local bound / empirical: median 3.5e4, minimum 5.5. Global bound / empirical: median 3.0e6, minimum 5.5e4. No bound was violated.
- Minimum lag / Newton floor: at least 7.7e3. Maximum drift check: 0.32, below 1.
- Skipped dies: the summary reports 20 nonpositive-margin dies, but the JSON `skipped` list has 23 entries. I have not reconciled this count.
