# CMOS monDEQ feasibility spike: technical design

**Status:** recon/design only; no model or training implementation.  The central finding is that the unmodified HR-KNet stage is *not* a symmetric passive edge network. Its exact OTA law, rail compliance, one-sided terminals, gates, and dense readout can all destroy the simple $-B^TDB-\Gamma$ Jacobian identity. The proposed first implementation should have a certifiable passive core and treat every non-passive term as a bounded perturbation; do not claim a global certificate from the circuit label or a nonnegative tanh slope alone.

Paths below are repository-relative to the named read-only reference repo (or `DEQ_experiments` where noted); line numbers identify the reviewed snapshots.

## A. Implemented stage law and Jacobian structure

### A.1 FreeTanh cell

`kirchhoffnet_refactor/cell_library.py:60-90` defines the per-edge device:

\[
 u_e = g_{m,e}\{s_e(A_e x_{s_e}-B_e x_{d_e})+\theta_e\},\quad
 I_e=I_{sat,e}[\tanh(u_e)+\alpha u_e]+G_e(x_{s_e}-x_{d_e}),
\]

where $G_e=\operatorname{softplus}(g_{res,e})>0$, $\alpha=0.01$ in the legacy/no-`hw_no_alpha` path, $s_e=\operatorname{sign}(s_{raw,e})$ in the forward, and A/B are independent softplus values unless a hardware A/B mode is active. The executable expression and mismatch branches are in `cell_library.py:298-387`; `forward_tanh` then applies the non-compliance input rail gate $q_e(x_s,x_d)=\sigma((x_{max}-|x_s|)/\beta)\sigma((x_{max}-|x_d|)/\beta)` at `:416-446`. The shunt law is independently `G*(x_src-x_dst)` at `:448-453`.

In particular, even before compliance, default A/B parameters generally mean the tanh argument is **not** a function of $x_s-x_d$ alone. The state derivative of current has (ignoring the product gate) the components
\[
\partial_{x_s} I=I_{sat}(1-\tanh^2u+\alpha)g_msA+G,\quad
\partial_{x_d} I=-I_{sat}(1-\tanh^2u+\alpha)g_msB-G.
\]
Those become negatives of each other only when A=B (and the differential polarity is consistent). `hw_ab_mode="differential"` sets A=B=1 (`hw/constraints.py:245-260` and `cell_library.py:216-240`); `cap_divider` is not generally equal A/B. Thus the actual default is not a passive two-terminal conductance edge and does not have an incidence-matrix Jacobian.

`differential_stage.py:1255-1374` applies the per-edge gate, VCA factor, optional `_clamp_isat_eff`, scatters currents to dst and negative currents to src when writable, and adds the resistive shunt exactly once. With read-only sources, it intentionally does not subtract source current (`:1323-1327`). Boundary and readout-terminal OTAs inject at destinations only (`:1376+`; see also the function's semantics at `:1210-1243`).

### A.2 Compliance, hardware slope, GLN/VCA, KCL and capacitance

For `hw_compliance=True`, the cell current is split into legs before scatter: $I_p=I_{sat}(1+\tanh u)/2$, $I_n=I_{sat}(1-\tanh u)/2$ (`cell_library.py:389-414`); `compliance_legs` applies node-voltage-dependent factors and returns
\[
 I_{dst}=I_p f_{top}(x_d)-I_n f_{bot}(x_d),\quad
 I_{src}=I_n f_{top}(x_s)-I_p f_{bot}(x_s).
\]
See `hw/constraints.py:266-325`; both-node currents are opposite only when the terminal factors agree. Factors include output-conductance-like rail terms and a sharp knee (`:266-295`). `COMPLIANCE_K=2000` is real code, not a smooth knee guessed from the docs (`hw/constraints.py:27-40`; accelerated equivalent `_leg_factors_fast` is `fast_heun.py:57-72`). The exact output-normalized factors depend on $x_n$; compliance is not simply a scalar multiplier of $\tanh(x_s-x_d)$.

The hardware slope constraint, when enabled, uses $g_m=s_{max} f_{IC}g$, $g\in[g_{min},1]$, with $f_{IC}=2/(1+\sqrt{1+4IC})$; `hw/constraints.py:238-260`; the OTA applies this slope, A/B and theta inside tanh in `cell_library.py:275-296, 327-374`. It bounds local input slope but does **not** alone establish passivity of an assembled multiedge Jacobian.

VCA gain is `2*sigmoid((u @ W) @ v_e.T [+ b])`, initialized to one; it multiplies current externally, `differential_stage.py:835-859`. For a fixed per-example input, a strictly positive scalar gain on an otherwise passive odd edge retains a nonnegative edge differential conductance. It becomes an input-conditioned conductance. GLN is also input-driven: `:861-879`; slope-mode scales/reclamps gm (`cell_library.py:275-296`), tail-mode multiplies Isat (`:321-326`). These preserve monotonicity of the ideal odd edge when their factors remain nonnegative, but not the compliance/mismatched A/B/nonreciprocal problems. If VCA/gating depends on evolving state, product-rule derivatives must be included; do not treat it as a constant conductance.

The implemented node ODE is (up to scalar/per-node capacitance)
\[
 C_{eff}(x)\dot x=\operatorname{KCL}_{OTA}(x;u)-\ell\odot x-\operatorname{clip}(x),
\]
with leak $\ell=softplus(raw\_leak)$ or a fixed positive leak (`differential_stage.py:666-676`), and the assembled RHS divides by scalar `c_eff` or per-node capacitance (`:1674-1683`). Thus the fixed point solves the current residual irrespective of C, but the Euclidean Jacobian of $C^{-1}F$ need not be symmetric if C is nonuniform. Use the capacitance-weighted inner product / similarity transform $C^{-1/2}FC^{-1/2}$ when certifying stability, or conservatively certify the transformed Jacobian. Smooth clip at the stage RHS is separately state-dependent (`:1677`); its derivative must be included (a dissipative odd clip helps only if its derivative has the dissipative sign).

**Classification:** the general stage is an edge-current system with currents of two terminal voltages, plus one-terminal injections/crossbar; it is neither a clean Hopfield single-node $W\sigma(u)$ nor the simple edge law $g\sigma(v_i-v_j)$. A restricted equal-A/B, no-compliance, reciprocal core can be the latter. Shared-sense crossbar readout is an additional dense current map; its actual wiring and “plain dense crossbar” are described at `differential_stage.py:1232-1243, 1577-1619`.

## B. Parameterization and guarantees

### B.1 Do not rely on the naive gyrator cancellation

A paired two-OTA gyrator with different local tanh slopes has
\[
J_g=\begin{bmatrix}0&g s_j\\-g s_i&0\end{bmatrix},\quad
\operatorname{sym}(J_g)=\tfrac{g(s_j-s_i)}2\begin{bmatrix}0&1\\1&0\end{bmatrix}.
\]
It is skew only if $s_i=s_j$. Therefore wiring nominal OTA weights as $B-B^T$ is not sufficient for exact $J+J^T=0$ after nonlinear devices. Smooth tanh slope changes with each node; independent mismatch makes equality even less plausible. Any gyrator argument must use a bound on this symmetric defect, not the ideal schematic.

### B.2 Recommended first certified core: passive gradient-edge formulation

Use a grounded incidence matrix $B$ (one row per programmable two-terminal edge, with ground columns removed) and implement
\[
F(v;x)=-\Gamma v-B^T\phi(Bv;\vartheta)+Sx+b,
\quad \Gamma=\operatorname{diag}(\gamma_i),\quad \gamma_i\ge\gamma_0>0,
\]
where every branch law is scalar monotone nondecreasing, differentiable or absolutely continuous, and $0\le\phi'_e\le d_e$. The circuit current is equal/opposite at the two terminals; set OTA differential A=B=1, no state-dependent edge gate, and use positive edge gm/Isat/VCA/GLN factors. Then
\[
J_F=-\Gamma-B^T D(v)B,\quad D=\operatorname{diag}(\phi'_e)\succeq0,
\quad -J_F\succeq\Gamma\succeq\gamma_0I.
\]
This is the monDEQ passive-edge analog; in the source, the analogous identity is already explicit in `deqnet/src/utils/circuit_block.py:416-442` and `deq_solver.py:314-358`; the weighted-Gram stamp provides an independently tested example (`deqnet/src/utils/circuit_stamp.py:214-260,286-305`). Edge tanh should be zero-offset/odd for the clean passivity interpretation; constant edge biases may remain as fixed branch sources but change symmetry/translation details, not the derivative if kept as additive constants inside a *difference-only* scalar law.

**Theorem (strong dissipativity / unique DC equilibrium).** Suppose $F$ is continuous, globally Lipschitz, and for all $v,w$, $(v-w)^T(F(v)-F(w))\le -m\|v-w\|^2$ for some $m>0$. Then there is exactly one zero $v^*$ (assuming existence; here the coercive potential below establishes existence), and every ODE solution $\dot v=F(v)$ converges globally exponentially: $\|v(t)-v^*\|\le e^{-mt}\|v(0)-v^*\|$. For the passive-edge form, $F=-\nabla E$ with
\[
E(v)=\tfrac12v^T\Gamma v+\sum_e\Psi_e((Bv)_e)-(Sx+b)^Tv,\quad \Psi'_e=\phi_e,
\]
and $\nabla^2 E=\Gamma+B^TDB\succeq mI$, $m=\lambda_{min}(\Gamma)$. Hence $E$ is strongly convex/coercive and has exactly one minimizer/equilibrium. Proof of ODE claim: differentiate $\frac12\|v-v^*\|^2$ and use strong dissipativity. This proves (1) uniqueness and (2) global ODE convergence, including arbitrary initial states.

**Theorem (Euler contraction).** If additionally $F$ is $L$-Lipschitz and $m$-strongly dissipative, then for $T_\beta(v)=v+\beta F(v)$,
\[
\|T_\beta(v)-T_\beta(w)\|^2\le(1-2\beta m+\beta^2L^2)\|v-w\|^2.
\]
Thus $0<\beta<2m/L^2$ gives a global contraction and convergence of forward iteration; this generic result does not require symmetric J. For symmetric $J$ with $-J\in[mI,LI]$, sharper $0<\beta<2/L$ and factor $q=\max(|1-\beta m|,|1-\beta L|)$ hold, optimized at $\beta=2/(L+m)$ (q=$(L-m)/(L+m)$). The deqnet solver docstrings use the symmetric-SPD step bound (`deq_solver.py:15-30,56-81`). **Anderson acceleration itself is not covered by the contraction theorem**; use a monotone fixed-point iteration as a safe baseline and damp/restart Anderson with residual-growth fallback. Its convergence/low iteration count must be tested, not inferred from uniqueness.

**MonDEQ proximal/forward-backward alternative.** For $v=\operatorname{prox}_{\tau h}(W\sigma(v)+Ux+b)$, where $h$ is proper closed convex, prox is firmly nonexpansive and $\sigma$ is scalar monotone Lipschitz $s_{max}$ (equivalently prox of a convex differentiable potential when continuous monotone and 1-Lipschitz after normalization). If $\|W\|_2s_{max}<1$, the fixed-point map is a contraction and has unique equilibrium; Banach gives convergence. This does *not* follow from $\Gamma-\operatorname{sym}(W)\succeq mI$ alone when $W$ is nonsymmetric or diagonal $D$ does not commute with it. Safer “Hopfield/energy” variant: use $F=-\Gamma v-A^T\sigma(Av)+Ux+b$, $\sigma'_e\ge0$; then $J=-\Gamma-A^T D A$ is symmetric ND for every heterogeneous slope. The hardware must realize matched forward/reverse transformer/crossbar coefficients. The proximal splitting iteration (rather than raw Euler) has its own standard step constraints; for the planned direct residual solver, use the dissipative F theorem above.

### B.3 Keeping actual CMOS nonidealities

A compliance leg depending on separate node rails destroys the exact $B^TDB$ identity; non-compliance sigmoid gates depending on $|x_s|,|x_d|$ also invoke a product rule. Boundary/read-only and dense crossbar currents are not reciprocal. Therefore define a *nominal passive core* $F_0$ with certified margin $m_0$, and certify all actual effects through
\[
\sup_{v\in\Omega}\|\operatorname{sym}(J_{actual}(v)-J_0(v))\|_2\le\rho<m_0,
\qquad \operatorname{sym}J_{actual}\preceq-(m_0-\rho)I.
\]
Then the actual vector field is strongly dissipative with $m=m_0-\rho$ on invariant domain $\Omega$; uniqueness and convergence hold *within* that domain. To claim global convergence, prove $\Omega=\mathbb R^n$ or prove positive invariance and the unique equilibrium lies in it. A finite set of sampled Jacobians is diagnostic, not a global proof. Use analytic interval bounds / interval branch slopes and the smallest eigenvalue, or use passive architecture that makes $\rho=0$.

VCA/GLN driven only by fixed input do preserve ideal edge monotonicity as positive scales; include their worst-case gain in $D$ and $L$. For actual code, VCA can multiply shunt conditionally (`differential_stage.py:1356-1365`) and GLN only selected boundary/readout families; check each enabled path. Compliance is the prominent threat: fit/check the actual `COMPLIANCE_K=2000` curve and factor derivatives, include the coupling defect in $\rho$. Mismatch is likewise included in $\rho$. The fit report says the measured 85°C OTA slope is 1.16–1.33× the assumed model, and low-current/hot bottom-leg compliance knee cases exceed the 5% target; its recommended PCHIP lookup is not yet a differentiable globally certified model (`.agent_scratch/spice_scope/fit_summary.md:51,76-79`). Do not silently substitute smoother assumptions for these measured nonidealities.

## C. Circuit/hardware mapping and parameter budgets

| Model quantity | Candidate circuit implementation |
|---|---|
| $v_i$, state | differential node voltage around common-mode; capacitor $C_i$ |
| $-\gamma_i v_i$ | grounded OTA output conductance / programmable gm-C leak; enforce $\gamma_i\ge\gamma_0$ |
| $-B^T\phi(Bv)$ | matched differential OTA branch pair per edge, A=B, equal/opposite terminal current; quantized gm / Isat; positive edge gate. This is the only path with exact passive-edge proof. |
| Fixed $Sx$ drive | input OTA current sources or differential input crossbar; bounded/quantized transconductance |
| $b$ / reference | programmable $V_{ref}$ or differential current DAC; symmetric bounded and quantized Vref map at `hw/constraints.py:348-360` |
| Signed dense interactions | differential crossbar with separate positive/negative devices; `xbar_map` bound/quantize options at `hw/constraints.py:366-386`. Do not use arbitrary signed W in the certified feedback loop without a Jacobian certificate. |
| slope/OTA physics | FreeTanh cell; use hardware `gm_eff`, IC factor and mismatch from `cell_library.py:242-296`; enforce A=B on passive feedback edges |
| rails | compliance legs from `hw/constraints.py:266-325`; enable only once its full Jacobian perturbation has a certified budget |
| GLN/VCA | input-conditioned positive gm/tail or current multipliers, fixed through equilibrium for each input |

A practical distinction: in a literal edge-potential circuit, the OTA feedback current is a nonnegative monotone function of *edge voltage difference*. General dense all-to-all $W$ is not realizable as an ordinary passive two-terminal graph; it requires active multiport/transconductance circuitry or signed differential crossbar. The weighted-Gram note states this limitation and transformer workaround explicitly (`deqnet/docs/weighted_gram_circuit.md:74-103`).

**Trainable parameter count.** Let $E_c,E_b,E_r$ be core/boundary/readout edge counts, $N$ dynamic nodes, input width $d$, crossbar output width $q$, GLN rank $r$, and $p_c,p_b,p_r$ the trainable OTA scalars per edge (count only `requires_grad=True` parameters). For free cell, nominal $p=8$: A,B, polarity surrogate, gm, Isat, theta, shunt G, edge gate; theta may be omitted, and hardware A/B mode changes active trainables. Then
\[
P= p_cE_c+p_bE_b+p_rE_r+N_{leak}+P_{VCA}+P_{GLN}+Nq+P_{input}+P_{head}+P_{bias}.
\]
For low-rank input gates, $P_{VCA}\approx r(d+E)+E$ per family (projection, edge embedding, bias); GLN rail projection/embedding similarly scales $r(d+n_{rails})+n_{rails}E_{gated}$. Count exact tensors from model `.parameters()` rather than infer from graph size; hardware quantization is a forward map (STE) and adds no parameters. Solve the budget by selecting $E$ or tying per-edge parameters: if $P_{fixed}$ counts nonedge terms and a constrained OTA edge has $p_e$ trainables, choose $E=\operatorname{round}((P_{target}-P_{fixed})/p_e)$, then adjust/tie one family for exact totals. Report parameter count including encoder/output layers consistently. Use targets 1,069 and 7,400 for matched baselines; give both total and separately trainable circuit count. Actual fast-Heun source describes the reference as 7 stages at `fast_heun.py:3-5`; performance must be measured against the stated 7-stage Heun HR-KNet, not inferred from parameter parity.

## D. Certification and mismatch bounds

### D.1 Nominal model

For passive feedback, exact certificate is $M(v)=-\operatorname{sym}J(v)=\Gamma+B^T D(v)B$ (or the appropriate $C$-similarity-transformed matrix). For a guaranteed *uniform* lower bound use $\lambda_{min}(M(v))\ge\gamma_0$ if the conductance slopes may reach zero; this is valid but can be operationally weak. For a sharper trained-state margin evaluate `eigvalsh(M)` at equilibrium and across test inputs; label pointwise estimates as such. A true global bound can use a lower bound on active branch slopes over the certified state box or interval eigenvalue bounds. Track both $m$ and $L$; $m$ predicts contraction and adjoint condition number, while $L$ sets safe Euler beta. This avoids the vacuous “passive=True” flag described in `deqnet/kirchhoffnet_deq_kimi_convo_summary.md:24-26` and `deqnet/README.md:11-16`.

For nonpassive residual perturbation, compute/bound $\rho$ as B.3 and report certified margin $m_0-\rho$. In small systems, explicitly form/autodiff $J$ and use $\lambda_{min}[-\operatorname{sym}J]$; in larger systems use a *rigorous* lower bound (Gershgorin: $\min_i(M_{ii}-\sum_{j\ne i}|M_{ij}|)$; conservative spectral/norm bounds; interval arithmetic). Lanczos/eigsh is a useful estimate but not automatically a certificate. Include compliance on/off and GLN/VCA settings in certificate metadata.

### D.2 Gaussian gm mismatch

Let $W$ denote the affected feedback matrix and nominal margin $m_0=\lambda_{min}[-\operatorname{sym}J_0]$. If mismatch gives additive $\Delta W$, then Weyl's inequality yields
\[
 m_{mismatch}\ge m_0-\|\operatorname{sym}\Delta J\|_2\ge m_0-\|\Delta W\|_2.
\]
For multiplicative independent gm mismatch $W_{ij}'=W_{ij}e^{\sigma Z_{ij}}$, $Z\sim N(0,1)$, with probability at least $1-\delta$, union-bound $|Z_{ij}|\le z_{1-\delta/(2K)}$ over K affected devices, giving the deliberately conservative bound
\[
\|\Delta W\|_2\le\|\Delta W\|_F\le\|W\|_F\{e^{\sigma z_{1-\delta/(2K)}}-1\}.
\]
Thus margin is positive when RHS is $<m_0$ (subtract also compliance/A-B/tail mismatch perturbations). This assumes exactly lognormal multiplicative mismatch; if code samples another distribution, derive the corresponding tail bound. Gaussian mismatch has unbounded support, so no deterministic all-samples guarantee exists. More useful analysis: Monte Carlo yield of positive margin, plus the above probability certificate. The hardware code stores default mismatch sigmas including gm 10% (`hw/constraints.py:40-44`); FreeTanh applies multiplicative factors (`cell_library.py:262-273`). For actual circuit cell mismatch, propagate Isat/A/B/theta effects too, not just gm.

## E. Implementation blueprint (future work)

No files under `cmos_mondeq/` are created by this recon. Recommended package:

```text
cmos_mondeq/
  __init__.py
  activations.py       # bounded FreeTanh/rail law; exact derivatives
  parameterization.py  # incidence/passive branch, positive gm/leak, quantization
  circuit.py           # PassiveEdgeDEQ, input drive/readout, residual and JVP/VJP
  solver.py            # copied/adapted deq_solver.py with attribution/tests
  implicit.py          # custom autograd equilibrium solve + adjoint backends
  certificate.py       # exact/sparse margin, L bounds, perturbation/mismatch
  benchmarks.py        # matched Friedman1/2 and 7-stage Heun comparison
  tests/
```

**Port and reuse:** copy `deqnet/src/utils/deq_solver.py` to `cmos_mondeq/solver.py` (retain its existing attribution/comments and record source commit in package docstring), then change only what tests require. Port `anderson`, `fixed_point`, `estimate_lipschitz`, and the contraction diagnostics; its line 161-283 `solve_jacobian_transpose` is a valuable template but its large-system CG relies on symmetry. Use the original file's solver API with import path explicit: `sys.path.insert(0, "/home/annaik/Documents/deqnet/src"); from utils.deq_solver import anderson, fixed_point, check_contraction, solve_jacobian_transpose` (reference-only; package should use its copied module, not import across repos). `EquilibriumSolve` is in `deqnet/src/utils/circuit_block.py:582-695`; port/adapt this custom autograd pattern, including explicit `u` input so input gradients propagate, and avoid closure-captured trainable tensors that are not returned (`deqnet/src/utils/circuit_stamp.py:26-40`). Do not port the legacy gyrator-based assumptions as guarantees.

**Implicit backward choice:** solve $J^T y=g$ at the converged equilibrium. For the selected passive gradient-edge model, $J=J^T\prec0$, so use CG on $M=-J\succ0$: solve $My=-g$ with the sign convention checked carefully. This is precisely why deqnet solves the SPD matrix $-J$ (`deq_solver.py:224-228`). For compliance/gyrator/other non-symmetric extension, do *not* run ordinary CG on $J^T$ or normal equations without conditioning review. Use matrix-free GMRES (preferred robust default), or BiCGStab; alternatively solve $(J J^T)y=Jg$ carefully but this squares condition number. Winston–Kolter splitting backward is another option only for their exact operator splitting and must be derived for this model, not named as a generic replacement. Return parameter and input VJPs from the implicit function theorem; retain exact backward for claims, not phantom gradients.

**Tests before benchmarking:**
1. Edge current equals opposite signs at endpoints, finite-difference Jacobian matches $-B^TDB-\Gamma$, symmetry and eigenvalues in float64.
2. For random valid parameters/inputs and 20+ random initial states, equilibria converge to one value; verify residual tolerance and equilibrium agreement. This is a test, not proof; theorem supplies proof.
3. Margin guarantee holds for random parameters, including zero OTA slopes and saturated tanh: $\lambda_{min}(-J)\ge\gamma_0$.
4. Exact implicit input/parameter gradient matches unrolled solver and finite differences in float64, with solver tolerance swept down; include nonsymmetric GMRES test if nonideals enabled.
5. Compliance off/on: verify actual finite-difference Jacobian and log lower margin. Compliance-on global claim must fail closed unless the robust perturbation bound is supplied; test that it never accidentally reports the ideal certificate.
6. VCA/GLN off/on; verify positive scale and corresponding global bounds; mismatch sigma zero parity and Monte Carlo confidence/robust-margin tests.
7. Euler beta endpoints and theoretical contraction ratio on linear SPD fixture; Anderson residual/restart/failure behavior; warm start and batch shape tests.
8. Quantized Vref/xbar levels, parameter-count exact match at 1,069 and 7,400, CPU-only run, and Friedman1/2 accuracy/iteration count vs the seven-stage Heun baseline.

### Recon test result / reuse caveat

Ran from `/home/annaik/Documents/deqnet/src` using `/home/annaik/Documents/DEQ_experiments/venv/bin/python tests/run_all.py`: **ALL TESTS PASSED** (solver, devices, RHS, implicit gradients, and end-to-end; output reports 32-test suite). It emitted convergence warnings for some tests (including residuals near float precision and cases that hit iteration budgets), although assertions passed; future code should check `info['converged']` and residual rather than equate a passing smoke harness with every requested tolerance. Invocation imports source root automatically (`src/tests/run_all.py:1-5`); to reuse from DEQ_experiments, either put the copied package on PYTHONPATH or add deqnet `src/` as shown above. The reference API includes `anderson(f,v0,m,beta,tol,max_iter)`, `fixed_point`, `solve_jacobian_transpose`, `estimate_lipschitz`, and `check_contraction`.

## Decision and open risks

Choose a dissipative passive edge (or $-A^T\sigma(Av)$ gradient) core as the only default-certified feedback model. Use real FreeTanh slope/IC physics and input-conditioned VCA/GLN as bounded positive gains; retain 22FDX compliance only after derivative/interval certification or count it as a perturbation. This gives unique equilibrium and global convergence for the passive model, exact implicit gradients, and a legitimate margin. Main feasibility risks: compliance-induced nonreciprocity and realistic OTA slope/model error, mismatch margin yield, the dense readout's active/nonpassive feedback if placed inside equilibrium, and achieving low Anderson iterations/competitive regression accuracy with a conservative leak. Validate stage-level fidelity against the characterization; report actual 1,069/7,400 parameter budgets and Friedman1/2 results on CPU.


### B.4 Primary formulation: monotone Hopfield/crossbar

**Correction to §B.2.** The sentence claiming that uniqueness does not follow from $\\Gamma-\\operatorname{sym}(W)\\succeq mI$ is incorrect for the equilibrium itself. It remains true that this matrix condition alone does not make the raw equilibrium map a contraction; solver convergence is a separate question. The passive-edge model in §B.2 remains an ablation.

Use the actual shared-sense crossbar dynamics
\\[
\\dot u=F(u;x)=-\\Gamma u+W\\sigma(u)+c,\\qquad c=Ux+b,
\\]
where $\\Gamma=\\operatorname{diag}(\\gamma_i)\\succ0$, and $\\sigma$ acts separately on each sensed node voltage, with $0\\le\\sigma'\\le1$. (If a physical law has maximum slope $s_{max}>1$, absorb $s_{max}$ into $W$.) The OTA senses node $u_j$ once and injects $W_{ij}\\sigma(u_j)$ at destination $i$; this is not an edge function of $u_i-u_j$.

**Unique equilibrium.** Set $z=\\sigma(u)$. For a possibly non-strict monotone $\\sigma$, interpret $\\sigma^{-1}$ as its set-valued inverse. The equilibrium is the inclusion
\\[
0\\in\\Gamma\\sigma^{-1}(z)-Wz-c.
\\]
For $z_k=\\sigma(u_k)$, the scalar slope bound implies $(u_k-u_l)(z_k-z_l)\\ge(z_k-z_l)^2$, hence $\\Gamma(\\sigma^{-1}-I)$ is monotone in the corresponding weighted inner product. Therefore
\\[
\\langle z_1-z_2, [\\Gamma\\sigma^{-1}(z_1)-Wz_1]-[\\Gamma\\sigma^{-1}(z_2)-Wz_2]\\rangle
\\ge (z_1-z_2)^T(\\Gamma-\\operatorname{sym}W)(z_1-z_2)
\\ge m\\|z_1-z_2\\|^2.
\\]
The operator is strongly monotone, so there is at most one $z^*$. Existence follows from continuity/coercivity (or the equivalent strongly monotone resolvent formulation). Then $u^*=\\Gamma^{-1}(Wz^*+c)$ is unique as well, including when $\\sigma$ has flat regions. This is the diagonal-$\\Gamma$ extension of Winston–Kolter (2020), Theorem 1.

**Global ODE convergence.** Define
\\[
V(u)=\\sum_i\\int_{u_i^*}^{u_i}(\\sigma(s)-\\sigma(u_i^*))\\,ds,
\\quad \\delta u=u-u^*,\\quad \\delta z=\\sigma(u)-\\sigma(u^*).
\\]
Then $V\\ge0$ and along the ODE
\\[
\\dot V=\\delta z^T(-\\Gamma\\delta u+W\\delta z)
\\le-\\delta z^T(\\Gamma-\\operatorname{sym}W)\\delta z
\\le-m\\|\\delta z\\|^2.
\\]
Here $\\delta z_i\\delta u_i\\ge\\delta z_i^2$ follows from monotonicity and the unit slope bound. Thus V strictly decreases away from equilibrium; with bounded trajectories this proves global asymptotic convergence. For the leaky tanh $\\sigma(u)=\\tanh((1-\\alpha)u)+\\alpha u$ with $0<\\alpha<1$, one has $\\alpha\\le\\sigma'\\le1$, and $\\frac{\\alpha}{2}\\|\\delta u\\|^2\\le V\\le\\frac12\\|\\delta u\\|^2$, $\\dot V\\le-m\\alpha^2\\|\\delta u\\|^2\\le-2m\\alpha^2V$. Hence global exponential convergence.

**Gyrators and mismatch.** The slope-dependent symmetric defect of the u-space Jacobian noted in §B.1 is immaterial to this certificate: it depends on the programmable crossbar matrix $W$, not on $\\operatorname{sym}J(u)$. Skew-only $W_{ij}=-W_{ji}$ is therefore allowed and has zero symmetric contribution; heterogeneous slopes can still make $\\operatorname{sym}J$ indefinite locally, without violating the Lyapunov proof. If realized $W$ has perturbation $\\Delta W$, Weyl gives $m'\\ge m-\\|\\operatorname{sym}\\Delta W\\|_2$; mismatch accounting is on $W$ only. Output-side compliance that depends on the destination voltage is not covered by the nominal proof: treat it as perturbation $\\rho$ and measure/bound it empirically. Keep §B.2 passive-edge $-\\Gamma v-B^T\\phi(Bv)$ as an ablation.


### B.4 implementation audit notes (prototype)

The package implements this section's monotone Hopfield/crossbar field, not the passive-edge ablation, as its primary model. Forward uses a no-gradient batched damped Newton solve with the analytic ideal Jacobian $J=-\\operatorname{diag}(\\Gamma)+W\\operatorname{diag}(\\sigma')$ and residual-decreasing backtracking. This is separate from the generic batched Anderson solver; uniqueness/Lyapunov convergence of the ODE does not imply global convergence of Newton or Anderson. `ift-dense` forms per-sample Jacobians and solves the transpose system; `ift-gmres` applies per-sample matrix-free VJPs. `unroll` is selected only as a comparison.

Symmetric uniform STE crossbar quantization uses $2^b+1$ levels (default $b=5$) so zero and both endpoints are present. Structural margin uses the realized matrix; quantization/mismatch deviation is reported through a Weyl lower bound. Frozen mismatch uses independent lognormal gm factors per crossbar entry; it persists until cleared. Fresh training-batch mismatch is a separate option.

Compliance ports `_leg_factors_fast` top/bottom rail factors with $K=2000$, applied to positive/negative OTA-injected currents at each destination. Prototype node voltages are normalized to rails $[-1,1]$; provisional constants are $\\lambda=0.02$, scale $=1$, $x_{hard}=1$, $v_{off}=0.02$, and $c_0=1$ and are not claimed to be extracted from a characterized preset. Leak and input/readout drive are not multiplied. Compliance breaks the nominal $z$-space proof; sampled Jacobian/equilibrium estimates are empirical perturbation diagnostics, not a global compliance certificate. The certificate API requires the actual input for per-sample $\\lambda_{min}(-\\operatorname{sym}J)$ estimates.
