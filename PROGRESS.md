# CMOS monDEQ feasibility spike — progress report

**Snapshot date: 30 November 2026.** This is a working research record, not a paper claim. All reported numerical values below point to files in this repository. If a value comes from an external benchmark or a handoff fact, that is stated plainly and the project file recording it is cited.

## 1. One-page summary

### What we set out to do

The goal is a feasibility spike toward an ICML 2027 paper. The dates recorded in the project protocol are abstract submission on 14 January 2027 and paper submission on 22 January 2027; confirm those dates against the official call before planning a submission (`docs/icml_mondeq/baselines_and_protocol.md`, §6).

The proposed system is a CMOS-realizable monotone deep equilibrium network, or monDEQ. Its state should settle to an equilibrium, much as a physical analog network settles to a DC operating point. The circuit target is a 22FDX OTA-C implementation: OTA means operational-transconductance amplifier; C means capacitor. The project combines monotone-DEQ ideas from sibling project `deqnet` with CMOS device/circuit physics from sibling project `kirchhoffnet_refactor`, whose reference network has seven Heun-integrated analog stages. These handoff facts define the research aim; this repository's local project notes document the method and measured work (`docs/icml_mondeq/design.md`; `docs/icml_mondeq/baselines_and_protocol.md`).

The feasibility gates are: (a) equilibrium solver converges comfortably below its iteration cap with residual below 1e-5 and no cap hits; (b) a healthy minimum certificate margin persists during training and hardware variation; (c) gradients reach all trainable layers and agree with finite differences; (d) held-out RMSE is competitive with seven-stage Heun HR-KNet at a declared parameter budget. These criteria are recorded in `docs/icml_mondeq/spike_results.md`.

### What we built

We implemented a shared-sense monotone Hopfield/crossbar equilibrium model:

`du/dt = -Γu + Wσ(u) + Ux + b`.

Here `u` is the internal state, `x` is input, `Γ` is positive diagonal leak, `W` is the feedback crossbar, `σ` is a bounded-slope leaky-tanh transfer, and `b` collects offsets. The primary model is not the passive-edge alternative. A structural matrix parameterization enforces a nominal margin by construction. The model, equilibrium solver, implicit-gradient implementation, certificate tools, splitting algorithms, training/evaluation scripts, tests, frozen-data baselines, Kaggle bundle, and Spectre MC starter are in `cmos_mondeq/`, `bench/`, `kaggle/hrknet_f2_mismatch/`, and `spice_mc/`.

### What we found

- **Nominal function fitting is feasible.** On Friedman1 and smooth2d, three-seed results beat the recorded HR-KNet reference RMSEs, subject to an important caveat: benchmark source scale/split are not perfectly established. For Friedman2, the corrected rerun at the roughly 1,069-parameter target has test raw RMSE 0.59055 ± 0.01932, compared with Table I's 1.2718. The Table I split/scale convention is uncertain, so this is promising rather than a definitive matched comparison (`docs/icml_mondeq/spike_results.md`, Table 1; `docs/icml_mondeq/baselines_and_protocol.md`).
- **A mathematically correct equilibrium certificate exists.** It is a z-space monotone-operator/Lyapunov argument, not the erroneous shortcut that the raw u-space Jacobian must always be negative definite. The condition is `Γ − sym(W) ⪰ mI` after absorbing the activation's maximum slope into `W` (`docs/icml_mondeq/design.md`, §B.4; `cmos_mondeq/model.py`).
- **Numerical roots and formal uniqueness are different.** Safeguarded Newton solved a 4,000-sample evaluation set in 7–10 iterations with zero caps and mean residual around 3.4–4.0e-8; plain Euler/Anderson may stall or cap. Training at learning rate 0.02 did hit Newton caps. Neither uniqueness nor the ODE theorem guarantees a particular iterative solver will converge (`docs/icml_mondeq/spike_results.md`, §§1, 4; `cmos_mondeq/eval_solvers.py`).
- **Mismatch is the major blocker, but it is not specific to our model.** Nominally trained models can suffer huge error growth under independent crossbar variation. Raising the nominal certificate margin helps keep the margin positive but does not preserve accuracy (`docs/icml_mondeq/results_mismatch.md`; `docs/icml_mondeq/spike_results.md`, §6).
  - **It is generic to the task.** A tuned MLP collapses just as badly under the same kind of weight variation: 61.8 raw RMSE at 10% with nominal training, 38.5 with mismatch-aware training. The cause is the task's precision demand, since a nominal RMSE near 1 is about 0.3% of the target spread (`bench/results/mlp_mismatch.json`).
  - **Our model handles it better.** With *mismatch-aware training*, the monDEQ at margin 0.1 reaches 5.7 / 7.2 / 11.8 raw RMSE at 3% / 5% / 10% variation, against 38.5 for the mismatch-aware MLP at 10%. It keeps its certificate on 20/20, 20/20 and 15/20 dies (`runs/robust/mc_aware/train_mismatch_m0.1.json`).
- **Circuit realism has moved beyond an illustrative Pelgrom estimate.** Spectre Monte Carlo of a weak-inversion mirror suggests about 14.1% current sigma at the planned 3 μm² geometry under the default GF22FDX statistics, while interdigitated multi-finger geometry with large-area adjustment disabled produced about 3.5% in the tested setup. This is a limited mirror/pair characterization, not a complete OTA characterization (`docs/icml_mondeq/mismatch_realism.md`, §3).

### Verdict

**GO with conditions for focused research continuation; NO-GO for claiming ICML-ready hardware robustness today.** Gradient checks and nominal fitting pass; some solver checks pass conditionally; robustness and quantization gates fail. This is the verdict of `docs/icml_mondeq/spike_results.md` and is consistent with its individual criteria table.

### What happens next

The current design decision is to use **weak-inversion current mirrors for the OTA tail**, with layout practices—multi-finger/interdigitated devices, common-centroid placement, longer channel length, and dummy devices—to reduce mismatch. A Spectre study of these practices and mismatch-aware Friedman2 retraining for σ ∈ {3.5%, 7%, 14%}, with margins {0.05, 0.1}, is pending. The launcher is `runs/launch_mm_aware_sigma.sh`; outputs are under `runs/mm_sigma/`. Treat all outcomes as pending until evaluated and checked, regardless of files already present during active runs. The private Kaggle HR-KNet comparison is also running and its results are pending (`kaggle/hrknet_f2_mismatch/README.md`).

---

## 2. Background from first principles

Each idea below begins with a plain-language explanation and then explains why it matters to this circuit research.

### 2.1 A neural network is a function

A neural network is a recipe for turning input numbers into output numbers. For a regression model, it receives a vector of measurements `x` and predicts a number `y`. A conventional layered network applies one transformation after another, for example `h₁ = f₁(x)`, `h₂ = f₂(h₁)`, then `y = f₃(h₂)`. The weights and biases are adjustable knobs learned from examples.

**Why it matters here:** an analog circuit also maps electrical inputs to outputs. The research question is whether a network's function can be represented by circuit devices and obtained by letting their voltages settle, rather than by digitally evaluating a long sequence of layers (`docs/icml_mondeq/design.md`, §B.4; `docs/DEQ_BRANCH_NOTES.md`).

### 2.2 Deep equilibrium models: a fixed point instead of a layer stack

A deep equilibrium model describes a repeated transformation `u ← f(u, x)` and asks for a state that no longer changes: `u* = f(u*, x)`. This is a fixed point. The network can be thought of as infinitely many tied layers, but a computer or circuit need only find the settled state. The output is then read from that state.

**Why it matters here:** an electrical circuit naturally evolves until its currents balance. In a capacitor network, `C du/dt = net current`; when the voltage stops moving, `du/dt = 0`, so net current is zero. That is the circuit's DC equilibrium and also the DEQ's fixed point (`docs/analysis/experiments_deq_audit.md`, §§5.1–5.2; `docs/icml_mondeq/design.md`, §B.4).

### 2.3 Fixed points, uniqueness, and contraction

A fixed point is a state that maps back to itself. Some systems have one, some have several, and some have none. If a transformation is a contraction, then applying it brings any two candidate states closer by a fixed factor. Under standard conditions, repeatedly applying a contraction converges to one unique fixed point (Banach's fixed-point theorem).

A simple picture: imagine rolling a ball down a bowl with one bottom. If the system has a single well-behaved valley, different starting positions end at the same equilibrium. Multiple valleys correspond to multiple possible equilibria; the result may depend on initialization.

**Why it matters here:** an analog chip and a numerical solver should agree on which state is reached. Multistability or a failed solve makes a prediction ambiguous. Importantly, a proof that the circuit's continuous-time dynamics settle does not automatically prove that Newton, Euler, or Anderson acceleration succeeds (`docs/icml_mondeq/design.md`, §§B.2, B.4; `docs/icml_mondeq/spike_results.md`, §4).

### 2.4 Monotone operators and the “one valley” intuition

A scalar function is monotone if increasing its input never decreases its output. In several dimensions, monotonicity generalizes to the idea that the operator does not push two states apart in the wrong direction. Strong monotonicity adds a positive lower bound: distinct states are separated by a definite restoring effect. In energy language, strong convexity means a bowl has one well-defined bottom rather than a flat floor or multiple minima.

The project's intuition is “the system always rolls downhill to one valley,” but that phrase is only a guide. The actual proof uses an inequality in the transformed variable `z = σ(u)`, not a claim that every entry of the circuit Jacobian has a favorable sign (`docs/icml_mondeq/design.md`, §B.4).

**Why it matters here:** the structural margin `m` measures how much restoring behavior remains after the feedback crossbar is accounted for. It gives a path to unique equilibrium and stable settling in the ideal model (`docs/icml_mondeq/design.md`, §B.4).

### 2.5 Jacobian: local behavior versus global guarantee

The Jacobian is the matrix of first derivatives of a vector field. Near one particular state, it describes how a tiny perturbation changes the system's instantaneous direction. For an ODE, its eigenvalues can indicate local stability near that state. But a Jacobian measured at one operating point says nothing by itself about every other state, all inputs, or all device variations.

A pointwise Jacobian test is like checking the slope of a road at one location; it does not prove the entire road leads downhill. A structural inequality that holds for all states is much stronger than a handful of sampled eigenvalues.

**Why it matters here:** diagnostics report the fraction of sampled states where the symmetric part of the u-space Jacobian is locally unfavorable. The theorem is in z-space and does not require the raw u-space Jacobian to be negative definite everywhere. Sampled values are diagnostics, not a global proof (`docs/icml_mondeq/design.md`, §B.4; `docs/icml_mondeq/spike_results.md`, §§2, 4).

### 2.6 Implicit differentiation: training through the settled answer

To train a DEQ, we need to know how its settled state changes when a weight or input changes. The implicit-function theorem provides that derivative without storing every step used to reach equilibrium. If equilibrium is defined by `F(u*, x, θ) = 0`, then differentiating both sides gives a linear system involving the Jacobian `J = ∂F/∂u`:

`Jᵀ q = ∂loss/∂u*`.

After solving for `q`, the gradients with respect to input and parameters follow from derivatives of `F`. Intuitively, instead of remembering every ball bounce down the valley, we ask how the valley bottom itself moves when a knob is changed.

The implementation solves the transpose system either directly per sample (`ift-dense`) or iteratively with GMRES (`ift-gmres`). GMRES builds a sequence of directions to approximate a solution of a general linear system; it is useful when the Jacobian is not symmetric. The model also has an unrolled-gradient mode for comparison (`cmos_mondeq/implicit.py`; `cmos_mondeq/model.py`, `forward`).

**Why it matters here:** backpropagating through many physical settling steps would be expensive and would tie learning to a particular simulation duration. An implicit gradient corresponds directly to how the equilibrium changes (`docs/icml_mondeq/design.md`, §B.4; `docs/icml_mondeq/spike_results.md`, §1).

### 2.7 Solvers in everyday terms

- **Euler iteration:** take a small step in the direction of the vector field. For equilibrium finding, `u ← u + βF(u)`. Small steps are usually safer but slow; a large step can overshoot. Its safe step depends on both restoring strength and the largest slope (`docs/icml_mondeq/design.md`, §B.2; `cmos_mondeq/solver.py`).
- **Anderson acceleration:** remember several recent residuals and combine recent guesses to cancel their errors. This can speed fixed-point iteration, but the formal contraction theorem for plain iteration does not automatically cover Anderson. The implementation tracks per-example residuals, restarts after growth, and has a damped fallback (`cmos_mondeq/solver.py`).
- **Newton's method:** use the local Jacobian to estimate a direct correction to the root. It can converge in few iterations near a good root, but can take a bad step or fail far away. This implementation uses residual-decreasing backtracking; that is safer, not a global convergence theorem (`cmos_mondeq/model.py`, `equilibrium`; `docs/icml_mondeq/spike_results.md`, §1).
- **Douglas–Rachford (DR) splitting:** divide the equilibrium equation into two simpler monotone pieces, repeatedly apply their resolvents, and combine the results. Here one resolvent is a linear system and the other is a scalar monotone inversion. Anderson acceleration can be applied to DR (`cmos_mondeq/splitting.py`).
- **Peaceman–Rachford (PR) splitting:** a related reflection-based method. It can be faster in the tested benchmark, but the documented convergence claims depend on the operator assumptions (`cmos_mondeq/splitting.py`).

**Why it matters here:** a convergent circuit can still be hard for a particular algorithm to solve. Solver comparisons are engineering measurements, not interchangeable proofs (`docs/icml_mondeq/spike_results.md`, §4).

### 2.8 OTA, gm, tanh transfer, and weak inversion

An OTA converts a small input-voltage difference into an output current. Its transconductance `gm` is the local slope of that conversion: more gm means a larger current change for the same voltage change. A tanh-shaped transfer is smooth and saturating: near its center it is approximately linear, while far away it flattens. The behavioral cell models use such a transfer, with a small linear “leak” term so the slope does not fall all the way to zero (`docs/icml_mondeq/design.md`, §A.1; `cmos_mondeq/model.py`, `sigma`).

In weak inversion, a transistor is biased at low current. This can provide high `gm/Id`, meaning substantial transconductance per unit bias current. The realism note's 28 nA illustrative operating point reports `gm/Id = 34.4 V⁻¹`; these values describe the characterized ideal-source mirror/pair setup, not a complete OTA (`docs/icml_mondeq/mismatch_realism.md`, §1).

**Why it matters here:** low current may help power, while mismatch in the mirror that sets the tail current can vary OTA gm and current scale. The planned design intentionally chooses weak inversion and then investigates layout to manage variation (`docs/icml_mondeq/mismatch_realism.md`, §§3–4; `runs/launch_mm_aware_sigma.sh`).

### 2.9 gm-C integrator, leak, crossbar, and gyrator

A capacitor stores charge, so current changes its voltage over time: `C du/dt = I`. An OTA feeding a capacitor is a gm-C integrator. A leak is a conductance-like restoring path that pulls a node toward a reference; in the model it is the `−Γu` term. The crossbar is a set of weighted signal paths: each sensed node signal is multiplied by weights and injected into destination nodes. A gyrator is an active circuit element that can imitate inductive or nonreciprocal coupling; paired paths can form a skew-symmetric mathematical component.

**Why it matters here:** capacitor voltage is the DEQ state; leak makes it dissipative; crossbar implements `Wσ(u)`; paired gyrator terms can be represented by the skew part of `W`. The project calls skew feedback “free” with respect to the ideal symmetric certificate because `sym(S−Sᵀ)=0`. It is not physically free: it still needs devices, area, power, matching, and routing (`cmos_mondeq/model.py`, `matrix`; `docs/icml_mondeq/design.md`, §B.4).

### 2.10 Device mismatch, Pelgrom scaling, and Monte Carlo

Even devices drawn from the same design can differ because manufacturing is not perfectly uniform. Random threshold voltage, geometry, and local process effects create mismatch. Pelgrom's simple area intuition says random mismatch often falls approximately as inverse square root of device area. It is only a model; a real process design kit may include additional large-area and spatial terms.

Monte Carlo analysis repeatedly samples process variation and reruns a circuit or model. It estimates the distribution of outcomes. A sample of 20 dies, for example, is useful for diagnosing risk but is not a strong guarantee of manufacturing yield.

**Why it matters here:** the theoretical margin can be erased when each crossbar entry changes independently. Larger devices or careful placement may improve matching, but geometry does not always follow the simple area law under the PDK's model (`docs/icml_mondeq/mismatch_realism.md`, §§2–3; `docs/icml_mondeq/results_mismatch.md`).

### 2.11 PDK large-area and spatial effects

The GF22FDX model notes inspected in the realism report include a large-area mismatch adjustment (`area_mm_adj_sw`) and a near-range spatial term (`acv_opt_sw`). In the reported geometry experiment, the default area adjustment was associated with mismatch that increased rather than decreased for some larger devices. Disabling that adjustment changed the tested outcomes substantially. This is an observation about the supplied statistical model and the specific runs, not a universal foundry rule (`docs/icml_mondeq/mismatch_realism.md`, §§2–3).

**Why it matters here:** a textbook “four times area means half the mismatch” prediction cannot be used as the headline result without checking the actual PDK model and layout configuration.

### 2.12 RMSE, normalized versus raw units, and splits

Root mean squared error (RMSE) is the square root of the mean squared prediction error. It is measured in the same units as the target. If training standardizes a target by subtracting its mean and dividing by its standard deviation, RMSE in standardized units is normalized RMSE; multiplying by the target standard deviation recovers raw-unit RMSE (`bench/README.md`, §1; `docs/icml_mondeq/baselines_and_protocol.md`, §§2–3).

Training data is used to adjust weights. Validation data is used to compare choices or select a checkpoint. Test data is held aside for final evaluation. Repeatedly selecting models based on test performance leaks information and makes the result optimistic.

**Why it matters here:** older HR-KNet Table I values do not unambiguously specify scale or exact split. We therefore report raw and normalized metrics separately and describe the Table I comparison as uncertain (`docs/icml_mondeq/baselines_and_protocol.md`, §3; `docs/icml_mondeq/spike_results.md`, Table 1).

### 2.13 Parameter budgets

A parameter budget is the number of independently trainable weights, biases, and other adjustable values. Comparing models with very different parameter counts can confuse architectural efficiency with sheer model size. The source protocol asks for exact trainable counts and consistent inclusion of readout and mapper values (`docs/icml_mondeq/design.md`, §C).

**Why it matters here:** the small Friedman2 monDEQ has 1,055 actual parameters in the rerun, close to the 1,069 target; the separate `uz` readout and other configurations may have different counts. The number is printed by the training/evaluation artifacts and summarized in `docs/icml_mondeq/spike_results.md` (`runs/f2_rerun/summarize.py`).

---

## 3. Starting point: why the old DEQ attempt failed

The older attempt was a three-stage, grid-based DEQ on the smooth2d/Franke task. Each stage had a 5×5 hidden grid plus projection nodes; the exact archived configuration and artifact audit are in `docs/analysis/experiments_deq_audit.md`, §4.1. It is important not to describe this as a successful trained baseline.

The solver reached its iteration cap of 100 on every validation pass. The average residual stayed around 8.6e-4 to 1.1e-3 and the maximum residual reached about 6.4e-3. The state magnitude rose from about 0.80 to 1.50 rather than settling. Four-start diagnostics found a maximum state spread of 1.616, suggesting multiple roots or otherwise inconsistent convergence. The reported Jacobian condition number was 2.188, but a well-conditioned matrix at a point does not demonstrate contraction or uniqueness (`docs/analysis/experiments_deq_audit.md`, §§4.3, 5.4; `docs/icml_mondeq/baselines_and_protocol.md`, §1).

Training also failed to update all stages. Stage 0 and stage 1 stayed bit-identical to initialization; only stage 2 and the output map changed. A detached initial-state/phantom-gradient behavior in the old implicit backend is the leading explanation, but the audit explicitly says the exact mechanism was not proven (`docs/analysis/experiments_deq_audit.md`, §4.4).

The old artifact used legacy device cells and did not have the current monotone structural certificate. Its validation score is not a useful success result because the equilibrium itself did not solve. The audit explains that a real DC solver can select a different branch if multiple operating points exist (`docs/analysis/experiments_deq_audit.md`, §§4.3–5.5).

**Lesson:** before comparing prediction accuracy, prove that the model solves the intended equilibrium, check that different initial conditions agree, and verify that every trainable component gets a gradient. A small loss at an invalid or arbitrary iterate is not a valid equilibrium-model result.

---

## 4. The model we built

### 4.1 Primary equation and circuit interpretation

The primary state equation is:

`du/dt = -Γu + Wσ(u) + Ux + b`.

At equilibrium, the left side is zero, so leak current and crossbar/input currents balance. `Γ` is a positive diagonal matrix of node leaks. `U` maps inputs to node currents. `b` is a bias/reference drive. `σ` is applied separately to each sensed node voltage. The primary system is a shared-sense crossbar, not a graph edge that only senses a voltage difference (`docs/icml_mondeq/design.md`, §B.4; `cmos_mondeq/model.py`, `field`).

The activation in code is `σ(u) = tanh((1−α)u) + αu`, with `α = 0.01` by default. Its derivative stays between `α` and 1. That bounded slope is central to the proof and to well-behaved device transfer (`cmos_mondeq/model.py`, lines 9, 39–40; `docs/icml_mondeq/design.md`, §B.4).

### 4.2 Structural parameterization

The code constructs the feedback matrix according to:

`s_max · W = Γ − mI − AᵀA + S − Sᵀ`.

In the full-rank skew option, `S−Sᵀ` is represented by a trainable skew matrix; in the low-rank option it is represented by paired factors `P Qᵀ − Q Pᵀ`. `AᵀA` is positive semidefinite, so its negative contributes additional restoring structure. The scalar `m` is the requested structural margin, and `s_max` is the activation's maximum slope. The construction is implemented in `CMOSMonDEQ.matrix()` (`cmos_mondeq/model.py`, `matrix`).

Rearranging gives the certificate:

`Γ − sym(s_max W) = mI + AᵀA ⪰ mI`.

If `s_max` is absorbed into `W`, this is commonly written `Γ − sym(W) ⪰ mI`. In intuitive terms: even after accounting for the symmetric part of feedback, at least `m` of restoring margin remains. The certificate module computes the realized minimum eigenvalue of this matrix (`cmos_mondeq/certificate.py`; `docs/icml_mondeq/design.md`, §B.4).

### 4.3 Why the theorem is in z-space

Set `z = σ(u)`. The equilibrium equation becomes the inclusion `0 ∈ Γσ⁻¹(z) − Wz − c`, where `c = Ux+b`. Because `σ` is monotone and has slope no larger than one, its inverse contributes a monotone restoring operator. The condition `Γ−sym(W) ⪰ mI` makes the complete z-space operator strongly monotone. Strong monotonicity means two different equilibria cannot both satisfy the same equation; the equilibrium is unique under the existence conditions described in the design note (`docs/icml_mondeq/design.md`, §B.4).

The proof does **not** claim that `−sym(J_u)` is positive definite everywhere. The raw state Jacobian is `J_u = −Γ + W diag(σ′(u))`; heterogeneous slopes can make its symmetric part locally indefinite even while the z-space certificate holds. The evaluation scripts deliberately report this local property as a diagnostic, not as the theorem (`docs/icml_mondeq/design.md`, §B.4; `cmos_mondeq/certificate.py`).

### 4.4 Lyapunov argument in plain language

A Lyapunov function is a scalar “energy” that is nonnegative and decreases as the system runs. The design uses an integral of the difference between the current activation and its value at equilibrium. Along the dynamics, the derivative of this energy is bounded above by `−m ||δz||²`. Thus it decreases unless the system is at equilibrium. With leaky tanh, whose slope has a positive lower bound, the note derives exponential decay of state error (`docs/icml_mondeq/design.md`, §B.4).

In everyday language: every state carries an energy score; the circuit's dynamics keep lowering that score, and the structural margin sets a lower bound on how strongly it falls. That is why the ideal model has one settling state. Compliance and other nonidealities are outside this proof unless separately bounded (`docs/icml_mondeq/design.md`, §B.4 implementation audit).

### 4.5 Why gyrator pairs are allowed

A skew-symmetric matrix `K` satisfies `Kᵀ = −K`, so `sym(K)=0`. Therefore `S−Sᵀ` does not subtract from the symmetric margin. Gyrator-like paired paths can add directional interactions without consuming the ideal symmetric certificate budget. They still consume physical resources, and mismatch can create a symmetric error (`docs/icml_mondeq/design.md`, §B.4; `cmos_mondeq/model.py`, `matrix`).

### 4.6 Mapping model terms to hardware

| Mathematical quantity | Circuit interpretation | Evidence |
|---|---|---|
| `uᵢ` | State voltage on node/capacitor | `docs/icml_mondeq/design.md`, §C |
| `−Γu` | Positive leak conductance or gm-C leak path | `docs/icml_mondeq/design.md`, §C |
| `Wσ(u)` | OTA-driven shared-sense crossbar currents | `docs/icml_mondeq/design.md`, §B.4 and §C |
| `σ` | OTA transfer curve, approximated by leaky tanh | `cmos_mondeq/model.py`, `sigma`; `docs/icml_mondeq/design.md`, §B.4 |
| `Ux` | Input current drive / input crossbar | `docs/icml_mondeq/design.md`, §C |
| `b` | Reference voltage or current-DAC bias | `docs/icml_mondeq/design.md`, §C |
| `C` | Node capacitance setting physical settling time | `docs/icml_mondeq/design.md`, §A.2 |
| `S−Sᵀ` | Paired directional/gyrator-like paths | `cmos_mondeq/model.py`, `matrix`; `docs/icml_mondeq/design.md`, §B.4 |

The passive-edge model `−Γv−Bᵀφ(Bv)+Sx+b` is also implemented, but is an ablation. The main theorem and principal results concern the shared-sense Hopfield/crossbar form (`cmos_mondeq/model.py`, `PassiveEdgeDEQ`; `docs/icml_mondeq/design.md`, §B.4).

---

## 5. What was built and how it was checked

### 5.1 Code tour

- `cmos_mondeq/model.py`: constructs the monotone crossbar model, its structured matrix, leaky-tanh, compliance option, Newton equilibrium, readout, and implicit-gradient hook.
- `cmos_mondeq/implicit.py`: custom implicit differentiation, dense Jacobian transpose solve, and matrix-free batched GMRES. Backward residuals and iteration counts are retained for inspection.
- `cmos_mondeq/solver.py`: Anderson and fixed-point iteration with per-sample status, residual checks, restarts, and fallback behavior.
- `cmos_mondeq/splitting.py`: DR and PR operator-splitting solvers, with an optional Anderson-DR accelerator.
- `cmos_mondeq/certificate.py`: parameter counts, structural eigenvalue margin, perturbation estimates, optional mismatch sampling, and local u-Jacobian diagnostics.
- `cmos_mondeq/train.py`: frozen-data loading, target parameter selection, Huber training, validation checkpointing, solver/certificate logging, and final held-out evaluation.
- `cmos_mondeq/eval_convergence.py`, `eval_solvers.py`, and `eval_mismatch.py`: solver settling, solver comparison, and device-mismatch experiments.
- `cmos_mondeq/tests/`: core behavior, splitting, evaluation, and gradient checks.
- `bench/`: frozen synthetic benchmark arrays and MLP baseline scripts/results.
- `kaggle/hrknet_f2_mismatch/`: private-kernel bundle for HR-KNet nominal-versus-mismatch comparison.
- `spice_mc/`: Spectre deck and extraction starter for GF22FDX mismatch characterization.

### 5.2 Gradient verification

The design and result note report central finite-difference checks for inputs and every named parameter, including frozen-die and output-compliance variants. Maximum relative error was below 1e-5; dense implicit, GMRES, and unrolled gradients agreed (`docs/icml_mondeq/spike_results.md`, criterion (c); `cmos_mondeq/tests/test_gradients.py`).

This is a meaningful check: perturb one parameter by a small amount, recompute the loss, and compare the numerical slope to the gradient the code claims. It does not prove every possible training run is stable, but it tests whether the custom backward matches the defining equilibrium equation.

### 5.3 Dataset and evaluation protocol

The benchmark README says training and validation arrays follow the sibling HR-KNet generator lineage and that a held-out noise-free test split uses Torch seed 2027. It records SHA-256 hashes and normalization statistics in `bench/data/manifest.json` when generated (`bench/README.md`, §1). Friedman1 and Friedman2 use 20,000 train inputs and 4,000 validation inputs; smooth2d uses 20,000 train points and 4,000 validation points. Training targets receive noise, while the described validation/test targets are noise-free (`docs/icml_mondeq/baselines_and_protocol.md`, §2; `bench/README.md`).

The fixed-data protocol matters because comparing models on different random samples can hide or exaggerate architectural differences. Raw RMSE is restored using target statistics; normalized RMSE is retained as a separate metric (`bench/README.md`; `cmos_mondeq/train.py`).

### 5.4 Reproducibility and provenance

Training prints the actual parameter count and run settings, records per-epoch solver/certificate diagnostics, saves the best validation checkpoint, then computes test metrics from that checkpoint (`cmos_mondeq/train.py`). Per-run checkpoint names were made unique after a shared-file bug was found. The exact run logs and rerun script are under `runs/f2_rerun/` (`docs/icml_mondeq/spike_results.md`, Table 1 footnote; `cmos_mondeq/train.py`).

---

## 6. Experiments and results

This section separates nominal accuracy, numerical settling, mismatch, and circuit characterization. They answer different questions and should not be mixed.

### 6.1 Chronology and artifact trail

The repository's recent history shows the progression: spike report; mismatch-aware baseline and MLP comparisons; shared-checkpoint diagnosis and corrected reruns; private Kaggle packaging; Spectre mismatch results; then launch of layout-realistic sigma retraining. The recent commit log is available from `git log --oneline`; its current top entries include `e33fbf6` for the sigma-training launch, `3dd11de` for Spectre findings, and `fffd02f` for corrected F2 rerun results (captured 30 November 2026).

Older stagewise DEQ artifacts belong to a separate historical lineage and are documented in `docs/analysis/experiments_deq_audit.md`. The present `cmos_mondeq/` model is a fresh monotone crossbar implementation, not a retrofit of that failed checkpoint.

### 6.2 Accuracy versus HR-KNet Table I and tuned MLPs

The following table reproduces the summary recorded in `docs/icml_mondeq/spike_results.md`, Table 1. “Raw” means target units; “norm” means standardized target units. Values with ± are mean and sample standard deviation over the listed completed seeds. Table I has unclear scale/split conventions, so the comparison column is context rather than a fully matched experiment.

| Task / model | Parameters | Validation raw RMSE | Test raw RMSE | Comparison note |
|---|---:|---:|---:|---|
| Friedman1 monDEQ, u readout, LR .01, 3 seeds | 7,307 | 0.11329 ± 0.00496 | 0.11625 ± 0.00386 | HR-KNet Table I: 7,267 params, RMSE 0.1406 |
| Friedman1 tuned SiLU MLP, 3 seeds | 6,821 | 0.12329 ± 0.00591 | 0.12355 ± 0.00491 | Table I MLP: 6,821 params, 0.1743 |
| Friedman2 monDEQ, u readout, LR .01, 3 seeds, rerun | 1,055 | 0.51990 ± 0.01423 | 0.59055 ± 0.01932 | HR-KNet Table I: 1,069 params, 1.2718 |
| Friedman2 tuned small tanh MLP, 3 seeds | 1,069 | 1.67596 ± 0.13527 | 1.87981 ± 0.18620 | Tuned large MLP: 6,763 params, test 0.51197 ± 0.03187 |
| Smooth2d monDEQ, u readout, LR .01, 3 seeds | 8,063 | 0.001029 ± 0.000107 | 0.001039 ± 0.000100 | HR-KNet Table I: 8,088 params, 0.0018 |
| Smooth2d tuned SiLU MLP, 3 seeds | 9,937 | 0.001150 ± 0.000042 | 0.001171 ± 0.000038 | Table I MLP: 9,937 params, 0.0036 |

**Where each number comes from:** monDEQ and paper values are in `docs/icml_mondeq/spike_results.md`, Table 1. The raw MLP results and baseline training protocol are in `bench/README.md`, tables 1–2 and `bench/results/` artifacts. The source protocol table is `docs/icml_mondeq/baselines_and_protocol.md`, §3. The F2 monDEQ corrected aggregate is reproduced by running `python runs/f2_rerun/summarize.py`; its output gives three test raw values 0.61208, 0.58483, and 0.57473 and their mean ± sample SD 0.590546 ± 0.019317.

The F2 `uz` model has a single final evaluation in the recorded summary, and the LR .02 F2 runs experienced solver caps. Do not treat those rows as equally reliable multi-seed comparisons (`docs/icml_mondeq/spike_results.md`, Table 1 and footnote).

### 6.3 MLP baselines: what they do and do not say

The frozen-data MLP baselines use tanh hidden layers, Huber loss on standardized targets, AdamW, cosine learning-rate schedule, batch size 4096, and three seeds. The README reports the raw and normalized metrics. Its tuned MLP comparison uses a small search over learning rate, batch size, and activation, then reruns selected settings across seeds (`bench/README.md`, §§1–2).

At Friedman2, the tuned small MLP is substantially worse than the small monDEQ on the listed run, while the larger tuned MLP is better in raw RMSE but uses many more parameters. This supports the importance of model capacity and task fit; it does not establish that equilibrium models are generally superior (`bench/README.md`, §1; `docs/icml_mondeq/spike_results.md`, Table 1).

### 6.4 Solver comparison

The solver summary script `runs/solvers/summarize.py` was run as requested. Across 4,000 validation samples, Newton had mean iteration counts of 7–9 for tested margins 0.2, 0.05, and 0.02, with zero caps. Anderson-DR took about 15–17 iterations with zero caps. Plain Anderson-Euler at a conservative step hit 77 caps at margin 0.02 and 9 caps at margin 0.05; more aggressive step settings avoided caps in these runs. DR and PR also converged without caps in the tested settings. The full detailed values are in `docs/icml_mondeq/spike_results.md`, Table 2; the script output was generated from `runs/solvers/summarize.py`.

| Margin | Newton mean iters / caps | Anderson-DR mean / caps | Conservative Anderson-Euler mean / caps |
|---:|---:|---:|---:|
| 0.02 | 9 / 0 | 17.4 / 0 | 75.0 / 77 |
| 0.05 | 9 / 0 | 16.3 / 0 | 72.0 / 9 |
| 0.2 | 7 / 0 | 15.3 / 0 | 44.6 / 0 |

Newton is the fastest tested equilibrium method here, but it is not a proof of global convergence. The accuracy-training LR .02 runs had real cap hits: Friedman2 u-readout maximum per-epoch batch counts 12/264/1; Friedman1 uz-readout counts 7/2/1. These values are logged in `docs/icml_mondeq/spike_results.md`, criterion (a), with run-log references `runs/f2_final/` and `runs/f1_final/`.

### 6.5 Margin Pareto: nominal accuracy versus robustness headroom

The corrected Friedman2 margin sweep used one seed and 200 epochs. Its parameter count was 1,055 for each listed model. The table below is recorded in `docs/icml_mondeq/spike_results.md`, §5; the corrected test numbers come from per-checkpoint reruns under `runs/f2_rerun/`.

| Requested margin | Validation raw RMSE | Test raw RMSE | Max Newton training-batch iterations | Caps |
|---:|---:|---:|---:|---:|
| 0.005 | 0.75973 | 0.83425 | 12 | 0 |
| 0.01 | 0.74245 | 0.81875 | 12 | 0 |
| 0.02 | 0.69997 | 0.78089 | 11 | 0 |
| 0.05 | 0.83394 | 0.96003 | 10 | 0 |
| 0.1 | 0.81658 | 0.94265 | 8 | 0 |
| 0.2 | 1.19366 | 1.40722 | 7 | 0 |
| 0.5 | 1.76190 | 1.99750 | 6 | 0 |

The broad pattern is a tradeoff: a larger margin makes the ideal feedback less aggressive and can improve certificate headroom, but too large a margin harms nominal fit. This is a single-seed sweep, not a final estimate of the best margin (`docs/icml_mondeq/spike_results.md`, §5).

### 6.6 Convergence and settling

The ODE settling experiment integrated from six starts per sample and recorded dimensionless `γ_min·t`. Mean settling time for margins 0.02, 0.05, and 0.2 was 24.74, 23.63, and 10.30; there were zero unsettled cases in each tested group. This is consistent with stronger margins settling faster in that test, but does not establish silicon settling time because circuit capacitance and physical scaling are not characterized (`docs/icml_mondeq/spike_results.md`, Table 2; `cmos_mondeq/eval_convergence.py`).

The fraction of samples with locally negative minimum eigenvalue of `−sym(J_u)` was 100%, 99.075%, and 39.25% for those same margins. These local u-space observations do not contradict the z-space theorem (`docs/icml_mondeq/spike_results.md`, Table 2; `docs/icml_mondeq/design.md`, §B.4).

### 6.7 Nominal-trained models under mismatch

Mismatch evaluation uses a fixed random device draw per die and evaluates each die over the split. It models independent multiplicative lognormal crossbar-entry gm factors, with the default sigma 10%; the mismatch results document 20 dies (`cmos_mondeq/eval_mismatch.py`; `docs/icml_mondeq/results_mismatch.md`, introductory paragraph).

At 10% variation, test RMSE for margin 0.02 rose from 1.103 nominal to mean 45.23 (standard deviation 16.38; worst 76.29); zero of 20 dies retained positive structural margin. At margin 0.05, mean mismatch RMSE was 41.52 and only 1 of 20 dies retained positive margin. At margin 0.2, mean mismatch RMSE was 44.29, though all 20 retained positive margin. At the 20% stress scale, margin 0.2 retained positive certificate in 18/20 dies and still had severe accuracy loss (`docs/icml_mondeq/spike_results.md`, §6; `docs/icml_mondeq/results_mismatch.md`, rows for test split).

The key conclusion is not simply “the certificate fails.” Even when it survives, predictions degrade greatly. Certificate survival is necessary for the stated guarantee, but it is not sufficient for task accuracy (`docs/icml_mondeq/results_mismatch.md`, §5 conclusions).

### 6.8 Component ablation under variation

A 20-die, 10% variation diagnostic isolated perturbations to all of W, diagonal W, off-diagonal W, leak, input U, readout, and combinations. For margin 0.02, the reported mismatch RMSE means include 33.95 for all W, 12.61 for diagonal W, 34.72 for off-diagonal W, 31.18 for leak, 41.81 for input U, 24.67 for readout, and 54.93 for all listed components together. These are targeted behavioral diagnostics, not evidence that the omitted parts are harmless (`docs/icml_mondeq/spike_results.md`, §6; `runs/mm_diag/diagnose.json`; `docs/icml_mondeq/results_mismatch_diagnosis.md`).

### 6.9 Mismatch-aware training and certificate survival

Mismatch-aware training injects fresh variation during training; evaluation then uses fixed per-die draws. In the existing results, margin 0.1 had positive margin on 20/20 dies at 5% sigma and 15/20 at 10%, with mean raw RMSE 7.189 and 11.817 respectively. Margin 0.02 lost positive margin on every die at 5% and 10%. These are still large errors compared with nominal operation (`docs/icml_mondeq/spike_results.md`, §6; `runs/robust/mc_aware/*.json`).

The new layout-oriented study is distinct and **pending**: σ = 3.5%, 7%, and 14%, margins 0.05 and 0.1, Friedman2, 300 epochs, one seed per launched configuration, with fresh mismatch draws in training (`runs/launch_mm_aware_sigma.sh`). Do not substitute its preliminary or partial log lines for finished training/evaluation results.

### 6.10 MLPs under the same type of weight mismatch

The frozen MLP study independently perturbs weights (and, in some rows, biases) on 20 dies. At 10% variation, the 1,069-parameter ordinary small MLP had validation RMSE mean 61.823 under weight-only perturbation; the mismatch-aware small MLP had 38.500. Both are badly degraded, but the comparison suggests this is not only a monDEQ certificate problem: task precision is highly sensitive to direct weight perturbation generally. The models are not physically identical devices, so this is a behavioral control, not an apples-to-apples circuit comparison (`bench/README.md`, §3; `bench/results/mlp_mismatch.json`).

### 6.11 Quantization and compliance

Uniform 5-bit crossbar quantization broke the nominal certificate: the reported realized margin was negative, with mean margin −0.0687 for the 3% mismatch evaluation in the summarized run. The quantized margin-0.02 model had mean raw RMSE 7.618 at 3% sigma and 21.891 at 10% sigma (`docs/icml_mondeq/spike_results.md`, §6; `cmos_mondeq/certificate.py`). This requires certificate-preserving quantization, not merely rounding weights and hoping the margin survives.

A compliance-enabled training run at margin 0.02 completed 200 epochs with zero logged Newton caps, at most 9 Newton iterations in a training batch, validation raw RMSE 1.6869, and test raw RMSE 1.7934. This is empirical only: compliance breaks the nominal proof, and the rail factors in the prototype have not been characterized (`docs/icml_mondeq/spike_results.md`, §6; `docs/icml_mondeq/design.md`, §B.4 implementation audit; `cmos_mondeq/model.py`, `compliance_factors`).

### 6.12 Spectre Monte Carlo findings

The Spectre study uses GF22FDX RVT/TT, 27°C, 0.8 V, and a 28 nA ideal tail/reference setup. It completed 200 Monte Carlo iterations for the recorded mismatch runs. The results are about mirror/pair starter cells, not a complete OTA, and do not include a verified mismatch-disabled control (`docs/icml_mondeq/mismatch_realism.md`, §§1–3; `spice_mc/README.md`).

| Tested case | Mirror current sigma/mean | Differential-pair offset sigma | Pair gm sigma/mean |
|---|---:|---:|---:|
| 10 μm / 300 nm, 3 μm², default model | 14.1% | 4.05 mV | approximately 0 |
| Four-times-area, default | 17.4% | 4.99 mV | approximately 0 |
| Sixteen-times-area, default | 22.9% | 6.56 mV | approximately 0 |
| Geometry 10 μm / 300 nm, area adjustment disabled | 7.4% | — | — |
| Geometry 40 μm / 300 nm, four fingers, area adjustment disabled | 3.5% | — | — |

The pair gm spread is near zero in this setup because the pair is driven by an ideal tail; tail-mirror variation is therefore the relevant proxy for OTA gm/Isat variation in this simplified experiment. The default model's large-area adjustment and spatial effects mean the simple Pelgrom 1/√area estimate is not reliable as a headline. The former estimate—about 3% single-device current or 4.2% pair mismatch for a 3 μm² device—used an assumed threshold coefficient, omitted beta mismatch, and is explicitly superseded by the Spectre results (`docs/icml_mondeq/mismatch_realism.md`, §§2–3).

---

## 7. Mistakes found and fixed; caveats that remain

### 7.1 Mistakes found and corrected

1. **Incorrect theorem framing.** An earlier passive-edge-only framing was not the primary formulation. The project corrected the theorem to the shared-sense crossbar in z-space: `Γ−sym(W) ⪰ mI` gives a unique equilibrium; it does not itself make the raw equilibrium map a contraction. The passive-edge form remains an ablation (`docs/icml_mondeq/design.md`, §B.4 correction and primary formulation).
2. **Anderson evaluation bug.** The evaluation implementation needed repair so per-sample iteration/residual status and solver behavior were assessed correctly. Current scripts report individual cap status and compare to a Newton root (`cmos_mondeq/eval_convergence.py`; `cmos_mondeq/eval_solvers.py`; correction discussed in `docs/icml_mondeq/spike_results.md`, §§1, 4).
3. **Certificate reconstruction bug.** A hand-rebuilt nominal matrix missed the `−mI` term and low-rank/skew details. The certificate implementation now reconstructs the model's own unquantized matrix and reports realized and perturbation margins (`cmos_mondeq/certificate.py`, comments at lines 15–17; `docs/icml_mondeq/spike_results.md`).
4. **DR solver bugs.** The splitting implementation required corrections before solver-comparison results were trusted. Its current resolvent setup and per-sample residual tracking are in `cmos_mondeq/splitting.py`; the results are summarized in `docs/icml_mondeq/spike_results.md`, §4.
5. **Shared default checkpoint collision.** Concurrent F2 jobs originally saved to the same checkpoint, so some final test scores came from another run's weights. A unique per-run checkpoint default was added in `cmos_mondeq/train.py`, and the affected F2 runs/Pareto sweep were rerun with explicit files under `runs/f2_rerun/`. Validation results reproduced exactly; the corrected test values replace the original ones (`docs/icml_mondeq/spike_results.md`, Table 1 footnote; `runs/rerun_f2_ckpt.sh`).
6. **Pelgrom-only estimate superseded.** The early illustrative mismatch estimate was not a measured full-device result. Later Spectre MC exposed the PDK's large-area behavior and a geometry dependence that simple 1/√area scaling missed. The results note labels the measured simulation and supersedes the estimate (`docs/icml_mondeq/mismatch_realism.md`, §§2–3).
7. **Old DEQ checkpoint was not a valid equilibrium result.** The previous implementation hit iteration caps and did not train all stages. It is kept as a failure analysis, not included as a successful model (`docs/analysis/experiments_deq_audit.md`, §§4–5).
8. **MiniMax route failed.** The handoff reports that the MiniMax model route failed and that subagent contributions used `openai-codex/gpt-6-luna`; the lead made the key mathematical and implementation corrections listed above. This is recorded as project decision history, not as experimental evidence.

### 7.2 Remaining caveats

- The primary accuracy study uses one fixed synthetic split and three seeds; the margin sweep uses one seed. Broader datasets and multiple independent splits remain needed (`docs/icml_mondeq/spike_results.md`, §7).
- HR-KNet Table I scale and split are uncertain, and HR-KNet has not yet been retrained on the exact same frozen split in the local benchmark (`docs/icml_mondeq/baselines_and_protocol.md`, §3; `docs/icml_mondeq/spike_results.md`, §7).
- Friedman2 `uz` and LR .02 final-test values are incomplete or affected by cap behavior; do not overstate them (`docs/icml_mondeq/spike_results.md`, Table 1 footnote and §7).
- Mismatch MC uses a modest 20-die sample. Current 10% sigma is a stress assumption for the behavioral model, not a direct statement of manufacturing yield (`docs/icml_mondeq/spike_results.md`, §7; `docs/icml_mondeq/results_mismatch.md`).
- The Spectre starter is not full OTA characterization: no verified mismatch-off control, no complete gm/Isat/offset covariance extraction, and no characterized compliance model (`spice_mc/README.md`; `docs/icml_mondeq/mismatch_realism.md`, §§1–3).
- Quantization violates the structural margin; compliance invalidates the nominal theorem unless a perturbation bound is established (`docs/icml_mondeq/spike_results.md`, §§6–7).
- The current compliance rail constants are provisional and not claimed to be extracted from a characterized preset (`docs/icml_mondeq/design.md`, §B.4 implementation audit).
- A 5-bit quantizer's exact hardware mapping and the observability/programming assumptions for leak trimming need circuit-level validation (`docs/icml_mondeq/design.md`, §§B.4, C; `docs/icml_mondeq/spike_results.md`, §8).

---

## 8. Current status, open questions, and next steps toward ICML

### Current status

| Area | Status | Source |
|---|---|---|
| Ideal monotone crossbar formulation | Built; corrected z-space argument recorded | `docs/icml_mondeq/design.md`, §B.4 |
| Dense IFT / GMRES gradients | Finite-difference verified | `docs/icml_mondeq/spike_results.md`, criterion (c) |
| Nominal regression accuracy | Promising on three synthetic tasks, with benchmark caveats | `docs/icml_mondeq/spike_results.md`, Table 1 |
| Newton equilibrium solver | Fast on evaluation set; cap issues in high-LR training | `docs/icml_mondeq/spike_results.md`, §§1, 4 |
| Mismatch robustness | Not acceptable yet | `docs/icml_mondeq/results_mismatch.md` |
| Quantization certificate | Fails under current rounding method | `docs/icml_mondeq/spike_results.md`, §6 |
| Spectre MC | Starter-cell mirror/pair results recorded; not full OTA | `docs/icml_mondeq/mismatch_realism.md`; `spice_mc/README.md` |
| Private Kaggle HR-KNet comparison | Done. Our rerun: 5.84 val / 6.30 test raw (nominal training), 11.5 / 12.1 (mismatch-aware); 1,049 params. Under 10% gm mismatch: 36.4 / 21.4 test. | `docs/icml_mondeq/spike_results.md` §9; `kaggle/hrknet_f2_mismatch/output/eval_*.json` |
| Layout-oriented training sweep | In progress; outcomes pending | `runs/launch_mm_aware_sigma.sh`; `runs/mm_sigma/` |

### Design decision: weak inversion plus layout practice

**Decision:** keep the OTA tail-current mirrors in weak inversion, and reduce mismatch through layout practice: multi-finger/interdigitated devices, common-centroid placement and symmetric dummies/fill.

**What the layout study found** (Spectre, 200 mismatch runs per case, sign-off model switches). Full tables are in `docs/icml_mondeq/mismatch_realism.md`.
- Splitting the 40 µm × 300 nm mirror into 8–16 interdigitated fingers lowers current mismatch from about 18% to about **10.5–11.6%**. This is the best achievable with the sign-off statistics.
- Longer channels make it *worse*. The PDK's large-area mismatch adjustment is meant to stay on for sign-off, so the textbook "bigger is better" rule does not apply. The earlier 3.5% figure needs that adjustment turned off and is only a best-case bound.
- A strong-inversion tail cannot be reached at 28 nA without extreme aspect ratios, and the near-threshold devices tried were worse (12–35%).
- Why this sets OTA gm mismatch: a weak-inversion input pair's gm is proportional to its tail current, so tail mismatch ≈ OTA gm mismatch. **The headline per-OTA σ_gm is therefore ≈11.6%.** Going lower would need per-OTA bias calibration after fabrication, or more tail current.

**Retraining with mismatch at the matching level** (Friedman2, test split, 20 dies). Training at the deployment σ and using a larger margin both help:
- At σ = 11.6%, margin 0.15 gives 11.2 raw RMSE and keeps the certificate on 55% of dies.
- At 7% the same model gives 7.8 and keeps it on 100%.
- **Margin 0.25 is the sweet spot.** At 11.6% it keeps the certificate on all 20 dies, with 10.8 mean / 16.1 worst raw RMSE (nominal 6.28). Margin 0.35 does worse (12.6, 18 of 20 dies). Recommended operating point: weak-inversion multi-finger tail, mismatch-aware training at 11.6%, margin 0.25 (`runs/mm_sigma/mc/s0.116_m0.25.json`).

**Comparison with HR-KNet under the same kind of mismatch** (test split, mean raw RMSE; HR-KNet retrained by us on Kaggle):
- Mismatch-aware HR-KNet reaches 21.4 at 10% gm mismatch. Its nominal error is 12.1, or 6.3 when trained nominally.
- The mismatch-aware monDEQ reaches ≈11–12 at 10–11.6%. That is about half the error, and its nominal error is about 10× lower (0.59).
- Full table: `docs/icml_mondeq/spike_results.md` §9.

### Next steps

1. **Finish and audit current runs.** Confirm each `runs/mm_sigma/` job has a final evaluation, no hidden cap failure, and a per-job checkpoint. Evaluate completed checkpoints across independent fixed dies at matching σ. Continue to label current outputs pending (`runs/launch_mm_aware_sigma.sh`; `cmos_mondeq/train.py`).
2. **Complete layout-specific Spectre study.** Simulate the selected weak-inversion mirror/OTA structures with the chosen finger, interdigitation, common-centroid, length, and dummy-device practices. Verify mismatch is actually enabled, include a mismatch-disabled control, extract distributions and covariance, and relate sample geometry to behavioral parameters (`spice_mc/README.md`; `docs/icml_mondeq/mismatch_realism.md`).
3. **Run the private HR-KNet comparison.** The Kaggle kernel is `awekill/hr-knet-friedman2-device-mismatch`, with source shipped as the private dataset `awekill/kirchhoffnet-hw-refactor-code`. Compare nominal and mismatch-aware HR-KNet using the declared test split and fixed dies; report exact parameter count because current and historical counts differ (`kaggle/hrknet_f2_mismatch/README.md`).
4. **Add certificate-preserving quantization.** Round or project the crossbar while restoring the structural margin; report both quantization error and realized margin (`docs/icml_mondeq/spike_results.md`, §8; `cmos_mondeq/certificate.py`).
5. **Make solver failure explicit.** Use a robust fallback such as damped/restarted Anderson-DR for difficult training batches, log each residual and cap, and exclude/fail runs that score unconverged roots (`docs/icml_mondeq/spike_results.md`, §8; `cmos_mondeq/splitting.py`).
6. **Characterize compliance.** Bound its Jacobian perturbation or keep compliance outside the theorem-backed loop until the circuit-level derivatives are established (`docs/icml_mondeq/design.md`, §§B.3–B.4).
7. **Strengthen the benchmark.** Retrain HR-KNet head-to-head on the same frozen data, establish Table I units/splits if possible, expand tasks/splits/seeds, and report runtime, uncertainty, parameter counts, and normalized/raw test RMSE (`docs/icml_mondeq/baselines_and_protocol.md`, §5; `docs/icml_mondeq/spike_results.md`, §8).
8. **Write the paper only around verified claims.** The defensible story today is a monotone crossbar DEQ with a corrected z-space certificate, tested implicit gradients, promising nominal regression, and a clear robustness gap. No fabrication-yield or robust-hardware claim should be made before the layout-aware Spectre and model evaluation are complete (`docs/icml_mondeq/spike_results.md`, §§1, 7–8).

### Open questions

- What mismatch distribution and covariance should each behavioral OTA parameter use after complete layout-specific Spectre extraction? (`docs/icml_mondeq/mismatch_realism.md`, §3.)
- Does the intended common-centroid/interdigitated layout reliably achieve the sigma points being tested? (`runs/launch_mm_aware_sigma.sh`; `docs/icml_mondeq/mismatch_realism.md`.)
- Can mismatch-aware training preserve both useful nominal accuracy and realized certificate at 3.5%, 7%, and 14%? (`runs/mm_sigma/`, pending.)
- Can quantization preserve the structural margin while maintaining a useful parameter resolution? (`docs/icml_mondeq/spike_results.md`, §§6, 8.)
- How do compliance and nonuniform capacitance change global settling guarantees? (`docs/icml_mondeq/design.md`, §§A.2, B.3.)
- Does the private HR-KNet baseline confirm the nominal and mismatch comparison on matched evaluation data? (`kaggle/hrknet_f2_mismatch/README.md`, pending.)

---

## 9. Glossary

- **Anderson acceleration:** combines recent fixed-point guesses to speed convergence; still needs empirical safeguards.
- **Certificate / margin:** a mathematical lower bound on restoring behavior; here the target is `Γ−sym(W) ⪰ mI`.
- **Contraction:** a map that brings any two points closer by a fixed factor.
- **Crossbar:** a weighted array of signal paths connecting sensed nodes to destination nodes.
- **DC operating point:** a steady electrical state where currents balance and node voltages stop changing.
- **DEQ:** deep equilibrium model; the network output is based on a fixed point rather than a finite stack of distinct layers.
- **DR / PR:** Douglas–Rachford / Peaceman–Rachford operator-splitting algorithms.
- **GMRES:** iterative solver for general linear systems, used for implicit gradients.
- **gm:** transconductance; current change per small voltage change.
- **GM-C:** transconductance-capacitor circuit, using OTA current to change capacitor voltage.
- **Gyrator:** active circuit element that can imitate inductive or directional coupling.
- **IFT:** implicit-function theorem; computes how a defined equilibrium changes with inputs/parameters.
- **Jacobian:** matrix of local derivatives of a vector-valued function.
- **Leak:** restoring conductance-like term that pulls a node toward a reference.
- **Lyapunov function:** scalar energy-like quantity that decreases along a stable system's motion.
- **Margin `m`:** requested structural lower bound; larger values generally trade nominal freedom for robustness headroom.
- **Mismatch:** device-to-device variation from imperfect fabrication.
- **monDEQ:** monotone deep equilibrium network.
- **Monte Carlo:** repeated random sampling to estimate a distribution of circuit/model outcomes.
- **OTA:** operational-transconductance amplifier; converts voltage differences to currents.
- **Pelgrom law:** approximate device-area relationship for random mismatch; may be modified by actual PDK effects.
- **RMSE:** square root of mean squared prediction error, in target units unless normalized.
- **σ (sigma):** standard deviation; context specifies whether it is target noise or device mismatch.
- **Spectre:** circuit simulator used for transistor-level Monte Carlo runs.
- **Strong monotonicity:** a global restoring inequality that rules out two distinct roots under the stated conditions.
- **Weak inversion:** low-current transistor operating regime with high transconductance per bias current.
- **Weyl bound:** eigenvalue perturbation inequality used to estimate how much a matrix margin may shrink under perturbation.
- **z-space:** transformed coordinates `z=σ(u)` used for the primary uniqueness and convergence argument.

---

## 10. File index: where to verify claims

| Path | What it contains |
|---|---|
| `docs/icml_mondeq/spike_results.md` | Main feasibility verdict, gates, accuracy, solvers, margin Pareto, mismatch, caveats, next steps. |
| `docs/icml_mondeq/design.md` | Circuit-law analysis, passive-edge alternative, primary z-space formulation/theorem, certificate, hardware mapping. |
| `docs/icml_mondeq/baselines_and_protocol.md` | Earlier DEQ failure summary, frozen-data recipes, HR-KNet/MLP reference values, protocol and venue notes. |
| `docs/icml_mondeq/results_mismatch.md` | Detailed nominal-trained Monte Carlo results by margin, scale, split, and leak. |
| `docs/icml_mondeq/results_mismatch_diagnosis.md` | Component-ablation diagnosis and leak-trimming caveat. |
| `docs/icml_mondeq/mismatch_realism.md` | GF22FDX/Spectre setup, limitations, provisional Pelgrom estimate, later measured mirror/pair results. |
| `docs/icml_mondeq/results_f2.md` | Earlier Friedman2 experiment plan and context; distinguish interim historical numbers from corrected reruns. |
| `docs/icml_mondeq/results_f1_s2d.md` | Earlier F1/smooth2d sweep status and preliminary run records. |
| `docs/DEQ_BRANCH_NOTES.md` | Repository DEQ branch lineage and restored legacy files. |
| `docs/analysis/experiments_deq_audit.md` | Detailed forensic audit of old DEQ, solver failures, gradient flow, artifact provenance, and hardware meaning. |
| `cmos_mondeq/model.py` | Main model equation, parameterization, Newton solver, activation, compliance, and readout. |
| `cmos_mondeq/implicit.py` | Custom IFT backward; dense solve and GMRES. |
| `cmos_mondeq/solver.py` | Anderson and fixed-point solver implementation. |
| `cmos_mondeq/splitting.py` | DR/PR resolvents and splitting loop. |
| `cmos_mondeq/certificate.py` | Structural/pointwise certificate and parameter-count helpers. |
| `cmos_mondeq/train.py` | Training CLI, frozen dataset loading, validation selection, and final test evaluation. |
| `cmos_mondeq/eval_convergence.py` | Solver and ODE settling evaluation. |
| `cmos_mondeq/eval_solvers.py` | Newton, Anderson-Euler, DR, PR, and Anderson-DR comparison. |
| `cmos_mondeq/eval_mismatch.py` | Fixed-die mismatch evaluation and margin statistics. |
| `cmos_mondeq/tests/test_gradients.py` | Finite-difference and implicit-gradient tests. |
| `bench/README.md` | Frozen data, hashes/stats, MLP baseline recipes, tuned scores, and MLP mismatch control. |
| `kaggle/hrknet_f2_mismatch/README.md` | Private Kaggle HR-KNet Friedman2 nominal/mismatch experiment instructions and limits. |
| `spice_mc/README.md` | Spectre starter deck status and what is not yet characterized. |
| `spice_mc/results.json` | Extracted simulation measurements referenced by the mismatch realism note. |
| `runs/f2_rerun/summarize.py` | Aggregates corrected per-checkpoint Friedman2 runs and Pareto sweep; ran for this report. |
| `runs/solvers/summarize.py` | Aggregates solver comparison output; ran for this report. |
| `runs/launch_mm_aware_sigma.sh` | Current layout-motivated mismatch-aware training launch configuration. |
| `runs/mm_sigma/` | Pending logs/checkpoints from the σ and margin sweep; do not report incomplete runs as final. |
| `runs/f2_rerun/` | Corrected F2 per-job rerun logs/checkpoints and summary. |
| `runs/solvers/` | Solver-evaluation input/output files. |
| `git log --oneline` | Commit timeline; as of the captured run, top commits record the current sigma launch, Spectre results, and corrected F2 rerun. |

---

**Reporting rule:** a result is only “final” when its referenced log or JSON contains the completed evaluation, its checkpoint/run identity is unambiguous, and the stated metric/split is clear. The current project is a promising feasibility spike with substantial unfinished robustness work—not a completed hardware demonstration.


---

## 11. ICML pivot (Dec 2026): thesis and 3-pillar plan

**Snapshot date: 1 December 2026.** This section is **appended** to the master
record above (which stands as written through commit `9f5c3ef`); it does not
rewrite any earlier claim. It records the pivot decided after the prior-art
audit and the strategy review, and the evidence base that the pivot rests on.

Working title (unchanged from `Paper/outline.md` and
`docs/research/icml_strategy_and_moonshots.md`): *Certified Computation in
Disordered Equilibrium Networks: Random-Matrix Yield Bounds, Width-vs-Precision
Scaling, and Real-Time CMOS Realization*. Deadlines: abstract ~14 Jan, full
paper ~22 Jan.

### 11.1 Thesis: three claims

**Claim 1 — yield can be certified probabilistically and optimized
differentiably.** In a monotonically parameterized equilibrium network whose
devices carry *random, static, multiplicative* mismatch, the fraction of dies
that keep a unique, stable equilibrium can be lower-bounded
non-asymptotically with structured random matrix theory (matrix Bernstein /
Bandeira–van Handel on `ΔW = W ⊙ E`), giving
`P_die( λ_min(D_l̃ − ½(W̃ + W̃ᵀ)) > 0 ) ≥ 1 − δ` in terms of the row/column
ℓ₂ norms of `W`, the diagonal leak, and `σ`. That bound is then converted into
a *differentiable* training penalty that regularizes the high-leverage weights
instead of imposing a blunt uniform margin. The contrast case is explicit:
Li, Leong & Chaffey (2026) prove the worst-case spectral condition
`‖ΔW‖₂ < m` for *digital quantization of `W` only*; the new claim covers
random static multiplicative disorder across *every* circuit block (`W`, leak,
`U`, readout, skip) at `σ_gm ≈ 11.6 %` and dominates the uniform-margin
monDEQ on the accuracy–yield Pareto frontier.

**Claim 2 — width beats precision, with a per-die readout.** Once stability is
certified, static disorder *warps* the equilibrium feature map rather than
destroying it: refitting only the 26 linear readout weights per die recovers
about 85–90 % of the mismatch error (72.6 → 10.0 mean raw RMSE; 7.9 with the
mismatch-aware checkpoint; 51.6 → 7.9 there too). So internal weights can be
left completely untrimmed at `σ ≈ 11.6–20 %`, and precision can be bought
with *width* (a cheap `n²` crossbar) instead of with per-OTA trim DACs (an
expensive `2^k` unit cells per OTA). The quantity that has to be measured is
therefore the width-vs-precision Pareto frontier at matched power/area, not a
better trim.

**Claim 3 — continuous-time tracking turns the margin into bandwidth.** A
digital DEQ re-solves `z*(x_t)` from scratch for every sample (20–50
iterations). An analog equilibrium circuit does not have to: under global
contraction with monotonicity margin `μ > 0` on a realized die it never resets
and tracks the moving equilibrium, with the closed-form bound
`‖z(t) − z*(x(t))‖ ≤ (L/μ)·sup_t‖ẋ(t)‖` plus exponential decay. The margin is
therefore not a stability hyper-parameter but the *physical tracking
bandwidth* of the learned analog solver, giving one unified
bandwidth–accuracy–yield–power trade-off, demonstrated on a streaming
equalizer and dynamic sparse recovery with GF22FDX-grounded mismatch and
converter-inclusive end-to-end energy.

Together these make a claim that a circuits/CAD audience alone would not find
incremental: the hardware is the *instance*, the mathematics (RMT yield,
contraction tracking, width-vs-precision scaling) stands on its own and
generalizes to any multiplicatively disordered monotone network.

### 11.2 Provenance: the seven commits behind the current evidence base

All seven are on branch `cmos-mondeq` above `9f5c3ef`; numbers below are
quoted from the files those commits added, not re-derived.

| Commit | What it added | Key numbers (source) |
|---|---|---|
| `1703d91` | `why_mismatch_hurts.md` §4–6: component ablation on the mismatch-aware model, per-die readout recalibration, and the gm/Id bias sweep; plus `runs/mm_diag/readout_recal.py`, `runs/mm_diag/diagnose_ck.py`, `spice_mc/inv_sweep.scs`, `spice_mc/inv_extract.py` | Ablation at 11.6 % (10 dies): mismatch-aware model trained on `W` only gives `W` 11.1, `W` diagonal 6.1, `W` off-diagonal 11.1, leak 23.2, `U` 51.3, readout 26.4, everything 64.8; nominal-trained 34.0 / 12.6 / 34.7 / 31.2 / 41.8 / 24.7 / 54.9. Per-die readout refit on 256 calibration samples: mismatch-aware m = 0.25 51.6 mean / 91.5 worst → **7.9 / 10.8**; nominal m = 0.02 72.6 / 168 → **10.0 / 19.8**. gm/Id sweep: 28 nA → 33.9 V⁻¹, σ 11.9 %; 280 nA → 30.4, 12.0 %; 2.8 µA → 19.1, 6.9 %; 14 µA → 11.0, 3.7 %; implied `σ(ΔVth) ≈ 3.5 mV`; energy per inference `∝ C/(gm/Id)` rises only ≈ 3× |
| `5b5349f` | `why_mismatch_hurts.md` §8: per-OTA trim residual model and the trim × readout-refit results; `runs/f2_rerun/u_lr01_seed0_recal_s{0.0032,0.0063,0.0126}.json` | Trim range `R = ±35 %` (≈ 3σ of 11.6 %): 4-bit → step 4.4 %, residual σ 1.26 %; 5-bit → 2.2 %, 0.63 %; 6-bit → 1.1 %, 0.32 %. No-trim 72.6 / 168 → +refit 10.0 / 19.8; 4-bit 7.79 / 15.3 → **1.25 / 1.63**; 5-bit 3.94 / 7.59 → **0.84 / 0.97**; 6-bit 2.08 / 3.88 → 0.71 / 0.74 |
| `4d397ad` | `docs/icml_mondeq/power_budget.md`, `runs/power/power_budget.py`, `runs/power/power_budget.json`: the first-order OTA-C power ↔ mismatch ↔ speed budget | `N_OTA(F2, n = 21, d = 4) = 571` = 441 `W` + 84 `U` + 21 leak + 21 readout + 4 skip; at 2 mW / 50 fF: 1.751 µA per OTA, gm/Id 21.40 V⁻¹, `σ_gm` 7.69 %, settle 0.0333 µs, 0.0667 nJ per inference, 29.99 M inferences/s; at 0.2 mW `σ_gm` 11.09 %, at 20 µW 12.07 % (weak-inversion hold). F1 (n = 57, d = 10) 3943 OTAs, `σ_gm` 10.89 %; smooth2d (n = 62, d = 2) 4094 OTAs, 10.91 %. Conclusion: moderate inversion is **not** reached at 2 mW for these sizes |
| `02eb6ec` | `docs/icml_mondeq/calibration_ladder.md` (first version) and `runs/calib/calibration_ladder.py`: the per-die calibration-ladder protocol and its measured L0/L1 baseline | `n = 21`, `d = 4` → component count `n²+nd+n+n+d = 571` (not the approximate 570); L1 fits `n + 1 + d = 26` output coefficients per die. At `σ = 0.116`: nominal-trained L0 72.60 mean / 168.47 worst → L1 **9.96 / 19.81**; mismatch-aware (m = 0.25) 51.58 / 91.45 → **7.91 / 10.76**. Nominal test RMSEs 0.612 and 6.276. Conclusion: **no** minimal-code scheme meeting < 2 or < 1.27 is established; L2–L4 Pareto tables remain unmeasured |
| `509a3cf` | `docs/icml_mondeq/calibration_ladder.md` (updated with the measured sweeps) and `runs/calib/{nominal,aware}_w{069,116}.json`, `runs/calib/smoke.json` | Four full 10-die jobs at 256 calibration samples completed; `σ = 0.069` rows: nominal L0 42.46 / 91.76 → L1 5.92 / 10.82; mismatch-aware 30.83 / 55.50 → 5.94 / 7.33. Smoke test (`N_cal = 16`, one die, nominal-trained, `σ = .116`): L0 60.868, L1 52.354. Scope statement: measured L0/L1 only; no claims for L2–L4 |
| `3c21af0` | All-component mismatch in the code path: `cmos_mondeq/model.py`, `cmos_mondeq/eval_mismatch.py`, `cmos_mondeq/train.py`, and the new `cmos_mondeq/tests/test_all_component_mismatch.py` — i.e. mismatch is now applied to `W`, leak, `U`, readout and skip instead of `W` alone | Makes the §4 ablation and the §5 refit numbers above *all-component* rather than `W`-only: "everything" mismatched gives 54.9 raw RMSE (nominal-trained) and 64.8 (mismatch-aware `W`-trained); with a per-die readout refit, 10.0 / 19.8 and 7.9 / 10.8 at `σ = 11.6 %` |
| `8b1a2cd` | `docs/research/prior_art.md` and `docs/research/icml_strategy_and_moonshots.md`: the prior-art audit, the positioning matrix, and the three-pillar plan that this section records | Explicit *not new*: the z-space margin condition is a special case of Lyapunov diagonal stability (Forti & Tesi 1995; Kaszkurewicz & Bhaya 2000) plus monDEQ parameterization (Winston & Kolter 2020); "analog circuits solve equilibria for free" is established (Rozell 2008; Kendall 2020; Dillavou 2022/2024; Chaffey 2025 RTGD); "margin buffers weight perturbations" is known for bounded digital quantization (Li, Leong & Chaffey 2026, arXiv:2603.10562). Explicitly *open*: structured-RMT yield certificates + differentiable yield training; width-vs-precision scaling in disordered equilibrium networks; continuous-time streaming tracking DEQs with `margin = bandwidth` and converter-inclusive energy |

For completeness, the commit immediately below this group — `e7be787`, "margin
0.25 keeps certificate on 20/20 dies at sigma_gm = 11.6 %" — is already
recorded in §8 above and is the operating point the energy model adopts
(`MARGIN_DEFAULT = 0.25`).

### 11.3 Decisions made today (1 December 2026)

1. **Third benchmark = the 1D steady-state nonlinear heat equation.** The
   candidate in `Paper/outline.md` §6 was "nonlinear ODE equilibrium *or* 1D
   steady-state heat equation"; the heat equation is chosen because it is
   equilibrium-native by construction (a static boundary-value problem, so the
   circuit settles to the right answer without any time integration), it gives
   a clean multi-start uniqueness check against the certificate, and it is
   genuinely out-of-distribution relative to the two streaming tasks. Working
   widths: `d = 8` inputs, `n_out = 16` readout fields (placeholders until the
   discretization is frozen).
2. **The LMS/Wiener benchmark is version (b): analog sample stream → equalized
   symbol only.** The chip receives an analog sample stream and produces the
   equalized symbol; there is no on-chip downstream symbol-decision stage and
   no digital input path. This is the *analog-in* case, so the input DAC is
   not instantiated and the converter-inclusive energy accounting differs
   structurally from the other benchmarks (`analog_in=True` in
   `runs/power/energy_model.py`; `d = 9` is a placeholder pending the filter
   order).
3. **`Paper/` stays untracked.** `Paper/` is already in `.gitignore` (line 42)
   and `git ls-files Paper/` is empty; the paper draft is scratch space and
   must not enter the repository record. The repository's own record of the
   paper remains `docs/` + `PROGRESS.md`.
4. **Compute: ssr0 CPU first, Kaggle for overflow.** Training and sweeps run on
   this host; the private Kaggle kernel
   `awekill/hr-knet-friedman2-device-mismatch` (with the private dataset
   `awekill/kirchhoffnet-hw-refactor-code`) is used only when a run exceeds
   the local CPU budget, and remains the HR-KNet baseline path.
5. **Spectre is frozen at the existing GF22FDX numbers.** No new Spectre runs
   in the ICML push. The mismatch numbers quoted in the paper are the ones
   already measured: `σ_gm ≈ 11.6 %` for the interdigitated multi-finger
   weak-inversion tail (40 µm / 300 nm, nf = 16, 40 µA/300 nA reference,
   0.8 V, 27 °C, 200 mismatch runs per case, GF22FDX RVT/TT), gm/Id 33.9 V⁻¹
   at 28 nA, and `σ(ΔVth) ≈ 3.5 mV`. This is a scope decision, not a claim
   that the characterization is complete — the full-OTA characterization and
   the mismatch-disabled control remain open caveats (see §7.2).
6. **Energy is quoted end-to-end, converter-inclusive, at equal accuracy.**
   Every energy number in the paper includes the input DAC, the output ADC,
   the bias-up/duty-cycling overhead and the trim cost, and is compared against
   the digital DEQ and MLP baselines *at the same accuracy point* (Paper
   outline, Table 2). The first-order model is
   `runs/power/energy_model.py` (stdlib only, importable module + CLI) with
   its assumptions documented in `docs/icml_mondeq/energy_model.md` and its
   numbers in `runs/power/energy_model.json`; `runs/power/test_energy_model.py`
   guards the units, the monotonicity, and the consistency with the existing
   power budget. The first-order budget in `runs/power/power_budget.py` is
   unchanged and remains the mismatch/speed reference.

### 11.4 Work in progress

Planned artifacts for the pivot. Status is as observed in the working tree on
1 December 2026: **every file listed below now exists**, but most of them were
written in parallel and **none has been reviewed or recorded as a result**
here. They are listed so that the remaining review work is explicit.

| Artifact | Purpose | Status |
|---|---|---|
| `docs/icml_mondeq/theory_thm1.md` | Statement and proof of Theorem 1, the structured-RMT probabilistic yield certificate, in the units of the model (`λ_min(D_l̃ − ½(W̃ + W̃ᵀ)) > 0`) | in progress (file present in the working tree; not yet reviewed) |
| `docs/icml_mondeq/theory_thm2.md` | Statement and proof of Theorem 2, the continuous-time tracking-bandwidth bound `‖z(t) − z*(x(t))‖ ≤ (L/μ) sup_t‖ẋ(t)‖` | in progress (file present in the working tree; not yet reviewed) |
| `cmos_mondeq/yield_bound.py` | Differentiable yield objective: the structured-variance penalty that replaces the blunt uniform margin `m`, with the regularizer inside the implicit-gradient training loop | in progress (file present in the working tree; not yet reviewed) |
| `runs/theory/verify_rmt_bound.py` | Numerical verification of the Theorem 1 bound against Monte-Carlo dies (yield vs. σ) | in progress (script present in the working tree; results not yet audited) |
| `runs/theory/verify_tracking_bound.py` | Numerical verification of the Theorem 2 tracking bound on a streaming input | in progress (script present in the working tree; results not yet audited) |
| `bench/streaming_equalizer.py` | LMS/Wiener streaming equalizer benchmark, version (b): analog sample stream → equalized symbol | in progress (file present in the working tree; not yet reviewed) |
| `bench/lasso.py` | Streaming LASSO / dynamic sparse recovery benchmark | in progress (file present in the working tree; not yet reviewed) |
| `bench/heat1d.py` | 1D steady-state nonlinear heat equation benchmark (the decided third benchmark) | in progress (file present in the working tree; not yet reviewed) |
| `runs/power/energy_model.py` | Converter-inclusive, trim-inclusive first-order energy/area model with the margin-linked settling law; CLI writes `runs/power/energy_model.json` | **in progress** (this entry; module, JSON, doc and pytest suite written, constants still partly placeholders pending a GF22FDX layout check and the Murmann ADC survey) |

Nothing in this section is a result. The reporting rule at the end of §1–§10
applies unchanged: a number is only "final" when its referenced log or JSON
contains the completed evaluation with an unambiguous run identity and a clear
metric/split.

---
