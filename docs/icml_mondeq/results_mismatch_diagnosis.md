# CMOS MonDEQ mismatch diagnosis

## Status and method
Investigation underway. This report distinguishes known project baseline evidence from additional component ablations in `runs/mm_diag/diagnose.py` (20 die seeds, 10% lognormal variation). In the matrix parameterization, `W_ii = (gamma_i - margin - ||A[:,i]||²)/s_max`, so the trained self-loop is intentionally close to canceling the leak at small state. The nominal contraction certificate bounds `Gamma - sym(W)`; independent multiplicative perturbations do not preserve the structured identity and can erase its margin.

## Prior observed baseline
| margin | nominal raw RMSE | 10% mismatch raw RMSE | certificate survival |
|---|---:|---:|---:|
| .02 | 1.03 | ~41 | 0/20 |
| .2 | 1.68 | ~38 | 20/20 |

Even where the certificate survives, mismatch causes catastrophic prediction degradation; loss of contraction is therefore not the sole cause. Component ablations and mitigation runs to be added after completion.

## Hardware assumption
Leak trimming would require a per-die observable certificate deficit (e.g. estimating the smallest eigenvalue of the realized symmetric incremental-conductance matrix) and a programmable uniform leak/current adjustment. This is a calibration assumption, not an existing circuit capability or free guarantee; uniform Γ increase by δ shifts the symmetric certificate by exactly δI, provided Γ adjustment is physically realizable.
