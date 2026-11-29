# Hardware retraining ablation rungs

All rungs share the Phase 3a/3b training recipe unless noted; the preset selects physical constraints and flags.

- **R0** is the unconstrained reference (no HW preset); it is the baseline for comparing hardware-aware training.
- **R1** (`phase3a_core`) enables core hardware constraints. It tests the effect of physical bounds and analog nonidealities; the extra constraints can increase training cost modestly.
- **R1d** (`phase3a_core_diff`) uses differential A/B encoding rather than the core rung's ratio style, probing a differential implementation; encoding changes hardware behavior but not nominal task inputs.
- **R2** (`phase3a_full`) is the full Phase 3a constraint set, including rails, bounded elements, and the time/physical model. It is the primary physical baseline.
- **R3** (`phase3b_tm`) adds the Phase 3b time-multiplexed readout behavior to the full hardware baseline; the extra circuit effects can affect runtime and evaluation.
- **R2id** keeps the R2 preset but changes only core interstage transfer to a parameter-free identity copy (still subject to hardware rail clamp). This removes the residual-relu-tanh shaping between core stages; the separate post-readout transfer is unchanged.
- **R2nf** keeps R2 but disables `freeze_read`, so core read currents are recomputed during integration instead of frozen. This is physically closer to dynamic read behavior. It runs on the live-core fast Heun kernels (about 1.45x R2's per-batch CPU time; the legacy path is about 6x).
- **R2mm** uses `phase3a_full_mm`: R2 plus independent per-slot mismatch σ values (Isat 0.05, g 0.10, A 0.01, B 0.01, θ 0.1 in the conventions documented in Phase 3a §3.9). Mismatch is applied in training; evaluation remains nominal by default.
- **R2ow** (`phase3a_full_oneway`) keeps one current-mirror leg per core and boundary OTA; see the R2ow section below.


## R2ow — one-way OTA edges

`R2ow` uses `phase3a_full_oneway`, which adds `hw_one_way_edges` to R2. Each core and boundary OTA is deterministically assigned one retained mirror: +1 keeps the P/source leg and −1 keeps the N/sink leg, balanced within each family. For writable core sources, the same physical leg is removed at the mirrored source terminal (P uses the source P mirror current; N uses the source N mirror current). Boundary terminals remain ideal, undrained inputs; readout-sense edges are unchanged. The simpler edge therefore does not conserve charge across its two dynamic endpoints. Spectre export is not supported for this mode.
