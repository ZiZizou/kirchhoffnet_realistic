# First-order OTA-C power ↔ mismatch ↔ speed budget

**Purpose.** A transparent sanity-check, not a circuit-level power estimate or a foundry sign-off. The reproducible calculation is [`runs/power/power_budget.py`](../../runs/power/power_budget.py); its complete numeric output is [`runs/power/power_budget.json`](../../runs/power/power_budget.json). Run with `venv/bin/python runs/power/power_budget.py`.

## Assumptions and mapping

`cmos_mondeq/model.py` implements `F=-Gamma*u + W sigma(u) + Ux + b`; crossbar entries are shared-sense OTAs including the diagonal, `u` is `n×d`, leak is per node, readout is `n_out×n`, and skip is a separate `d→n_out` linear path. Thus

`N_OTA = n² + nd + n + n_out*n + d*n_out`.

This count treats every scalar in those terms as one OTA, including the output skip weights. For `n_out=1`, the counts below follow. If the diagonal is folded into the leak device, count can fall by `n` only if one physical OTA implements both terms (otherwise the total count is unchanged); if using `E` crossbar edges, substitute `E` for `n²`; low-rank factorization changes count only when it actually reduces the number of realized OTA products, not merely the trainable parameterization. This is an OTA-*count* mapping, not a claim the idealized model's learned matrix is directly realizable with these exact circuits.

Power is `P=VDD*(2*sum_k I_tail,k + I_bias_overhead)`, with `VDD=0.8 V`, two current-consuming branches/devices per OTA (`c_ota=2`), and overhead set to 20% of total power. Uniform current is `I_tail = 0.8*P/(0.8*2*N_OTA)`. This excludes capacitor charging energy beyond the stated supply-current budget, buffers, clocks, conversion, and leakage not already in OTA count.

Mismatch points are the Spectre sweep in [`why_mismatch_hurts.md`](why_mismatch_hurts.md#L64-L78): 28 nA: gm/Id 33.9 V⁻¹, σ 11.9%; 280 nA: 30.4, 12.0%; 2.8 µA: 19.1, 6.9%; 14 µA: 11.0, 3.7%. The script interpolates gm/Id linearly against log current, and approximates σ_gm(I) as `3.5 mV × gm/Id + 0.2%` floor. 3.5 mV is the sweep's equivalent threshold-mismatch scale; this simple approximation is not a fit to a complete OTA and differs modestly from sampled values. At currents below 28 nA it holds gm/Id at the first measured value (weak-inversion extrapolation); above 14 µA it holds the final point. These are mirror-current sigma proxies for OTA gm, not direct complete-OTA measurements. Layout results in [`mismatch_realism.md`](mismatch_realism.md) show real mismatch depends on geometry/layout; do not conflate this illustrative curve with the later layout-specific headline.

For speed, `gm=I_tail*(gm/Id)`, `τ=C/gm`, and `t_settle=25τ`; 25τ is a conservative margin-0.02 settling proxy from the robust convergence logs (about 10τ at margin 0.2). The calculation uses `C=50` and `200 fF`. At 300 K, `sqrt(kT/C)` is respectively 0.288 and 0.144 mV; against an explicitly illustrative 100 mV signal swing, this is 0.29% / 0.14%. Actual signal swing, noise bandwidth, OTA noise, parasitics, and required SNR are not established here, so these capacitor choices require circuit verification. Energy is `P*t_settle`, throughput is `1/t_settle`; numbers assume the entire allowed power is drawn continuously while settling.

## Uniform current, mismatch, settling and energy

Primary table uses 50 fF. For 200 fF, multiply settling time and energy by 4 and divide throughput by 4; tail current, gm/Id and mismatch are unchanged. Energy/inference is nJ; throughput is inferences/s. Percentages are σ_gm.

| Task | n / d | N_OTA | Cap | I/OTA (µA) | gm/Id (V⁻¹) | σ_gm | Settle (µs) | Energy (nJ) | Throughput (M/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2, 2 mW | 21 / 4 | 571 | 50 fF | 1.751 | 21.40 | 7.69% | 0.0333 | 0.0667 | 29.99 |
| F2, 0.2 mW | 21 / 4 | 571 | 50 fF | 0.1751 | 31.11 | 11.09% | 0.229 | 0.0459 | 4.36 |
| F2, 20 µW | 21 / 4 | 571 | 50 fF | 0.01751 | 33.90* | 12.07% | 2.105 | 0.0421 | 0.475 |
| F1, 2 mW | 57 / 10 | 3943 | 50 fF | 0.2536 | 30.55 | 10.89% | 0.161 | 0.323 | 6.20 |
| F1, 0.2 mW | 57 / 10 | 3943 | 50 fF | 0.02536 | 33.90* | 12.07% | 1.454 | 0.291 | 0.688 |
| F1, 20 µW | 57 / 10 | 3943 | 50 fF | 0.002536 | 33.90* | 12.07% | 14.54 | 0.291 | 0.0688 |
| smooth2d, 2 mW | 62 / 2 | 4094 | 50 fF | 0.2443 | 30.61 | 10.91% | 0.167 | 0.334 | 5.98 |
| smooth2d, 0.2 mW | 62 / 2 | 4094 | 50 fF | 0.02443 | 33.90* | 12.07% | 1.510 | 0.302 | 0.662 |
| smooth2d, 20 µW | 62 / 2 | 4094 | 50 fF | 0.002443 | 33.90* | 12.07% | 15.10 | 0.302 | 0.0662 |

*Weak-inversion end-point hold, not a new measurement. Hidden widths: F2=21 and F1=57 from requested checkpoint args; smooth2d=62 from the first line of `runs/s2d_final/u_lr01_seed0.log`. `n_out=1` for all tasks. Counts are for the specified logical model, not a measured chip netlist.

## Sensitivity-weighted allocation at 2 mW

We minimize `Σ_g N_g S_g² σ_g(I_g)²` subject to the same OTA current budget, using the five group counts above. Relative `S_g` are the mismatch-aware-model component-only ablation RMSEs in [`why_mismatch_hurts.md`](why_mismatch_hurts.md#L32-L47): W=11.1, U=51.3, leak=23.2, readout=26.4. Skip has no separate ablation, so conservatively assigns U's weight 51.3. These are empirical ablation RMSEs used as relative sensitivity proxies, not derivatives or statistically independent group sensitivities. Script performs deterministic pairwise current transfers to reduce the objective; reported allocations are approximate and should not be read as globally certified optima. The table gives resulting per-group currents and σ.

| Task | W current / σ | U current / σ | leak current / σ | readout current / σ | skip current / σ |
|---|---:|---:|---:|---:|---:|
| F2 | 0.601 µA / 9.53% | 7.247 µA / 5.21% | 2.066 µA / 7.41% | 2.529 µA / 7.06% | 7.420 µA / 5.17% |
| F1 | ≈0 / 12.07% | 1.628 µA / 7.82% | 0.438 µA / 10.07% | 0.542 µA / 9.71% | 1.617 µA / 7.83% |
| smooth2d | 0.0969 µA / 11.40% | 3.856 µA / 6.32% | 1.026 µA / 8.61% | 1.262 µA / 8.25% | 3.795 µA / 6.35% |

The F1 optimum essentially starves low-sensitivity W under this chosen objective; it is a warning about objective weighting, not a recommended design. A deployment should impose minimum current/headroom and stability constraints, include mismatch correlations and calibration, and validate all group sensitivities jointly. Equal-current totals and all unrounded allocations are in the JSON output.

## Conclusion

Under this model at 2 mW, the estimated uniform σ_gm is about **7.7% for F2** and **10.9% for F1 and smooth2d**. The smaller F2 is closer to moderate inversion, but its 1.75 µA per-OTA budget is still below the 2.8 µA measured point (gm/Id 19.1 V⁻¹, σ 6.9%); F1 and smooth2d are far below it. Thus moderate inversion is **not reached** for these task sizes at 2 mW under this count/power model. At 0.2 mW and 20 µW all tasks are in weak inversion, with roughly 11–12% estimated mismatch. Sensitivity-based nonuniform bias can buy lower σ on U/readout/skip at the expense of W, but does not change the total-power constraint and is not a validated solution. All conclusions are first-order scaling estimates: omitted OTA overheads or additional physical circuits reduce available tail current, while actual device sizing/layout and per-die calibration can materially alter mismatch.
