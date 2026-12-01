# Converter-inclusive, trim-inclusive energy and area model

**Purpose.** A first-order, transparent energy and area model for the CMOS
monotone DEQ that (a) includes the converters an analog chip actually needs
(input DAC, output ADC), (b) includes the cost of per-OTA trimming, and
(c) links the settling time to the monotonicity margin that Theorem 2 turns
into tracking bandwidth. It is a sanity-check and a scaling model, **not** a
circuit-level power estimate or a foundry sign-off.

The reproducible calculation is
[`runs/power/energy_model.py`](../../runs/power/energy_model.py); its complete
numeric output is
[`runs/power/energy_model.json`](../../runs/power/energy_model.json); the
sanity tests are
[`runs/power/test_energy_model.py`](../../runs/power/test_energy_model.py).

Run with:

```
/home/annaik/miniconda3/bin/python runs/power/energy_model.py
/home/annaik/miniconda3/bin/python -m pytest runs/power/test_energy_model.py -q
```

**Relationship to the first-order budget.** This model *extends*
[`power_budget.md`](power_budget.md) and [`runs/power/power_budget.py`](../../runs/power/power_budget.py);
it does not replace it. The supply voltage, the two-branches-per-OTA count, the
20 % bias overhead, the Spectre gm/Id and mismatch curves, and the 50 fF /
200 fF node capacitances are all kept identical, and the gm/Id mirror used here
is cross-checked against the committed `power_budget.json` in the test suite.
This module deliberately does **not** `import power_budget`: that script has no
`if __name__ == "__main__"` guard, so importing it would re-execute the whole
budget and rewrite `power_budget.json`.

---

## 1. What the model adds, and why it matters for the paper

The first-order budget answers "how much power does the analog core burn and
how fast does it settle". It deliberately excludes conversion:

> "This excludes capacitor charging energy beyond the stated supply-current
> budget, buffers, clocks, conversion, and leakage not already in OTA count."
> — [`power_budget.md`](power_budget.md)

For the ICML framing that exclusion is fatal: the headline comparison is
*analog equilibrium circuit vs. digital DEQ vs. MLP at equal accuracy*, and in
such a comparison the converters and the trim are usually the terms that
decide the winner. A feed-forward analog IMC column is dominated by
inter-layer ADCs; an equilibrium circuit eliminates all *internal* ADCs but
still pays one input DAC and one output ADC. A per-OTA trim DAC is the
currency in which the "precision" side of "width beats precision" is paid.

This model therefore adds three pieces:

| Addition | Function | What it buys |
|---|---|---|
| Converter energy (DAC/ADC) | `dac_energy`, `adc_energy` | end-to-end energy *at equal accuracy* (Paper outline, Table 2) |
| Trim cost (area, power, calibration, bits) | `trim_cost` | the cost side of the width-vs-precision Pareto (Paper outline, Section 5) |
| Margin-linked settling | `ota_array` | energy responds to the monotonicity margin = tracking bandwidth of Theorem 2 |

---

## 2. Analog core: OTA count, static power, tau, and the margin-linked settling law

### 2.1 OTA count

Unchanged from the power budget:

| Group | Count | Meaning |
|---|---:|---|
| W | n² | crossbar entries (diagonal included) |
| U | n·d | input transconductors |
| leak | n | one leak device per state node |
| readout | n_out·n | output transconductors |
| skip | d | the d → n_out skip path, counted as d OTA-equivalents |

`N_OTA = n² + n·d + n + n_out·n + d`. For `n = 21, d = 4, n_out = 1` this is
**571**, matching `power_budget.json`. (Note the small convention difference
against the sentence in `power_budget.md` that writes the skip term as
`d·n_out`; the two agree for `n_out = 1`, which is the only case measured
today. `power_budget.py` itself uses `skip: d`, and this model follows the
script.)

This is an OTA-*count* mapping for the specified logical model, not a claim
that the trained matrix is directly realizable with these exact circuits.

### 2.2 Static power

`P_OTA = VDD · c_ota · N_OTA · I_tail`, with `VDD = 0.8 V` and `c_ota = 2`
current-consuming branches per OTA. Bias generation adds
`P_bias = BIAS_OVERHEAD_FRACTION · P_OTA` (20 %). Both constants are carried
over unchanged from `power_budget.py`.

### 2.3 tau and the settling law

`g_m = I_tail · (gm/Id)`, `tau = C_load / g_m`, with `gm/Id` interpolated
(log-log) over the Spectre bias sweep and `C_load = 50 fF` by default
(200 fF scales settling time and energy by 4).

The settling law is

```
mu_tilde = margin / MARGIN_REF
t_settle = k_settle · tau / mu_tilde          (tau_cert = tau / mu_tilde)
```

* `margin` is the certificate margin `m` from `Gamma − sym(W) ⪰ mI`
  ([`design.md`](design.md), §B.4). Default `MARGIN_DEFAULT = 0.25`, the
  recommended operating point (certificate survives on 20/20 dies at
  `sigma_gm = 11.6 %`, mean 10.8 raw RMSE).
* `MARGIN_REF = 0.25` normalizes `mu_tilde`, so `mu_tilde = 1` at the
  recommended margin and the settling time is `k_settle · tau` there.
* `k_settle = 2.0` by default and is an explicit argument. It is calibrated so
  that the model reproduces the historical **25·tau** settling proxy of
  `power_budget.py` at the margin-0.02 reference point
  (`k_settle / mu_tilde = 2.0 / 0.08 = 25`), and gives 2·tau at margin 0.25.

**Why the margin enters at all.** Theorem 2 (continuous-time tracking) turns
the monotonicity margin into a physical tracking bandwidth: for a globally
contracting realized die, `‖z(t) − z*(x(t))‖ ≤ (L/mu)·sup_t‖x'(t)‖`, so the
margin `mu` *is* the inverse of the tracking time constant. A first-order
energy model that ignored the margin would therefore price the circuit as if
the same settling time were available at any stability level, which is exactly
the quantity the yield certificate of Pillar 1 is supposed to buy. The law
above is the crudest possible reading of that link: the certified restoring
rate scales like `mu_tilde/tau`, so the settling time scales like
`tau/mu_tilde`.

**Caveat.** This is a *proxy*, not a derivation. The ODE settling experiment
in [`spike_results.md`](spike_results.md) reported dimensionless settling
times `gamma_min·t` of 24.74 / 23.63 / 10.30 at margins 0.02 / 0.05 / 0.2 —
a normalization by the *leak* rate, not by the OTA gm, so it is not directly
comparable to the `tau` multiples used here. `why_mismatch_hurts.md` §6
similarly notes the qualitative fact ("gm rises about 160×, so settling is
about 160× faster") without tying settling to the margin. A circuit-level
settling model (with the leak conductance, the crossbar gm distribution and the
compliance) is required before this law can be quoted as a prediction.

### 2.4 Energy per inference

`E_settle = P_OTA · t_settle` and `E_bias = P_bias · t_settle`, i.e. the
array draws its full static power throughout the settle window. Two optional
overheads are exposed:

* `bias_up_factor` — extra energy multiplier on the bias-generator energy
  (one bias ramp per inference when duty cycling). Default 0.
* `duty_cycle ∈ (0, 1]` — fraction of the wall-clock inference period during
  which the array is powered. Duty cycling biases the array off in the
  remainder, so the *period* lengthens by `1/duty_cycle` while the *energy*
  is unchanged; `bias_up_factor` is the right knob for the cost of bringing
  the bias back up.

For the streaming benchmarks the circuit never resets, so `end_to_end`
accepts `sample_period_s` to override the inference period; the analog energy
is then the continuous static power times the sample period.

---

## 3. Trim cost: `trim_cost(n_ota, bits)`

### 3.1 Model

Per-OTA `k`-bit trim DAC, binary-weighted current steering:

| Quantity | Formula | Note |
|---|---|---|
| unit cells per OTA | `2**k − 1` | MSB weight 1 down to LSB weight `1/2**(k-1)` |
| total cells | `n_ota · (2**k − 1)` | |
| DAC area | cells · `TRIM_UNIT_CELL_AREA_UM2` | 0.5 µm² per cell (placeholder) |
| logic area | `n_ota · TRIM_LOGIC_AREA_UM2` | shift register + decoder (placeholder) |
| storage area | `n_ota · k · TRIM_STORAGE_AREA_PER_BIT_UM2` | non-volatile code storage |
| static power | `VDD · (cells · I_unit + n_ota · I_bias)` | 10 pA per cell, 1 nA per-OTA bias |
| calibration time | `n_ota · TRIM_CAL_TIME_PER_OTA_S` | 10 µs per OTA measurement + code write |
| bits stored | `n_ota · k` | |

The unit current is chosen so the full-scale trim range stays near 1 % of the
OTA saturation current: for `k = 5` the 31 cells sum to 310 pA, about 1.1 % of
the 28 nA tail current, so the trim does not load the signal path.

`n_ota` is a number of *trimmed controls*, not necessarily OTAs: the same
function gives the readout-only per-die trim of the `n + 1 + d = 26`
coefficients discussed in
[`calibration_ladder.md`](calibration_ladder.md) by calling
`trim_cost(26, k)`.

### 3.2 Benefit side (residual mismatch)

From [`why_mismatch_hurts.md`](why_mismatch_hurts.md) §8, a `k`-bit trim over
a range `R = ±35 %` (≈ 3σ of the 11.6 % sign-off mismatch) leaves a residual
`sigma_res = (2R/2**k)/sqrt(12)`. The model reproduces the documented table
exactly:

| Trim bits | 4 | 5 | 6 | 0 (no trim) |
|---|---:|---:|---:|---:|
| residual sigma (%) | 1.26 | 0.63 | 0.32 | 11.6 (sign-off) |

Gm-measurement error is ignored, as it is in the source document.

### 3.3 Caveats

The area and leakage constants are **placeholders** that must be replaced by a
GF22FDX layout measurement before any area claim is made. The calibration time
assumes a per-OTA test mode with parallel test structures; `calibration_ladder.md`
§"Decision / limits" already flags that the L4 per-OTA measurement assumption
is a substantial hardware cost that must be included in any area
recommendation. The one-time calibration *energy* is not part of the
per-inference total; it is reported as `t_calibration_s` so a sweep script can
amortize it (`P_total · t_cal` divided by the expected number of inferences).

---

## 4. Converters

### 4.1 Figure of merit: choice and rationale

We use the **Walden** figure of merit, because it is unambiguous:

```
FoM_W = P / (2**N · f_s)      [J per conversion step]
E_conv = FoM_W · 2**N         [J per conversion]
P = E_conv · f_s              [W]
```

Default `WALDEN_FOM_ADC_FJ = 10 fJ/conv-step` for the output ADC and
`WALDEN_FOM_DAC_FJ = 20 fJ/conv-step` for the input DAC (current-steering
DACs are usually a little less efficient than SAR ADCs). The 1–10 fJ range is
the band usually quoted for MS/s SAR ADCs; **Murmann, "ADC Survey"
(IEEE JSSC 2020) is the source to check** for the chosen architecture and rate.

The **Schreier** convention (`FoM_S = SNDR_dB + 6.02·N + 1.76`, Schreier &
Hollis, IEEE JSSC 2003) is a *different* quantity: it needs the measured SNDR
and therefore cannot be converted into a power without the survey row for that
part. The often-quoted "170–180 dB for SAR ADCs at these rates" is therefore
only meaningful together with a resolution and an SNDR. For orientation, a
*quantization-limited* converter has `FoM_S = 12.04·N + 3.52` dB, so 175 dB
corresponds to `N ≈ 14.2` bits quantization-limited (`schreier_quantization_limited_bits`
in the module). The JSON output reports the quantization-limited Schreier
value for reference and flags the convention; **the energy numbers themselves
use Walden**.

### 4.2 Input DAC and the `analog_in` flag

`dac_energy(bits, n_inputs)` converts `n_inputs` channels per inference. With
`analog_in=True` the input is already an analog quantity — the
streaming-equalizer case, where an analog sample stream enters the chip — so
no input DAC is instantiated and the energy is **exactly zero**. This is the
single largest structural difference between the equalizer benchmark and the
others, and it is the reason the equalizer column looks so different.

### 4.3 Output ADC

`adc_energy(bits, n_outputs)` converts `n_outputs` channels per inference. The
readout width therefore sets the ADC cost directly: 32 coefficients (LASSO)
cost 8× more ADC energy than 4 (equalizer) at the same resolution.

---

## 5. Digital baselines

Both digital baselines are *energy* models with an explicit memory term, so
that the comparison is not a pure-arithmetic claim.

### 5.1 Digital monDEQ: `digital_mondeq_energy(n, d, n_out, iters, bits=8)`

`iters` is the **actual solver iteration count**, passed in by the caller
(the repository reports 7–9 iterations for safeguarded Newton and ~15–17 for
Anderson-DR on the evaluation set, [`spike_results.md`](spike_results.md) §4).

* MACs per iteration = `n² + n·d + n·n_out + d·n_out` (W, U, readout, skip).
* Weight traffic: the weights live in SRAM and are streamed once per batch of
  `weight_reuse` inferences; the default `weight_reuse = 1` is the
  **pessimistic** bound (a naive accelerator that reloads the weights for
  every inference). Production accelerators amortize this over a batch.
* Activation traffic: `iters · (n + d + n_out)` word fetches.
* Per-MAC energy: Horowitz ISSCC 2014 reports an 8-bit MAC at 0.2 pJ (45 nm),
  0.13 pJ (32 nm) and 0.03 pJ (15 nm). We interpolate **log-linearly in node**
  between the 32 nm and 15 nm rows to 22 nm, giving **0.062 pJ per 8-bit MAC**;
  operand widths above 8 bits scale super-linearly (bits^1.3) to reflect the
  multiplier array.

### 5.2 MLP: `mlp_energy(layer_sizes, bits=8)`

MACs = `Σ_i L_i·L_{i+1}`, one weight word fetch per weight, plus activation
traffic. The same per-MAC and per-word energies are used.

### 5.3 Memory energy

`MEM_ACCESS_PJ_32B = 6 pJ` per 32-bit SRAM word access at 22 nm, scaled
linearly in word width. **Placeholder**: Horowitz's memory-hierarchy table is
the source to check.

### 5.4 How to compare fairly

A digital implementation consumes and produces digital data, so it needs
**no** converters. The analog chip consumes a digital input (hence the input
DAC) and produces a digital output (hence the output ADC). The fair
"end-to-end at equal accuracy" comparison is therefore

```
analog chip : E_analog_settle + E_bias + E_input_dac + E_output_adc + E_trim
digital chip: E_digital_compute (memory + MACs)      [+ its own converters = 0]
```

and both must be reported at the same accuracy point.

---

## 6. End-to-end assembly: `end_to_end(...)`

Returns

```python
{
  "energy_J": {"analog_settle", "bias_overhead", "input_dac",
               "output_adc", "trim", "digital", "total"},
  "area_um2": {"ota_array", "capacitors", "trim", "dac", "adc", "total"},
  ... component detail ...
}
```

with the area terms

| Term | Formula |
|---|---|
| `ota_array` | `N_OTA · OTA_AREA_UM2` (5 µm² per OTA, placeholder) |
| `capacitors` | `n · C_load[fF] · CAP_AREA_UM2_PER_FF` (0.2 µm²/fF, placeholder) |
| `trim` | `trim_cost(...)["area_total_um2"]` |
| `dac` | `d · DAC_AREA_UM2_PER_CHANNEL` (0 if `analog_in`) |
| `adc` | `n_out · ADC_AREA_UM2_PER_CHANNEL` (0 if `output_digital=False`) |

---

## 7. Operating point and the sweep

Default operating point (all of these are named parameters in the module and
are exported in the JSON `assumptions` block, together with a rationale and a
citation placeholder):

| Parameter | Value | Why |
|---|---|---|
| `VDD_V` | 0.8 V | GF22FDX RVT/TT 27 °C operating point of the Spectre study |
| `C_OTA` | 2 | branches per OTA (from `power_budget.py`) |
| `BIAS_OVERHEAD_FRACTION` | 0.20 | bias generation (from `power_budget.py`) |
| `DEFAULT_I_TAIL_A` | 28 nA | Spectre weak-inversion reference bias (gm/Id 33.9 V⁻¹, σ 11.9 %) |
| `DEFAULT_C_LOAD_F` | 50 fF | the 50 fF case of the power budget |
| `MARGIN_DEFAULT` | 0.25 | recommended operating margin |
| `K_SETTLE` | 2.0 | calibrated to the historical 25·tau proxy at margin 0.02 |
| `SIGMA_SIGNOFF` | 0.116 | GF22FDX multi-finger tail mismatch |
| `TRIM_RANGE_FRACTION` | 0.35 | ±3σ trim range (why_mismatch_hurts §8) |
| `WALDEN_FOM_ADC_FJ` | 10 fJ | conservative end of the 1–10 fJ band; check Murmann |
| `WALDEN_FOM_DAC_FJ` | 20 fJ | DACs slightly less efficient than SAR ADCs |
| 8-bit MAC @ 22 nm | 0.062 pJ | Horowitz ISSCC 2014, log-linear node interpolation |
| SRAM 32-bit access @ 22 nm | 6 pJ | placeholder; Horowitz memory table to be checked |

The CLI sweeps four tasks:

| Task | d | n_out | analog in? | status |
|---|---:|---:|---|---|
| F2 | 4 | 1 | no | measured (Friedman2) |
| lms_eq | 9 | 1 | **yes** | placeholder — streaming LMS/Wiener equalizer, version (b): analog sample stream → equalized symbol only |
| lasso | 16 | 32 | no | placeholder — streaming LASSO |
| heat1d | 8 | 16 | no | placeholder — 1D steady-state nonlinear heat equation |

over `n ∈ {16, 21, 32, 48, 64, 96}` and trim bits `k ∈ {0, 2, 3, 4, 5, 6}`
(144 rows).

---

## 8. How to read the tables

**The converters, not the analog core, dominate the energy.** For F2 at
n = 21 the analog core is 2.70 pJ and the bias overhead 0.54 pJ, while the
4-channel input DAC costs 20.5 pJ and the 1-channel output ADC 2.56 pJ: the
input DAC alone is ~78 % of the 26.3 pJ total. This is the converter-inclusive
version of the observation that made feed-forward analog IMC unattractive
(`prior_art.md`, Bucket E) — it is also why the *analog-in* equalizer column
is structurally different.
**The equalizer case is where the equilibrium circuit wins outright.** With
`analog_in=True` the input DAC disappears; for lms_eq at n = 21 the analog
core (3.21 pJ) is the dominant term and the total falls to 6.42 pJ.

**The readout width sets the ADC cost.** lasso (n_out = 32) spends 81.9 pJ in
the output ADC and heat1d (n_out = 16) 41.0 pJ, against a 7.0 pJ and 4.6 pJ
analog core respectively. The analog core is *not* the bottleneck for
multi-output tasks.

**Trim energy is negligible; trim area is not.** For F2 at n = 21 the 5-bit
per-OTA trim draws 0.60 µW — 0.063 pJ per inference — but it costs
**11 848 µm², i.e. 4.15× the area of the OTA array itself** (571 OTAs at
5 µm² = 2855 µm²), and each extra trim bit nearly doubles it again (6-bit:
21 000 µm²). The calibration time is 5.71 ms per die at 10 µs per OTA. This is
the quantitative core of "width beats precision": a per-OTA trim is charged
`2**k` unit cells *per OTA*, while width is charged `n²` OTAs — so there is a
regime where buying accuracy with width is much cheaper than buying it with
trim bits. The counterpart of this table is the accuracy side already measured
in `why_mismatch_hurts.md` §8 (4-bit trim + per-die readout refit reaches
1.25 mean raw RMSE) and the width side, which is still to be run.

**The digital baseline is memory-bound, so it must be quoted with its
assumptions.** A digital monDEQ on the same F2 problem with 8 Newton
iterations costs 4.82 nJ per inference with the pessimistic
`weight_reuse = 1` accounting, and 1.57 nJ with a batch of 64. Both are two
to three orders of magnitude above the analog core energy, and the gap is
almost entirely SRAM traffic (6 pJ per 32-bit word). That is the expected
result for a dense 21×21 crossbar solved iteratively, but it is an
*architecture-level* claim about a naive accelerator, not a theorem about
digital DEQs, and the final table must state the reuse factor.

---

## 9. Limitations

1. **First-order only.** No parasitic extraction, no clock/buffer energy, no
   capacitor charging beyond the supply-current budget, no regulator losses,
   no clock-tree or I/O pad energy.
2. **Area constants are placeholders.** `OTA_AREA_UM2`, `CAP_AREA_UM2_PER_FF`,
   `DAC_AREA_UM2_PER_CHANNEL`, `ADC_AREA_UM2_PER_CHANNEL`,
   `TRIM_UNIT_CELL_AREA_UM2`, `TRIM_LOGIC_AREA_UM2` and
   `TRIM_STORAGE_AREA_PER_BIT_UM2` are assumptions to be replaced by a
   GF22FDX layout measurement.
3. **FoM constants must be checked against Murmann's ADC survey** for the
   chosen SAR/DAC architectures and rates; the Schreier dB convention quoted
   in the literature is not directly convertible without the measured SNDR.
4. **The settling law is a proxy** for the margin-bandwidth link of Theorem 2
   (see §2.3); it has not been validated against a transistor-level settling
   simulation.
5. **The converter model is per-conversion, not per-array.** A shared ADC
   front end with multiplexing would amortize better than one converter per
   channel; the model charges one conversion per channel per inference, which
   is the conservative choice.
6. **The trim calibration energy is excluded** from the per-inference total
   (it is reported separately as `t_calibration_s`); a full accounting must
   amortize it over the expected lifetime.
7. **The digital baselines are not optimized.** They model a straightforward
   accelerator; a systolic/weight-stationary design with batch reuse, or a
   different number format, changes them by more than the analog core does.

---

## 10. Reproduction and tests

```
/home/annaik/miniconda3/bin/python runs/power/energy_model.py            # writes the JSON
/home/annaik/miniconda3/bin/python runs/power/energy_model.py --markdown # prints the tables
/home/annaik/miniconda3/bin/python -m pytest runs/power/test_energy_model.py -q
```

The test suite checks: the OTA count against `power_budget.json`; the mirrored
gm/Id and sigma curves against `power_budget.json`; the internal consistency
of `ota_array` (tau, settling law, powers, energies); that the settling law
reproduces the 25·tau historical proxy at margin 0.02; that the trim residual
matches the documented 1.26 / 0.63 / 0.32 % table; monotonicity in width and
in trim bits; that `analog_in=True` zeroes the input-DAC energy; that the
converter energies follow the Walden relation; that the end-to-end breakdown
sums to the total; and that all energies are in joules and all areas in µm².

---

## 11. Tables

Generated by `runs/power/energy_model.py` from the default operating point
described in §7. Table A is the complete 144-row sweep; Table B isolates the
width sweep at `k = 0`; Table C isolates the trim sweep at the primary width
`n = 21`.

### Table A - full sweep (all tasks, widths, trim bits)

| Task | n | d | n_out | k | N_OTA | Area (mm^2) | E analog (pJ) | E bias (pJ) | E DAC (pJ) | E ADC (pJ) | E trim (pJ) | E total (pJ) | sigma_res (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 | 16 | 4 | 1 | 0 | 356 | 0.0042 | 1.680 | 0.336 | 20.480 | 2.560 | 0 | 25.056 | 11.600 |
| F2 | 16 | 4 | 1 | 2 | 356 | 0.0066 | 1.680 | 0.336 | 20.480 | 2.560 | 0.031 | 25.087 | 5.052 |
| F2 | 16 | 4 | 1 | 3 | 356 | 0.0073 | 1.680 | 0.336 | 20.480 | 2.560 | 0.032 | 25.088 | 2.526 |
| F2 | 16 | 4 | 1 | 4 | 356 | 0.0088 | 1.680 | 0.336 | 20.480 | 2.560 | 0.035 | 25.091 | 1.263 |
| F2 | 16 | 4 | 1 | 5 | 356 | 0.0116 | 1.680 | 0.336 | 20.480 | 2.560 | 0.039 | 25.096 | 0.631 |
| F2 | 16 | 4 | 1 | 6 | 356 | 0.0173 | 1.680 | 0.336 | 20.480 | 2.560 | 0.049 | 25.105 | 0.316 |
| F2 | 21 | 4 | 1 | 0 | 571 | 0.0054 | 2.695 | 0.539 | 20.480 | 2.560 | 0 | 26.274 | 11.600 |
| F2 | 21 | 4 | 1 | 2 | 571 | 0.0091 | 2.695 | 0.539 | 20.480 | 2.560 | 0.050 | 26.324 | 5.052 |
| F2 | 21 | 4 | 1 | 3 | 571 | 0.0103 | 2.695 | 0.539 | 20.480 | 2.560 | 0.051 | 26.325 | 2.526 |
| F2 | 21 | 4 | 1 | 4 | 571 | 0.0126 | 2.695 | 0.539 | 20.480 | 2.560 | 0.055 | 26.329 | 1.263 |
| F2 | 21 | 4 | 1 | 5 | 571 | 0.0172 | 2.695 | 0.539 | 20.480 | 2.560 | 0.063 | 26.337 | 0.631 |
| F2 | 21 | 4 | 1 | 6 | 571 | 0.0264 | 2.695 | 0.539 | 20.480 | 2.560 | 0.078 | 26.352 | 0.316 |
| F2 | 32 | 4 | 1 | 0 | 1220 | 0.0087 | 5.758 | 1.152 | 20.480 | 2.560 | 0 | 29.950 | 11.600 |
| F2 | 32 | 4 | 1 | 2 | 1220 | 0.0168 | 5.758 | 1.152 | 20.480 | 2.560 | 0.106 | 30.056 | 5.052 |
| F2 | 32 | 4 | 1 | 3 | 1220 | 0.0193 | 5.758 | 1.152 | 20.480 | 2.560 | 0.110 | 30.060 | 2.526 |
| F2 | 32 | 4 | 1 | 4 | 1220 | 0.0242 | 5.758 | 1.152 | 20.480 | 2.560 | 0.118 | 30.068 | 1.263 |
| F2 | 32 | 4 | 1 | 5 | 1220 | 0.0340 | 5.758 | 1.152 | 20.480 | 2.560 | 0.135 | 30.084 | 0.631 |
| F2 | 32 | 4 | 1 | 6 | 1220 | 0.0536 | 5.758 | 1.152 | 20.480 | 2.560 | 0.168 | 30.117 | 0.316 |
| F2 | 48 | 4 | 1 | 0 | 2596 | 0.0158 | 12.253 | 2.451 | 20.480 | 2.560 | 0 | 37.743 | 11.600 |
| F2 | 48 | 4 | 1 | 2 | 2596 | 0.0329 | 12.253 | 2.451 | 20.480 | 2.560 | 0.225 | 37.968 | 5.052 |
| F2 | 48 | 4 | 1 | 3 | 2596 | 0.0382 | 12.253 | 2.451 | 20.480 | 2.560 | 0.234 | 37.977 | 2.526 |
| F2 | 48 | 4 | 1 | 4 | 2596 | 0.0487 | 12.253 | 2.451 | 20.480 | 2.560 | 0.252 | 37.995 | 1.263 |
| F2 | 48 | 4 | 1 | 5 | 2596 | 0.0696 | 12.253 | 2.451 | 20.480 | 2.560 | 0.287 | 38.030 | 0.631 |
| F2 | 48 | 4 | 1 | 6 | 2596 | 0.1113 | 12.253 | 2.451 | 20.480 | 2.560 | 0.357 | 38.100 | 0.316 |
| F2 | 64 | 4 | 1 | 0 | 4484 | 0.0254 | 21.163 | 4.233 | 20.480 | 2.560 | 0 | 48.436 | 11.600 |
| F2 | 64 | 4 | 1 | 2 | 4484 | 0.0550 | 21.163 | 4.233 | 20.480 | 2.560 | 0.389 | 48.825 | 5.052 |
| F2 | 64 | 4 | 1 | 3 | 4484 | 0.0641 | 21.163 | 4.233 | 20.480 | 2.560 | 0.404 | 48.840 | 2.526 |
| F2 | 64 | 4 | 1 | 4 | 4484 | 0.0823 | 21.163 | 4.233 | 20.480 | 2.560 | 0.435 | 48.871 | 1.263 |
| F2 | 64 | 4 | 1 | 5 | 4484 | 0.1184 | 21.163 | 4.233 | 20.480 | 2.560 | 0.495 | 48.931 | 0.631 |
| F2 | 64 | 4 | 1 | 6 | 4484 | 0.1904 | 21.163 | 4.233 | 20.480 | 2.560 | 0.616 | 49.052 | 0.316 |
| F2 | 96 | 4 | 1 | 0 | 9796 | 0.0522 | 46.235 | 9.247 | 20.480 | 2.560 | 0 | 78.522 | 11.600 |
| F2 | 96 | 4 | 1 | 2 | 9796 | 0.1169 | 46.235 | 9.247 | 20.480 | 2.560 | 0.850 | 79.372 | 5.052 |
| F2 | 96 | 4 | 1 | 3 | 9796 | 0.1370 | 46.235 | 9.247 | 20.480 | 2.560 | 0.883 | 79.405 | 2.526 |
| F2 | 96 | 4 | 1 | 4 | 9796 | 0.1766 | 46.235 | 9.247 | 20.480 | 2.560 | 0.949 | 79.471 | 1.263 |
| F2 | 96 | 4 | 1 | 5 | 9796 | 0.2555 | 46.235 | 9.247 | 20.480 | 2.560 | 1.082 | 79.603 | 0.631 |
| F2 | 96 | 4 | 1 | 6 | 9796 | 0.4127 | 46.235 | 9.247 | 20.480 | 2.560 | 1.346 | 79.868 | 0.316 |
| lms_eq | 16 | 9 | 1 | 0 | 441 | 0.0039 | 2.081 | 0.416 | 0 | 2.560 | 0 | 5.058 | 11.600 |
| lms_eq | 16 | 9 | 1 | 2 | 441 | 0.0068 | 2.081 | 0.416 | 0 | 2.560 | 0.038 | 5.096 | 5.052 |
| lms_eq | 16 | 9 | 1 | 3 | 441 | 0.0077 | 2.081 | 0.416 | 0 | 2.560 | 0.040 | 5.097 | 2.526 |
| lms_eq | 16 | 9 | 1 | 4 | 441 | 0.0095 | 2.081 | 0.416 | 0 | 2.560 | 0.043 | 5.100 | 1.263 |
| lms_eq | 16 | 9 | 1 | 5 | 441 | 0.0130 | 2.081 | 0.416 | 0 | 2.560 | 0.049 | 5.106 | 0.631 |
| lms_eq | 16 | 9 | 1 | 6 | 441 | 0.0201 | 2.081 | 0.416 | 0 | 2.560 | 0.061 | 5.118 | 0.316 |
| lms_eq | 21 | 9 | 1 | 0 | 681 | 0.0051 | 3.214 | 0.643 | 0 | 2.560 | 0 | 6.417 | 11.600 |
| lms_eq | 21 | 9 | 1 | 2 | 681 | 0.0096 | 3.214 | 0.643 | 0 | 2.560 | 0.059 | 6.476 | 5.052 |
| lms_eq | 21 | 9 | 1 | 3 | 681 | 0.0110 | 3.214 | 0.643 | 0 | 2.560 | 0.061 | 6.478 | 2.526 |
| lms_eq | 21 | 9 | 1 | 4 | 681 | 0.0138 | 3.214 | 0.643 | 0 | 2.560 | 0.066 | 6.483 | 1.263 |
| lms_eq | 21 | 9 | 1 | 5 | 681 | 0.0192 | 3.214 | 0.643 | 0 | 2.560 | 0.075 | 6.492 | 0.631 |
| lms_eq | 21 | 9 | 1 | 6 | 681 | 0.0302 | 3.214 | 0.643 | 0 | 2.560 | 0.094 | 6.511 | 0.316 |
| lms_eq | 32 | 9 | 1 | 0 | 1385 | 0.0087 | 6.537 | 1.307 | 0 | 2.560 | 0 | 10.404 | 11.600 |
| lms_eq | 32 | 9 | 1 | 2 | 1385 | 0.0179 | 6.537 | 1.307 | 0 | 2.560 | 0.120 | 10.524 | 5.052 |
| lms_eq | 32 | 9 | 1 | 3 | 1385 | 0.0207 | 6.537 | 1.307 | 0 | 2.560 | 0.125 | 10.529 | 2.526 |
| lms_eq | 32 | 9 | 1 | 4 | 1385 | 0.0263 | 6.537 | 1.307 | 0 | 2.560 | 0.134 | 10.538 | 1.263 |
| lms_eq | 32 | 9 | 1 | 5 | 1385 | 0.0375 | 6.537 | 1.307 | 0 | 2.560 | 0.153 | 10.557 | 0.631 |
| lms_eq | 32 | 9 | 1 | 6 | 1385 | 0.0597 | 6.537 | 1.307 | 0 | 2.560 | 0.190 | 10.595 | 0.316 |
| lms_eq | 48 | 9 | 1 | 0 | 2841 | 0.0162 | 13.409 | 2.682 | 0 | 2.560 | 0 | 18.651 | 11.600 |
| lms_eq | 48 | 9 | 1 | 2 | 2841 | 0.0349 | 13.409 | 2.682 | 0 | 2.560 | 0.247 | 18.897 | 5.052 |
| lms_eq | 48 | 9 | 1 | 3 | 2841 | 0.0408 | 13.409 | 2.682 | 0 | 2.560 | 0.256 | 18.907 | 2.526 |
| lms_eq | 48 | 9 | 1 | 4 | 2841 | 0.0523 | 13.409 | 2.682 | 0 | 2.560 | 0.275 | 18.926 | 1.263 |
| lms_eq | 48 | 9 | 1 | 5 | 2841 | 0.0751 | 13.409 | 2.682 | 0 | 2.560 | 0.314 | 18.964 | 0.631 |
| lms_eq | 48 | 9 | 1 | 6 | 2841 | 0.1207 | 13.409 | 2.682 | 0 | 2.560 | 0.390 | 19.041 | 0.316 |
| lms_eq | 64 | 9 | 1 | 0 | 4809 | 0.0262 | 22.697 | 4.539 | 0 | 2.560 | 0 | 29.797 | 11.600 |
| lms_eq | 64 | 9 | 1 | 2 | 4809 | 0.0579 | 22.697 | 4.539 | 0 | 2.560 | 0.417 | 30.214 | 5.052 |
| lms_eq | 64 | 9 | 1 | 3 | 4809 | 0.0678 | 22.697 | 4.539 | 0 | 2.560 | 0.434 | 30.230 | 2.526 |
| lms_eq | 64 | 9 | 1 | 4 | 4809 | 0.0873 | 22.697 | 4.539 | 0 | 2.560 | 0.466 | 30.263 | 1.263 |
| lms_eq | 64 | 9 | 1 | 5 | 4809 | 0.1260 | 22.697 | 4.539 | 0 | 2.560 | 0.531 | 30.328 | 0.631 |
| lms_eq | 64 | 9 | 1 | 6 | 4809 | 0.2032 | 22.697 | 4.539 | 0 | 2.560 | 0.661 | 30.457 | 0.316 |
| lms_eq | 96 | 9 | 1 | 0 | 10281 | 0.0539 | 48.524 | 9.705 | 0 | 2.560 | 0 | 60.789 | 11.600 |
| lms_eq | 96 | 9 | 1 | 2 | 10281 | 0.1217 | 48.524 | 9.705 | 0 | 2.560 | 0.892 | 61.681 | 5.052 |
| lms_eq | 96 | 9 | 1 | 3 | 10281 | 0.1428 | 48.524 | 9.705 | 0 | 2.560 | 0.927 | 61.716 | 2.526 |
| lms_eq | 96 | 9 | 1 | 4 | 10281 | 0.1844 | 48.524 | 9.705 | 0 | 2.560 | 0.996 | 61.785 | 1.263 |
| lms_eq | 96 | 9 | 1 | 5 | 10281 | 0.2672 | 48.524 | 9.705 | 0 | 2.560 | 1.135 | 61.924 | 0.631 |
| lms_eq | 96 | 9 | 1 | 6 | 10281 | 0.4322 | 48.524 | 9.705 | 0 | 2.560 | 1.412 | 62.201 | 0.316 |
| lasso | 16 | 16 | 32 | 0 | 1056 | 0.0566 | 4.984 | 0.997 | 81.920 | 81.920 | 0 | 169.821 | 11.600 |
| lasso | 16 | 16 | 32 | 2 | 1056 | 0.0636 | 4.984 | 0.997 | 81.920 | 81.920 | 0.092 | 169.913 | 5.052 |
| lasso | 16 | 16 | 32 | 3 | 1056 | 0.0658 | 4.984 | 0.997 | 81.920 | 81.920 | 0.095 | 169.916 | 2.526 |
| lasso | 16 | 16 | 32 | 4 | 1056 | 0.0701 | 4.984 | 0.997 | 81.920 | 81.920 | 0.102 | 169.923 | 1.263 |
| lasso | 16 | 16 | 32 | 5 | 1056 | 0.0786 | 4.984 | 0.997 | 81.920 | 81.920 | 0.117 | 169.937 | 0.631 |
| lasso | 16 | 16 | 32 | 6 | 1056 | 0.0955 | 4.984 | 0.997 | 81.920 | 81.920 | 0.145 | 169.966 | 0.316 |
| lasso | 21 | 16 | 32 | 0 | 1486 | 0.0588 | 7.014 | 1.403 | 81.920 | 81.920 | 0 | 172.256 | 11.600 |
| lasso | 21 | 16 | 32 | 2 | 1486 | 0.0686 | 7.014 | 1.403 | 81.920 | 81.920 | 0.129 | 172.385 | 5.052 |
| lasso | 21 | 16 | 32 | 3 | 1486 | 0.0717 | 7.014 | 1.403 | 81.920 | 81.920 | 0.134 | 172.390 | 2.526 |
| lasso | 21 | 16 | 32 | 4 | 1486 | 0.0777 | 7.014 | 1.403 | 81.920 | 81.920 | 0.144 | 172.400 | 1.263 |
| lasso | 21 | 16 | 32 | 5 | 1486 | 0.0897 | 7.014 | 1.403 | 81.920 | 81.920 | 0.164 | 172.420 | 0.631 |
| lasso | 21 | 16 | 32 | 6 | 1486 | 0.1135 | 7.014 | 1.403 | 81.920 | 81.920 | 0.204 | 172.460 | 0.316 |
| lasso | 32 | 16 | 32 | 0 | 2608 | 0.0646 | 12.309 | 2.462 | 81.920 | 81.920 | 0 | 178.611 | 11.600 |
| lasso | 32 | 16 | 32 | 2 | 2608 | 0.0818 | 12.309 | 2.462 | 81.920 | 81.920 | 0.226 | 178.837 | 5.052 |
| lasso | 32 | 16 | 32 | 3 | 2608 | 0.0871 | 12.309 | 2.462 | 81.920 | 81.920 | 0.235 | 178.846 | 2.526 |
| lasso | 32 | 16 | 32 | 4 | 2608 | 0.0977 | 12.309 | 2.462 | 81.920 | 81.920 | 0.253 | 178.864 | 1.263 |
| lasso | 32 | 16 | 32 | 5 | 2608 | 0.1187 | 12.309 | 2.462 | 81.920 | 81.920 | 0.288 | 178.899 | 0.631 |
| lasso | 32 | 16 | 32 | 6 | 2608 | 0.1605 | 12.309 | 2.462 | 81.920 | 81.920 | 0.358 | 178.969 | 0.316 |
| lasso | 48 | 16 | 32 | 0 | 4672 | 0.0750 | 22.051 | 4.410 | 81.920 | 81.920 | 0 | 190.301 | 11.600 |
| lasso | 48 | 16 | 32 | 2 | 4672 | 0.1059 | 22.051 | 4.410 | 81.920 | 81.920 | 0.406 | 190.706 | 5.052 |
| lasso | 48 | 16 | 32 | 3 | 4672 | 0.1155 | 22.051 | 4.410 | 81.920 | 81.920 | 0.421 | 190.722 | 2.526 |
| lasso | 48 | 16 | 32 | 4 | 4672 | 0.1344 | 22.051 | 4.410 | 81.920 | 81.920 | 0.453 | 190.754 | 1.263 |
| lasso | 48 | 16 | 32 | 5 | 4672 | 0.1720 | 22.051 | 4.410 | 81.920 | 81.920 | 0.516 | 190.817 | 0.631 |
| lasso | 48 | 16 | 32 | 6 | 4672 | 0.2470 | 22.051 | 4.410 | 81.920 | 81.920 | 0.642 | 190.943 | 0.316 |
| lasso | 64 | 16 | 32 | 0 | 7248 | 0.0881 | 34.209 | 6.842 | 81.920 | 81.920 | 0 | 204.891 | 11.600 |
| lasso | 64 | 16 | 32 | 2 | 7248 | 0.1359 | 34.209 | 6.842 | 81.920 | 81.920 | 0.629 | 205.520 | 5.052 |
| lasso | 64 | 16 | 32 | 3 | 7248 | 0.1508 | 34.209 | 6.842 | 81.920 | 81.920 | 0.654 | 205.544 | 2.526 |
| lasso | 64 | 16 | 32 | 4 | 7248 | 0.1801 | 34.209 | 6.842 | 81.920 | 81.920 | 0.703 | 205.593 | 1.263 |
| lasso | 64 | 16 | 32 | 5 | 7248 | 0.2385 | 34.209 | 6.842 | 81.920 | 81.920 | 0.800 | 205.691 | 0.631 |
| lasso | 64 | 16 | 32 | 6 | 7248 | 0.3548 | 34.209 | 6.842 | 81.920 | 81.920 | 0.996 | 205.886 | 0.316 |
| lasso | 96 | 16 | 32 | 0 | 13936 | 0.1218 | 65.775 | 13.155 | 81.920 | 81.920 | 0 | 242.770 | 11.600 |
| lasso | 96 | 16 | 32 | 2 | 13936 | 0.2138 | 65.775 | 13.155 | 81.920 | 81.920 | 1.210 | 243.979 | 5.052 |
| lasso | 96 | 16 | 32 | 3 | 13936 | 0.2424 | 65.775 | 13.155 | 81.920 | 81.920 | 1.257 | 244.026 | 2.526 |
| lasso | 96 | 16 | 32 | 4 | 13936 | 0.2988 | 65.775 | 13.155 | 81.920 | 81.920 | 1.351 | 244.120 | 1.263 |
| lasso | 96 | 16 | 32 | 5 | 13936 | 0.4110 | 65.775 | 13.155 | 81.920 | 81.920 | 1.539 | 244.308 | 0.631 |
| lasso | 96 | 16 | 32 | 6 | 13936 | 0.6347 | 65.775 | 13.155 | 81.920 | 81.920 | 1.915 | 244.684 | 0.316 |
| heat1d | 16 | 8 | 16 | 0 | 664 | 0.0291 | 3.134 | 0.627 | 40.960 | 40.960 | 0 | 85.681 | 11.600 |
| heat1d | 16 | 8 | 16 | 2 | 664 | 0.0335 | 3.134 | 0.627 | 40.960 | 40.960 | 0.058 | 85.738 | 5.052 |
| heat1d | 16 | 8 | 16 | 3 | 664 | 0.0348 | 3.134 | 0.627 | 40.960 | 40.960 | 0.060 | 85.741 | 2.526 |
| heat1d | 16 | 8 | 16 | 4 | 664 | 0.0375 | 3.134 | 0.627 | 40.960 | 40.960 | 0.064 | 85.745 | 1.263 |
| heat1d | 16 | 8 | 16 | 5 | 664 | 0.0429 | 3.134 | 0.627 | 40.960 | 40.960 | 0.073 | 85.754 | 0.631 |
| heat1d | 16 | 8 | 16 | 6 | 664 | 0.0535 | 3.134 | 0.627 | 40.960 | 40.960 | 0.091 | 85.772 | 0.316 |
| heat1d | 21 | 8 | 16 | 0 | 974 | 0.0307 | 4.597 | 0.919 | 40.960 | 40.960 | 0 | 87.436 | 11.600 |
| heat1d | 21 | 8 | 16 | 2 | 974 | 0.0371 | 4.597 | 0.919 | 40.960 | 40.960 | 0.085 | 87.521 | 5.052 |
| heat1d | 21 | 8 | 16 | 3 | 974 | 0.0391 | 4.597 | 0.919 | 40.960 | 40.960 | 0.088 | 87.524 | 2.526 |
| heat1d | 21 | 8 | 16 | 4 | 974 | 0.0430 | 4.597 | 0.919 | 40.960 | 40.960 | 0.094 | 87.531 | 1.263 |
| heat1d | 21 | 8 | 16 | 5 | 974 | 0.0509 | 4.597 | 0.919 | 40.960 | 40.960 | 0.108 | 87.544 | 0.631 |
| heat1d | 21 | 8 | 16 | 6 | 974 | 0.0665 | 4.597 | 0.919 | 40.960 | 40.960 | 0.134 | 87.570 | 0.316 |
| heat1d | 32 | 8 | 16 | 0 | 1832 | 0.0351 | 8.647 | 1.729 | 40.960 | 40.960 | 0 | 92.296 | 11.600 |
| heat1d | 32 | 8 | 16 | 2 | 1832 | 0.0472 | 8.647 | 1.729 | 40.960 | 40.960 | 0.159 | 92.455 | 5.052 |
| heat1d | 32 | 8 | 16 | 3 | 1832 | 0.0509 | 8.647 | 1.729 | 40.960 | 40.960 | 0.165 | 92.461 | 2.526 |
| heat1d | 32 | 8 | 16 | 4 | 1832 | 0.0583 | 8.647 | 1.729 | 40.960 | 40.960 | 0.178 | 92.473 | 1.263 |
| heat1d | 32 | 8 | 16 | 5 | 1832 | 0.0731 | 8.647 | 1.729 | 40.960 | 40.960 | 0.202 | 92.498 | 0.631 |
| heat1d | 32 | 8 | 16 | 6 | 1832 | 0.1025 | 8.647 | 1.729 | 40.960 | 40.960 | 0.252 | 92.548 | 0.316 |
| heat1d | 48 | 8 | 16 | 0 | 3512 | 0.0436 | 16.576 | 3.315 | 40.960 | 40.960 | 0 | 101.811 | 11.600 |
| heat1d | 48 | 8 | 16 | 2 | 3512 | 0.0668 | 16.576 | 3.315 | 40.960 | 40.960 | 0.305 | 102.116 | 5.052 |
| heat1d | 48 | 8 | 16 | 3 | 3512 | 0.0740 | 16.576 | 3.315 | 40.960 | 40.960 | 0.317 | 102.128 | 2.526 |
| heat1d | 48 | 8 | 16 | 4 | 3512 | 0.0882 | 16.576 | 3.315 | 40.960 | 40.960 | 0.340 | 102.151 | 1.263 |
| heat1d | 48 | 8 | 16 | 5 | 3512 | 0.1165 | 16.576 | 3.315 | 40.960 | 40.960 | 0.388 | 102.199 | 0.631 |
| heat1d | 48 | 8 | 16 | 6 | 3512 | 0.1729 | 16.576 | 3.315 | 40.960 | 40.960 | 0.482 | 102.293 | 0.316 |
| heat1d | 64 | 8 | 16 | 0 | 5704 | 0.0548 | 26.922 | 5.384 | 40.960 | 40.960 | 0 | 114.226 | 11.600 |
| heat1d | 64 | 8 | 16 | 2 | 5704 | 0.0924 | 26.922 | 5.384 | 40.960 | 40.960 | 0.495 | 114.721 | 5.052 |
| heat1d | 64 | 8 | 16 | 3 | 5704 | 0.1041 | 26.922 | 5.384 | 40.960 | 40.960 | 0.514 | 114.740 | 2.526 |
| heat1d | 64 | 8 | 16 | 4 | 5704 | 0.1272 | 26.922 | 5.384 | 40.960 | 40.960 | 0.553 | 114.779 | 1.263 |
| heat1d | 64 | 8 | 16 | 5 | 5704 | 0.1731 | 26.922 | 5.384 | 40.960 | 40.960 | 0.630 | 114.856 | 0.631 |
| heat1d | 64 | 8 | 16 | 6 | 5704 | 0.2647 | 26.922 | 5.384 | 40.960 | 40.960 | 0.784 | 115.009 | 0.316 |
| heat1d | 96 | 8 | 16 | 0 | 11624 | 0.0847 | 54.863 | 10.973 | 40.960 | 40.960 | 0 | 147.755 | 11.600 |
| heat1d | 96 | 8 | 16 | 2 | 11624 | 0.1614 | 54.863 | 10.973 | 40.960 | 40.960 | 1.009 | 148.764 | 5.052 |
| heat1d | 96 | 8 | 16 | 3 | 11624 | 0.1852 | 54.863 | 10.973 | 40.960 | 40.960 | 1.048 | 148.803 | 2.526 |
| heat1d | 96 | 8 | 16 | 4 | 11624 | 0.2323 | 54.863 | 10.973 | 40.960 | 40.960 | 1.127 | 148.882 | 1.263 |
| heat1d | 96 | 8 | 16 | 5 | 11624 | 0.3259 | 54.863 | 10.973 | 40.960 | 40.960 | 1.283 | 149.038 | 0.631 |
| heat1d | 96 | 8 | 16 | 6 | 11624 | 0.5124 | 54.863 | 10.973 | 40.960 | 40.960 | 1.597 | 149.352 | 0.316 |

### Table B - untrimmed (k = 0), width sweep

| Task | n | N_OTA | Area (mm^2) | E analog (pJ) | E DAC (pJ) | E ADC (pJ) | E total (pJ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F2 | 16 | 356 | 0.0042 | 1.680 | 20.480 | 2.560 | 25.056 |
| F2 | 21 | 571 | 0.0054 | 2.695 | 20.480 | 2.560 | 26.274 |
| F2 | 32 | 1220 | 0.0087 | 5.758 | 20.480 | 2.560 | 29.950 |
| F2 | 48 | 2596 | 0.0158 | 12.253 | 20.480 | 2.560 | 37.743 |
| F2 | 64 | 4484 | 0.0254 | 21.163 | 20.480 | 2.560 | 48.436 |
| F2 | 96 | 9796 | 0.0522 | 46.235 | 20.480 | 2.560 | 78.522 |
| lms_eq | 16 | 441 | 0.0039 | 2.081 | 0 | 2.560 | 5.058 |
| lms_eq | 21 | 681 | 0.0051 | 3.214 | 0 | 2.560 | 6.417 |
| lms_eq | 32 | 1385 | 0.0087 | 6.537 | 0 | 2.560 | 10.404 |
| lms_eq | 48 | 2841 | 0.0162 | 13.409 | 0 | 2.560 | 18.651 |
| lms_eq | 64 | 4809 | 0.0262 | 22.697 | 0 | 2.560 | 29.797 |
| lms_eq | 96 | 10281 | 0.0539 | 48.524 | 0 | 2.560 | 60.789 |
| lasso | 16 | 1056 | 0.0566 | 4.984 | 81.920 | 81.920 | 169.821 |
| lasso | 21 | 1486 | 0.0588 | 7.014 | 81.920 | 81.920 | 172.256 |
| lasso | 32 | 2608 | 0.0646 | 12.309 | 81.920 | 81.920 | 178.611 |
| lasso | 48 | 4672 | 0.0750 | 22.051 | 81.920 | 81.920 | 190.301 |
| lasso | 64 | 7248 | 0.0881 | 34.209 | 81.920 | 81.920 | 204.891 |
| lasso | 96 | 13936 | 0.1218 | 65.775 | 81.920 | 81.920 | 242.770 |
| heat1d | 16 | 664 | 0.0291 | 3.134 | 40.960 | 40.960 | 85.681 |
| heat1d | 21 | 974 | 0.0307 | 4.597 | 40.960 | 40.960 | 87.436 |
| heat1d | 32 | 1832 | 0.0351 | 8.647 | 40.960 | 40.960 | 92.296 |
| heat1d | 48 | 3512 | 0.0436 | 16.576 | 40.960 | 40.960 | 101.811 |
| heat1d | 64 | 5704 | 0.0548 | 26.922 | 40.960 | 40.960 | 114.226 |
| heat1d | 96 | 11624 | 0.0847 | 54.863 | 40.960 | 40.960 | 147.755 |

### Table C - trim sweep at the primary width n = 21

| Task | k | N_OTA | Trim area (mm^2) | Trim P (uW) | E trim (pJ) | E total (pJ) | sigma_res (%) | Cal time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 | 0 | 571 | 0 | 0 | 0 | 26.274 | 11.600 | 5.710 |
| F2 | 2 | 571 | 0.0038 | 0.471 | 0.050 | 26.324 | 5.052 | 5.710 |
| F2 | 3 | 571 | 0.0049 | 0.489 | 0.051 | 26.325 | 2.526 | 5.710 |
| F2 | 4 | 571 | 0.0073 | 0.525 | 0.055 | 26.329 | 1.263 | 5.710 |
| F2 | 5 | 571 | 0.0118 | 0.598 | 0.063 | 26.337 | 0.631 | 5.710 |
| F2 | 6 | 571 | 0.0210 | 0.745 | 0.078 | 26.352 | 0.316 | 5.710 |
| lms_eq | 0 | 681 | 0 | 0 | 0 | 6.417 | 11.600 | 6.810 |
| lms_eq | 2 | 681 | 0.0045 | 0.561 | 0.059 | 6.476 | 5.052 | 6.810 |
| lms_eq | 3 | 681 | 0.0059 | 0.583 | 0.061 | 6.478 | 2.526 | 6.810 |
| lms_eq | 4 | 681 | 0.0086 | 0.627 | 0.066 | 6.483 | 1.263 | 6.810 |
| lms_eq | 5 | 681 | 0.0141 | 0.714 | 0.075 | 6.492 | 0.631 | 6.810 |
| lms_eq | 6 | 681 | 0.0251 | 0.888 | 0.094 | 6.511 | 0.316 | 6.810 |
| lasso | 0 | 1486 | 0 | 0 | 0 | 172.256 | 11.600 | 14.860 |
| lasso | 2 | 1486 | 0.0098 | 1.224 | 0.129 | 172.385 | 5.052 | 14.860 |
| lasso | 3 | 1486 | 0.0129 | 1.272 | 0.134 | 172.390 | 2.526 | 14.860 |
| lasso | 4 | 1486 | 0.0189 | 1.367 | 0.144 | 172.400 | 1.263 | 14.860 |
| lasso | 5 | 1486 | 0.0308 | 1.557 | 0.164 | 172.420 | 0.631 | 14.860 |
| lasso | 6 | 1486 | 0.0547 | 1.938 | 0.204 | 172.460 | 0.316 | 14.860 |
| heat1d | 0 | 974 | 0 | 0 | 0 | 87.436 | 11.600 | 9.740 |
| heat1d | 2 | 974 | 0.0064 | 0.803 | 0.085 | 87.521 | 5.052 | 9.740 |
| heat1d | 3 | 974 | 0.0084 | 0.834 | 0.088 | 87.524 | 2.526 | 9.740 |
| heat1d | 4 | 974 | 0.0124 | 0.896 | 0.094 | 87.531 | 1.263 | 9.740 |
| heat1d | 5 | 974 | 0.0202 | 1.021 | 0.108 | 87.544 | 0.631 | 9.740 |
| heat1d | 6 | 974 | 0.0358 | 1.270 | 0.134 | 87.570 | 0.316 | 9.740 |
