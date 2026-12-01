#!/usr/bin/env python3
"""Converter-inclusive and trim-inclusive first-order energy/area model for the CMOS monDEQ.

This module extends the first-order power/mismatch/speed budget in
``runs/power/power_budget.py`` with the three pieces that budget omits:

* **Converter energy** -- the input DAC, the output ADC, and the digital
  alternatives (a digital monDEQ with an explicit solver-iteration count, and a
  feed-forward MLP), so that analog and digital can be compared *end to end at
  equal accuracy*.
* **Trim cost** -- area, static power, calibration time and stored bits for a
  per-OTA ``k``-bit trim DAC.  This is the cost side of the "width beats
  precision" comparison; the benefit side (residual mismatch after trimming) is
  taken from ``docs/icml_mondeq/why_mismatch_hurts.md`` section 8.
* **A margin-linked settling law** -- ``t_settle = k_settle * tau / mu_tilde``
  with ``mu_tilde = margin / MARGIN_REF``, so the settling time (and therefore
  the energy per inference) responds to the monotonicity margin that Theorem 2
  turns into tracking bandwidth.

Standard library only (numpy is *allowed* but not required).  The file is both
an importable module and a CLI:

    python runs/power/energy_model.py             # writes runs/power/energy_model.json
    python runs/power/energy_model.py --markdown  # prints the markdown tables

Every constant is a named, documented entry of ``ASSUMPTIONS`` carrying a
rationale plus a citation placeholder.  All numbers are first-order estimates
for a 22 nm (GF22FDX) implementation; they are **not** foundry sign-off.

Deliberate non-import: this module does *not* ``import power_budget``.  That
script has no ``if __name__ == "__main__"`` guard, so importing it would
re-execute the whole budget and rewrite ``runs/power/power_budget.json``.  The
Spectre gm/Id and sigma tables are mirrored below instead, and
``runs/power/test_energy_model.py`` cross-checks the mirror against the
committed ``power_budget.json``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/power/energy_model.json"

# =============================================================================
# Named, documented model parameters.
# Every entry becomes ASSUMPTIONS[name] = {value, units, note, source}.
# =============================================================================

ASSUMPTIONS: dict[str, dict] = {}


def _param(name, value, units, note, source):
    """Register a named model parameter and return its value."""
    ASSUMPTIONS[name] = {
        "value": value,
        "units": units,
        "note": note,
        "source": source,
    }
    return value


# --- supply / OTA-C core -----------------------------------------------------
VDD_V = _param(
    "VDD_V", 0.8, "V",
    "Supply voltage for the OTA-C array, converters and trim DACs.",
    "GF22FDX RVT/TT, 27 C, 0.8 V operating point used by the Spectre MC study "
    "(spice_mc/, docs/icml_mondeq/mismatch_realism.md); identical to "
    "runs/power/power_budget.py.",
)
C_OTA = _param(
    "C_OTA", 2.0, "current-consuming branches per OTA",
    "Each OTA is counted as two current-consuming branches (tail + load path).",
    "Mirrors runs/power/power_budget.py (C_OTA = 2.0).",
)
BIAS_OVERHEAD_FRACTION = _param(
    "BIAS_OVERHEAD_FRACTION", 0.20, "fraction of OTA-array power",
    "Static power spent generating the bias currents (current mirrors, bandgaps, "
    "reference buffers).",
    "Mirrors runs/power/power_budget.py (OVERHEAD = 0.20).",
)
KBT_J_300K = _param(
    "KBT_J_300K", 1.380649e-23 * 300.0, "J",
    "kT at 300 K, used for the kT/C noise floor remark only.",
    "CODATA exact SI values; same constant as runs/power/power_budget.py.",
)

# --- operating point ---------------------------------------------------------
DEFAULT_I_TAIL_A = _param(
    "DEFAULT_I_TAIL_A", 28e-9, "A",
    "Default OTA tail current: the weak-inversion Spectre reference bias "
    "(28 nA, gm/Id 33.9 V^-1, sigma(I)/mu 11.9%).",
    "docs/icml_mondeq/why_mismatch_hurts.md section 6 and "
    "docs/icml_mondeq/mismatch_realism.md; same point as spice_mc/inv_sweep.scs.",
)
DEFAULT_C_LOAD_F = _param(
    "DEFAULT_C_LOAD_F", 50e-15, "F",
    "Default node capacitance per state node (50 fF; the 200 fF case of the "
    "power budget scales energy by 4).",
    "runs/power/power_budget.py CAPS / docs/icml_mondeq/power_budget.md.",
)

# --- margin-linked settling law ----------------------------------------------
MARGIN_DEFAULT = _param(
    "MARGIN_DEFAULT", 0.25, "dimensionless certificate margin m",
    "Default monotonicity margin.  At m = 0.25 the certificate survives on "
    "20/20 dies at sigma_gm = 11.6 % with 10.8 mean raw RMSE; 0.35 was worse.",
    "PROGRESS.md 'Design decision' section; runs/mm_sigma/mc/s0.116_m0.25.json.",
)
MARGIN_REF = _param(
    "MARGIN_REF", 0.25, "dimensionless",
    "Reference margin used to normalize mu_tilde = margin / MARGIN_REF.  At the "
    "reference margin the settling time is k_settle * tau.",
    "Chosen equal to MARGIN_DEFAULT (the recommended operating point).",
)
K_SETTLE = _param(
    "K_SETTLE", 2.0, "dimensionless",
    "Default settling multiple.  Calibrated so that the model reproduces the "
    "25*tau settling proxy of runs/power/power_budget.py at the historical "
    "margin-0.02 reference point (k_settle / mu_tilde = 2.0 / 0.08 = 25), and "
    "gives 2*tau at the recommended margin 0.25.",
    "Calibration to runs/power/power_budget.py (settling_tau_multiple = 25) and "
    "docs/icml_mondeq/power_budget.md.",
)

# --- mismatch / trim ---------------------------------------------------------
SIGMA_SIGNOFF = _param(
    "SIGMA_SIGNOFF", 0.116, "fraction (sigma_gm)",
    "Sign-off per-OTA gm mismatch for the interdigitated multi-finger weak-"
    "inversion tail (10.5-11.6 %; 11.6 % used here).",
    "PROGRESS.md 'Design decision' section (Spectre, 200 mismatch runs/case); "
    "docs/icml_mondeq/mismatch_realism.md.",
)
TRIM_RANGE_FRACTION = _param(
    "TRIM_RANGE_FRACTION", 0.35, "fraction of nominal gain",
    "Trim DAC range R = +-35 % around nominal, i.e. about 3 sigma of the 11.6 % "
    "sign-off mismatch.",
    "docs/icml_mondeq/why_mismatch_hurts.md section 8.",
)
TRIM_UNIT_CELL_AREA_UM2 = _param(
    "TRIM_UNIT_CELL_AREA_UM2", 0.5, "um^2",
    "Area of one binary-weighted trim-DAC unit cell (two minimum-width 22 nm "
    "devices + switch).",
    "PLACEHOLDER: first-order 22 nm area assumption; to be replaced by a "
    "GF22FDX layout measurement.",
)
TRIM_UNIT_CURRENT_A = _param(
    "TRIM_UNIT_CURRENT_A", 10e-12, "A",
    "Current steered by one trim-DAC unit cell.  Chosen so the full-scale trim "
    "range (sum of cells) stays near 1 % of the OTA saturation current and does "
    "not load the signal path.",
    "PLACEHOLDER: first-order weak-inversion trim bias assumption.",
)
TRIM_BIAS_CURRENT_PER_OTA_A = _param(
    "TRIM_BIAS_CURRENT_PER_OTA_A", 1e-9, "A",
    "Bias-generator current drawn per trimmed OTA (shared current mirror plus "
    "local buffer).",
    "PLACEHOLDER: first-order 22 nm bias-tree assumption.",
)
TRIM_LOGIC_AREA_UM2 = _param(
    "TRIM_LOGIC_AREA_UM2", 5.0, "um^2 per OTA",
    "Per-OTA trim overhead: shift register, decoder and static (non-volatile) "
    "code storage cell.",
    "PLACEHOLDER: first-order 22 nm logic area assumption.",
)
TRIM_STORAGE_AREA_PER_BIT_UM2 = _param(
    "TRIM_STORAGE_AREA_PER_BIT_UM2", 0.05, "um^2 per bit",
    "Area of one stored trim bit (non-volatile or antifuse).",
    "PLACEHOLDER: first-order 22 nm storage area assumption.",
)
TRIM_CAL_TIME_PER_OTA_S = _param(
    "TRIM_CAL_TIME_PER_OTA_S", 10e-6, "s per OTA",
    "Test-time gm measurement + code write per OTA (assumes parallel test "
    "structures, so a trimmed array is calibrated in n_ota * 10 us).",
    "PLACEHOLDER: first-order tester-time assumption; requires a per-OTA test "
    "mode (see docs/icml_mondeq/calibration_ladder.md, L4 caveat).",
)

# --- converters --------------------------------------------------------------
WALDEN_FOM_ADC_FJ = _param(
    "WALDEN_FOM_ADC_FJ", 10.0, "fJ per conversion step",
    "Walden figure of merit used for the output ADC: E_conv = FoM * 2^N.  "
    "Conservative end of the 1-10 fJ/conv-step range quoted for MS/s SAR ADCs.",
    "Murmann, 'ADC Survey' (IEEE JSSC 2020) - to be checked against the survey "
    "table for the chosen SAR architecture and rate.",
)
WALDEN_FOM_DAC_FJ = _param(
    "WALDEN_FOM_DAC_FJ", 20.0, "fJ per conversion step",
    "Walden figure of merit for the input DAC.  Slightly worse than the ADC "
    "because current-steering DACs are usually less efficient than SAR ADCs.",
    "Murmann, 'ADC Survey' (IEEE JSSC 2020) - DAC section, to be checked.",
)
ADC_AREA_UM2_PER_CHANNEL = _param(
    "ADC_AREA_UM2_PER_CHANNEL", 1500.0, "um^2 per channel",
    "Area of one 8-bit SAR ADC (mostly digital) in 22 nm.",
    "PLACEHOLDER: first-order 22 nm area assumption.",
)
DAC_AREA_UM2_PER_CHANNEL = _param(
    "DAC_AREA_UM2_PER_CHANNEL", 200.0, "um^2 per channel",
    "Area of one 8-bit current-steering DAC plus driver in 22 nm.",
    "PLACEHOLDER: first-order 22 nm area assumption.",
)

# --- analog area -------------------------------------------------------------
OTA_AREA_UM2 = _param(
    "OTA_AREA_UM2", 5.0, "um^2 per OTA",
    "Area of one complete OTA (input pair, PMOS load, tail mirror and its bias "
    "share) in 22 nm.",
    "PLACEHOLDER: first-order 22 nm area assumption.",
)
CAP_AREA_UM2_PER_FF = _param(
    "CAP_AREA_UM2_PER_FF", 0.2, "um^2 per fF",
    "Accumulator/MIM capacitance density (5 fF/um^2).",
    "PLACEHOLDER: first-order 22 nm density assumption.",
)

# --- digital baseline --------------------------------------------------------
H45_32B_FP_MAC_PJ = _param(
    "H45_32B_FP_MAC_PJ", 4.6, "pJ",
    "Horowitz ISSCC 2014 energy table: 32-bit floating-point MAC at 45 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
H45_8B_MAC_PJ = _param(
    "H45_8B_MAC_PJ", 0.2, "pJ",
    "Horowitz ISSCC 2014 energy table: 8-bit MAC at 45 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
H32_8B_MAC_PJ = _param(
    "H32_8B_MAC_PJ", 0.13, "pJ",
    "Horowitz ISSCC 2014 energy table: 8-bit MAC at 32 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
H15_8B_MAC_PJ = _param(
    "H15_8B_MAC_PJ", 0.03, "pJ",
    "Horowitz ISSCC 2014 energy table: 8-bit MAC at 15 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
H32_32B_FP_MAC_PJ = _param(
    "H32_32B_FP_MAC_PJ", 3.7, "pJ",
    "Horowitz ISSCC 2014 energy table: 32-bit floating-point MAC at 32 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
H15_32B_FP_MAC_PJ = _param(
    "H15_32B_FP_MAC_PJ", 0.9, "pJ",
    "Horowitz ISSCC 2014 energy table: 32-bit floating-point MAC at 15 nm.",
    "Horowitz, ISSCC 2014, 'Energy table for 45 nm and beyond'.",
)
NODE_NM_TARGET = _param(
    "NODE_NM_TARGET", 22.0, "nm",
    "Target technology node (GF22FDX).  Horowitz anchors are log-linearly "
    "interpolated between the 32 nm and 15 nm rows to this node.",
    "GF22FDX is the project PDK (docs/icml_mondeq/mismatch_realism.md).",
)
MEM_ACCESS_PJ_32B = _param(
    "MEM_ACCESS_PJ_32B", 6.0, "pJ per 32-bit word access",
    "SRAM word access energy at 22 nm (scaled from Horowitz's 32 kB SRAM "
    "figure).",
    "PLACEHOLDER: Horowitz ISSCC 2014 memory-hierarchy table, scaled to 22 nm; "
    "to be checked.",
)

# =============================================================================
# Spectre gm/Id and sigma tables (mirrored from runs/power/power_budget.py).
# =============================================================================

# (tail current A, gm/Id in 1/V, sigma(I)/mu fraction)
SPECTRE_PTS = [
    (28e-9, 33.9, 0.119),
    (280e-9, 30.4, 0.120),
    (2.8e-6, 19.1, 0.069),
    (14e-6, 11.0, 0.037),
]
SIGMA_VT_EQUIV_V = 3.5e-3
SIGMA_FLOOR = 0.002


def interp_log(x, col):
    """Piecewise log-log interpolation over SPECTRE_PTS, held flat outside."""
    if x <= SPECTRE_PTS[0][0]:
        return SPECTRE_PTS[0][col]
    if x >= SPECTRE_PTS[-1][0]:
        return SPECTRE_PTS[-1][col]
    for left, right in zip(SPECTRE_PTS, SPECTRE_PTS[1:]):
        a, b = left[0], right[0]
        if a <= x <= b:
            va, vb = left[col], right[col]
            f = math.log(x / a) / math.log(b / a)
            return va + (vb - va) * f
    raise ValueError("unreachable")


def gm_id(tail_current_a):
    """gm/Id in 1/V at the given OTA tail current."""
    return interp_log(tail_current_a, 1)


def sigma_gm(tail_current_a):
    """First-order sigma(gm)/gm estimate at the given tail current."""
    return SIGMA_VT_EQUIV_V * gm_id(tail_current_a) + SIGMA_FLOOR


# =============================================================================
# Core building blocks.
# =============================================================================


def ota_groups(n, d, n_out):
    """OTA count per functional group.

    W: n^2 crossbar entries (diagonal included), U: n*d input transconductors,
    leak: n, readout: n_out*n, skip: d (the d -> n_out skip path is counted as
    d OTA-equivalents, matching the ``skip`` group of runs/power/power_budget.py;
    for n_out = 1 the two conventions agree).
    """
    return {"W": n * n, "U": n * d, "leak": n, "readout": n_out * n, "skip": d}


def ota_array(n, d, n_out, i_tail, c_load, *, margin=MARGIN_DEFAULT,
              k_settle=None, vdd=VDD_V, c_ota=C_OTA,
              bias_overhead=BIAS_OVERHEAD_FRACTION, duty_cycle=1.0,
              bias_up_factor=0.0):
    """First-order OTA-C array: count, static power, tau, settle time, energy.

    Parameters
    ----------
    n, d, n_out : int
        State width, input dimension, output dimension.
    i_tail : float
        OTA tail current (A) per device.
    c_load : float
        Node capacitance (F).
    margin : float
        Monotonicity certificate margin ``m`` (dimensionless).
    k_settle : float or None
        Settling multiple.  ``t_settle = k_settle * tau / mu_tilde`` with
        ``mu_tilde = margin / MARGIN_REF``.  ``None`` -> ``K_SETTLE``.
    duty_cycle : float
        Fraction (0, 1] of the wall-clock inference period during which the
        array is powered.  ``< 1`` biases the array off in the remainder, which
        lengthens the period but not the energy; it also switches on the
        bias-re-establishment term.
    bias_up_factor : float
        Extra energy multiplier applied to the bias-generator energy (one bias
        ramp-up per inference when duty cycling).

    Returns a dict with counts, powers, tau, settle time, energies.
    """
    if k_settle is None:
        k_settle = K_SETTLE
    if margin <= 0:
        raise ValueError("margin must be > 0")
    if not (0 < duty_cycle <= 1):
        raise ValueError("duty_cycle must be in (0, 1]")

    groups = ota_groups(n, d, n_out)
    n_ota = sum(groups.values())

    gmi = gm_id(i_tail)
    gm = i_tail * gmi
    tau = c_load / gm

    # Margin-linked settling law: the certificate margin sets the restoring
    # rate, mu_tilde/ tau, so the settling time constant is tau / mu_tilde and
    # the settling time is k_settle times that.
    mu_tilde = margin / MARGIN_REF
    tau_cert = tau / mu_tilde
    t_settle = k_settle * tau_cert
    kappa_cert = 1.0 / tau_cert

    p_ota = vdd * c_ota * i_tail * n_ota
    p_bias = p_ota * bias_overhead
    p_total = p_ota + p_bias

    e_settle = p_ota * t_settle
    e_bias = p_bias * t_settle * (1.0 + bias_up_factor)

    t_period = t_settle / duty_cycle
    return {
        "n": n,
        "d": d,
        "n_out": n_out,
        "ota_groups": groups,
        "n_ota": n_ota,
        "tail_current_A": i_tail,
        "gm_over_Id_V_inv": gmi,
        "sigma_gm_fraction": sigma_gm(i_tail),
        "gm_S": gm,
        "capacitance_F": c_load,
        "tau_s": tau,
        "margin": margin,
        "mu_tilde": mu_tilde,
        "k_settle": k_settle,
        "settling_multiple_of_tau": t_settle / tau,
        "tau_cert_s": tau_cert,
        "kappa_cert_rad_per_s": kappa_cert,
        "t_settle_s": t_settle,
        "p_ota_W": p_ota,
        "p_bias_W": p_bias,
        "p_total_W": p_total,
        "e_settle_J": e_settle,
        "e_bias_J": e_bias,
        "duty_cycle": duty_cycle,
        "bias_up_factor": bias_up_factor,
        "t_period_s": t_period,
        "throughput_per_s": 1.0 / t_period,
    }


def trim_cost(n_ota, bits, *, vdd=VDD_V, sigma_signoff=SIGMA_SIGNOFF,
              trim_range=TRIM_RANGE_FRACTION,
              unit_cell_area=TRIM_UNIT_CELL_AREA_UM2,
              unit_current=TRIM_UNIT_CURRENT_A,
              bias_current=TRIM_BIAS_CURRENT_PER_OTA_A,
              logic_area=TRIM_LOGIC_AREA_UM2,
              storage_area_per_bit=TRIM_STORAGE_AREA_PER_BIT_UM2,
              cal_time_per_ota=TRIM_CAL_TIME_PER_OTA_S):
    """Per-OTA k-bit trim DAC: area, static power, calibration time, bits.

    Model (first order, documented in docs/icml_mondeq/energy_model.md):

    * Binary-weighted current DAC: a k-bit code needs ``2**k - 1`` unit cells
      (MSB weight 1 down to LSB weight 1/2**(k-1)).
    * Area = cells * unit cell area + per-OTA logic + stored bits * storage
      area per bit.
    * Static power = VDD * (cells * unit current + per-OTA bias current).
    * Calibration time = n_ota * time per OTA measurement/code write.
    * Bits stored = n_ota * k.
    * Residual mismatch after trimming (benefit side, from
      docs/icml_mondeq/why_mismatch_hurts.md section 8):
      ``sigma_res = (2 R / 2**k) / sqrt(12)`` with ``R = 3 sigma``.
      For ``bits == 0`` there is no trim and the residual is the sign-off
      mismatch itself.

    ``n_ota`` may also be a *number of trimmed coefficients* rather than OTAs:
    ``trim_cost(26, k)`` gives the readout-only per-die trim of the
    n + 1 + d = 26 coefficients discussed in
    docs/icml_mondeq/calibration_ladder.md.
    """
    if bits < 0:
        raise ValueError("bits must be >= 0")
    cells_per_ota = 0 if bits == 0 else (2 ** bits - 1)
    n_cells = n_ota * cells_per_ota

    area_dac = n_cells * unit_cell_area
    area_logic = n_ota * logic_area if bits > 0 else 0.0
    bits_stored = n_ota * bits
    area_storage = bits_stored * storage_area_per_bit
    area_total = area_dac + area_logic + area_storage

    # No trim instantiated at k = 0: no cells, no per-OTA bias, no logic.
    p_trim = 0.0 if bits == 0 else vdd * (n_cells * unit_current + n_ota * bias_current)
    t_cal = n_ota * cal_time_per_ota

    if bits == 0:
        step = 2.0 * trim_range
        sigma_res = sigma_signoff
    else:
        step = 2.0 * trim_range / (2 ** bits)
        sigma_res = step / math.sqrt(12.0)

    return {
        "bits": bits,
        "n_controls": n_ota,
        "cells_per_control": cells_per_ota,
        "n_cells": n_cells,
        "area_dac_um2": area_dac,
        "area_logic_um2": area_logic,
        "area_storage_um2": area_storage,
        "area_total_um2": area_total,
        "p_trim_W": p_trim,
        "p_trim_per_control_W": (p_trim / n_ota) if n_ota else 0.0,
        "t_calibration_s": t_cal,
        "bits_stored": bits_stored,
        "trim_range_fraction": trim_range,
        "trim_step_fraction": step,
        "residual_sigma_fraction": sigma_res,
        "residual_sigma_percent": 100.0 * sigma_res,
    }


SCHREIER_FOM_TYPICAL_DB = _param(
    "SCHREIER_FOM_TYPICAL_DB", 175.0, "dB",
    "Schreier figure of merit often quoted for MS/s SAR ADCs.  NOTE: this is a "
    "different convention from Walden's fJ/conv-step: FoM_S = SNDR_dB + "
    "6.02*N + 1.76 needs the *measured* SNDR, so it cannot be converted to a "
    "power without the survey row (Murmann, ADC Survey).",
    "Schreier & Hollis, IEEE JSSC 2003; Murmann, 'ADC Survey' (IEEE JSSC 2020) "
    "- the source to check.",
)


def schreier_quantization_limited_bits(fom_s_db=SCHREIER_FOM_TYPICAL_DB):
    """Nominal resolution whose *quantization-limited* Schreier FoM equals ``fom_s_db``.

    Under Schreier's convention ``FoM_S = SNDR + 6.02*N + 1.76`` and the
    quantization-limited SNR of an N-bit converter is ``6.02*N + 1.76`` dB, so
    a quantization-limited converter has ``FoM_S = 12.04*N + 3.52`` dB.  This
    helper inverts that relation and is used in the documentation to make the
    "170-180 dB" range quoted in the literature explicit.

    Real converters are noise-limited, so their FoM_S is lower than this
    quantization-limited value at the same nominal resolution; the exact
    number for a specific part must be read from the survey.
    """
    return (fom_s_db - 3.52) / 12.04


def _walden_energy(bits, count, fom_fj, vdd=VDD_V, f_s=1e6, kind="converter"):
    """Energy of ``count`` conversions at ``bits`` resolution.

    Walden figure of merit (energy per conversion step):
    ``FoM = P / (2**N * f_s)`` [J], hence ``E_conv = FoM * 2**N`` and
    ``P = E_conv * f_s``.

    The equivalent Schreier figure of merit for the same operating point is
    ``FoM_S = SNDR_dB + 6.02*N + 1.76`` (Schreier & Hollis, IEEE JSSC 2003);
    it needs the measured SNDR, so we report the quantization-limited value
    ``SNDR = 6.02*N + 1.76`` as a reference and flag the convention.
    """
    if bits < 1:
        raise ValueError("bits must be >= 1")
    e_conv = fom_fj * 1e-15 * (2 ** bits)
    energy = count * e_conv
    sndr_ql = 6.02 * bits + 1.76
    return {
        "kind": kind,
        "bits": bits,
        "channels": count,
        "fom_walden_fJ_per_conv_step": fom_fj,
        "energy_per_conversion_J": e_conv,
        "energy_J": energy,
        "sample_rate_hz": f_s,
        "power_W": energy * f_s,
        "schreier_fom_dB_quantization_limited": sndr_ql + 6.02 * bits + 1.76,
        "note": ("Walden FoM convention: E_conv = FoM * 2^N.  Schreier dB FoM "
                 "requires the measured SNDR and is quoted for reference only "
                 "(Murmann ADC survey is the source to check)."),
    }


def dac_energy(bits, n_inputs, *, analog_in=False, fom_fj=WALDEN_FOM_DAC_FJ,
               vdd=VDD_V, f_s=1e6):
    """Input-DAC energy per inference.

    With ``analog_in=True`` the input is already an analog quantity (the
    streaming-equalizer case: an analog sample stream enters the chip), so no
    input DAC is needed and the energy is exactly zero.
    """
    if analog_in:
        return {
            "kind": "input_dac",
            "bits": bits,
            "channels": n_inputs,
            "analog_in": True,
            "fom_walden_fJ_per_conv_step": 0.0,
            "energy_per_conversion_J": 0.0,
            "energy_J": 0.0,
            "power_W": 0.0,
            "sample_rate_hz": f_s,
            "note": "analog input: no input DAC instantiated.",
        }
    out = _walden_energy(bits, n_inputs, fom_fj, vdd=vdd, f_s=f_s, kind="input_dac")
    out["analog_in"] = False
    return out


def adc_energy(bits, n_outputs, *, fom_fj=WALDEN_FOM_ADC_FJ, vdd=VDD_V, f_s=1e6):
    """Output-ADC energy per inference (``n_outputs`` conversions)."""
    out = _walden_energy(bits, n_outputs, fom_fj, vdd=vdd, f_s=f_s, kind="output_adc")
    return out


# --- digital baselines --------------------------------------------------------


def _mac_energy_pj(bits=8, node_nm=NODE_NM_TARGET):
    """Per-MAC energy at ``node_nm``, log-linearly scaled from Horowitz.

    Horowitz (ISSCC 2014) reports an 8-bit MAC at 45/32/15 nm of
    0.2 / 0.13 / 0.03 pJ.  We interpolate in log(node) between the 32 nm and
    15 nm rows to the target node (22 nm), which gives ~0.062 pJ per 8-bit MAC.
    Operand-width scaling is linear up to 8 bits and super-linear (bits**1.3)
    above 8 bits, reflecting the multiplier array.
    """
    x = (math.log(node_nm) - math.log(15.0)) / (math.log(32.0) - math.log(15.0))
    e8 = H32_8B_MAC_PJ * (H15_8B_MAC_PJ / H32_8B_MAC_PJ) ** x
    if bits <= 8:
        return e8 * (bits / 8.0)
    return e8 * (bits / 8.0) ** 1.3


def _mem_energy_pj(bits=32, node_nm=NODE_NM_TARGET):
    """SRAM word access energy, scaled linearly in word width.

    ``MEM_ACCESS_PJ_32B`` is already the quoted 22 nm value, so no further node
    correction is applied here.
    """
    del node_nm
    return MEM_ACCESS_PJ_32B * (bits / 32.0)


def digital_mondeq_energy(n, d, n_out, iters, bits=8, *, weight_reuse=1,
                           node_nm=NODE_NM_TARGET):
    """Energy of a *digital* monDEQ that solves the same equilibrium.

    ``iters`` is the actual solver iteration count (pass the value measured by
    the digital solver; the repo reports 7-9 for safeguarded Newton and ~15-17
    for Anderson-DR on the evaluation set, see
    docs/icml_mondeq/spike_results.md section 4).

    Model:

    * MACs per iteration = n^2 (W) + n*d (U) + n*n_out (readout) + d*n_out
      (skip);
    * one memory word fetch per weight per iteration, amortized by
      ``weight_reuse`` (batch size) -- the naive implementation (``weight_reuse
      = 1``) is the pessimistic bound reported by default;
    * activation traffic = iters * (n + d + n_out) words.
    """
    if iters < 0:
        raise ValueError("iters must be >= 0")
    weights = n * n + n * d + n * n_out + d * n_out
    macs_per_iter = weights
    macs = iters * macs_per_iter
    e_mac = _mac_energy_pj(bits, node_nm)
    e_mem_word = _mem_energy_pj(32, node_nm)

    # Weights live in SRAM and are streamed once per batch of `weight_reuse`
    # inferences, so the per-inference fetch count is weights / weight_reuse.
    weight_fetches = math.ceil(weights / max(1, weight_reuse))
    act_fetches = iters * (n + d + n_out)

    e_mac_J = macs * e_mac * 1e-12
    e_mem_J = (weight_fetches + act_fetches) * e_mem_word * 1e-12
    return {
        "kind": "digital_mondeq",
        "n": n,
        "d": d,
        "n_out": n_out,
        "iters": iters,
        "bits": bits,
        "weights": weights,
        "macs": macs,
        "weight_reuse": weight_reuse,
        "weight_word_fetches": weight_fetches,
        "activation_word_fetches": act_fetches,
        "e_mac_pJ": e_mac,
        "e_mem_word_pJ": e_mem_word,
        "e_mac_J": e_mac_J,
        "e_memory_J": e_mem_J,
        "energy_J": e_mac_J + e_mem_J,
    }


def mlp_energy(layer_sizes, bits=8, *, node_nm=NODE_NM_TARGET):
    """Energy of a feed-forward MLP with the given layer sizes.

    MACs = sum_i L_i * L_{i+1}; one weight word fetch per weight per inference;
    activation traffic = sum_i L_i.
    """
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes needs at least two entries")
    macs = 0
    weights = 0
    for a, b in zip(layer_sizes[:-1], layer_sizes[1:]):
        macs += a * b
        weights += a * b
    acts = sum(layer_sizes)
    e_mac = _mac_energy_pj(bits, node_nm)
    e_mem_word = _mem_energy_pj(32, node_nm)
    e_mac_J = macs * e_mac * 1e-12
    e_mem_J = (weights + acts) * e_mem_word * 1e-12
    return {
        "kind": "digital_mlp",
        "layer_sizes": list(layer_sizes),
        "bits": bits,
        "macs": macs,
        "weights": weights,
        "e_mac_pJ": e_mac,
        "e_mem_word_pJ": e_mem_word,
        "e_mac_J": e_mac_J,
        "e_memory_J": e_mem_J,
        "energy_J": e_mac_J + e_mem_J,
    }


# =============================================================================
# End-to-end energy / area.
# =============================================================================


def end_to_end(n, d, n_out, *, i_tail=DEFAULT_I_TAIL_A, c_load=DEFAULT_C_LOAD_F,
               margin=MARGIN_DEFAULT, trim_bits=0, analog_in=False,
               output_digital=True, input_bits=8, output_bits=8,
               digital_iters=None, mlp_layers=None, sample_period_s=None,
               duty_cycle=1.0, bias_up_factor=0.0, k_settle=None,
               weight_reuse=1):
    """End-to-end energy and area breakdown for one inference.

    Returns
    -------
    dict with

    ``energy_J``
        ``analog_settle`` (OTA array static power x inference period),
        ``bias_overhead`` (bias generation), ``input_dac``, ``output_adc``,
        ``trim``, ``digital`` (0 unless a digital baseline is requested) and
        ``total``.
    ``area_um2``
        ``ota_array``, ``capacitors``, ``trim``, ``dac``, ``adc``, ``total``.

    ``sample_period_s`` overrides the inference period (default: the settling
    time, i.e. reset-and-settle).  For the streaming benchmarks the circuit
    never resets, so the period is the sample period and the analog energy is
    the continuous static power times that period.
    """
    arr = ota_array(n, d, n_out, i_tail, c_load, margin=margin,
                    k_settle=k_settle, duty_cycle=duty_cycle,
                    bias_up_factor=bias_up_factor)

    period = arr["t_settle_s"] if sample_period_s is None else float(sample_period_s)

    e_analog = arr["p_ota_W"] * period
    e_bias = arr["p_bias_W"] * period * (1.0 + bias_up_factor)

    trim = trim_cost(arr["n_ota"], trim_bits)
    e_trim = trim["p_trim_W"] * period

    dac = dac_energy(input_bits, d, analog_in=analog_in)
    e_dac = dac["energy_J"]

    if output_digital:
        adc = adc_energy(output_bits, n_out)
    else:
        adc = {"kind": "output_adc", "bits": output_bits, "channels": 0,
               "energy_J": 0.0, "power_W": 0.0,
               "note": "analog output: no output ADC instantiated."}
    e_adc = adc["energy_J"]

    digital = 0.0
    digital_detail = None
    if digital_iters is not None:
        digital_detail = digital_mondeq_energy(n, d, n_out, digital_iters,
                                               bits=input_bits,
                                               weight_reuse=weight_reuse)
        digital = digital_detail["energy_J"]
    mlp_detail = None
    if mlp_layers is not None:
        mlp_detail = mlp_energy(mlp_layers, bits=input_bits)
        digital += mlp_detail["energy_J"]

    total = e_analog + e_bias + e_dac + e_adc + e_trim + digital

    # --- area ---------------------------------------------------------------
    area_ota = arr["n_ota"] * OTA_AREA_UM2
    area_caps = n * (c_load * 1e15) * CAP_AREA_UM2_PER_FF
    area_trim = trim["area_total_um2"]
    area_dac = 0.0 if analog_in else d * DAC_AREA_UM2_PER_CHANNEL
    area_adc = (n_out * ADC_AREA_UM2_PER_CHANNEL) if output_digital else 0.0
    area_total = area_ota + area_caps + area_trim + area_dac + area_adc

    return {
        "n": n,
        "d": d,
        "n_out": n_out,
        "i_tail_A": i_tail,
        "c_load_F": c_load,
        "margin": margin,
        "trim_bits": trim_bits,
        "analog_in": analog_in,
        "output_digital": output_digital,
        "input_bits": input_bits,
        "output_bits": output_bits,
        "period_s": period,
        "energy_J": {
            "analog_settle": e_analog,
            "bias_overhead": e_bias,
            "input_dac": e_dac,
            "output_adc": e_adc,
            "trim": e_trim,
            "digital": digital,
            "total": total,
        },
        "area_um2": {
            "ota_array": area_ota,
            "capacitors": area_caps,
            "trim": area_trim,
            "dac": area_dac,
            "adc": area_adc,
            "total": area_total,
        },
        "array": arr,
        "trim": trim,
        "dac": dac,
        "adc": adc,
        "digital_mondeq": digital_detail,
        "digital_mlp": mlp_detail,
    }


# =============================================================================
# CLI: the sweep table used by the paper.
# =============================================================================

TASKS = {
    "F2": {
        "n": 21, "d": 4, "n_out": 1, "analog_in": False,
        "note": "Friedman2 (primary, measured). d = 4 inputs, scalar readout.",
    },
    "lms_eq": {
        "n": 21, "d": 9, "n_out": 1, "analog_in": True,
        "note": ("Streaming LMS/Wiener equalizer, version (b): analog sample "
                 "stream in, equalized symbol only out. d = 9 is a placeholder "
                 "(filter order TBD)."),
    },
    "lasso": {
        "n": 21, "d": 16, "n_out": 32, "analog_in": False,
        "note": ("Streaming LASSO / sparse coding: 16 measurements in, 32 "
                 "coefficients out. Widths are placeholders."),
    },
    "heat1d": {
        "n": 21, "d": 8, "n_out": 16, "analog_in": False,
        "note": ("1D steady-state nonlinear heat equation: 8 boundary/"
                 "forcing inputs, 16-field readout. Widths are placeholders."),
    },
}

N_LIST = [16, 21, 32, 48, 64, 96]
TRIM_LIST = [0, 2, 3, 4, 5, 6]


def sweep_rows(tasks=None, n_list=None, trim_list=None, **kwargs):
    """Evaluate the (task, n, trim bits) grid and return flat rows."""
    tasks = TASKS if tasks is None else tasks
    n_list = N_LIST if n_list is None else n_list
    trim_list = TRIM_LIST if trim_list is None else trim_list
    rows = []
    for name, t in tasks.items():
        for n in n_list:
            for k in trim_list:
                r = end_to_end(n, t["d"], t["n_out"], trim_bits=k,
                               analog_in=t.get("analog_in", False), **kwargs)
                e = r["energy_J"]
                rows.append({
                    "task": name,
                    "n": n,
                    "d": t["d"],
                    "n_out": t["n_out"],
                    "analog_in": t.get("analog_in", False),
                    "trim_bits": k,
                    "n_ota": r["array"]["n_ota"],
                    "residual_sigma_percent": r["trim"]["residual_sigma_percent"],
                    "area_um2": r["area_um2"]["total"],
                    "area_trim_um2": r["area_um2"]["trim"],
                    "p_trim_W": r["trim"]["p_trim_W"],
                    "e_analog_pJ": e["analog_settle"] * 1e12,
                    "e_bias_pJ": e["bias_overhead"] * 1e12,
                    "e_dac_pJ": e["input_dac"] * 1e12,
                    "e_adc_pJ": e["output_adc"] * 1e12,
                    "e_trim_pJ": e["trim"] * 1e12,
                    "e_total_pJ": e["total"] * 1e12,
                    "t_settle_ns": r["array"]["t_settle_s"] * 1e9,
                    "trim_bits_stored": r["trim"]["bits_stored"],
                    "trim_cal_time_s": r["trim"]["t_calibration_s"],
                })
    return rows


def _fmt(x, digits=3):
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return f"{x:.{digits}e}"
    return f"{x:.{digits}f}"


def markdown_tables(rows, tasks=None):
    """Build the markdown tables used by docs/icml_mondeq/energy_model.md."""
    tasks = TASKS if tasks is None else tasks
    out = []

    out.append("### Table A - full sweep (all tasks, widths, trim bits)\n")
    out.append("| Task | n | d | n_out | k | N_OTA | Area (mm^2) | E analog (pJ) "
               "| E bias (pJ) | E DAC (pJ) | E ADC (pJ) | E trim (pJ) "
               "| E total (pJ) | sigma_res (%) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append(
            "| {task} | {n} | {d} | {n_out} | {trim_bits} | {n_ota} | {area} | "
            "{ea} | {eb} | {ed} | {eadc} | {et} | {etot} | {sig} |".format(
                task=r["task"], n=r["n"], d=r["d"], n_out=r["n_out"],
                trim_bits=r["trim_bits"], n_ota=r["n_ota"],
                area=_fmt(r["area_um2"] * 1e-6, 4),
                ea=_fmt(r["e_analog_pJ"], 3), eb=_fmt(r["e_bias_pJ"], 3),
                ed=_fmt(r["e_dac_pJ"], 3), eadc=_fmt(r["e_adc_pJ"], 3),
                et=_fmt(r["e_trim_pJ"], 3), etot=_fmt(r["e_total_pJ"], 3),
                sig=_fmt(r["residual_sigma_percent"], 3)))

    out.append("\n### Table B - untrimmed (k = 0), width sweep\n")
    out.append("| Task | n | N_OTA | Area (mm^2) | E analog (pJ) | E DAC (pJ) "
               "| E ADC (pJ) | E total (pJ) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["trim_bits"] != 0:
            continue
        out.append(
            "| {task} | {n} | {n_ota} | {area} | {ea} | {ed} | {eadc} | {etot} |".format(
                task=r["task"], n=r["n"], n_ota=r["n_ota"],
                area=_fmt(r["area_um2"] * 1e-6, 4),
                ea=_fmt(r["e_analog_pJ"], 3), ed=_fmt(r["e_dac_pJ"], 3),
                eadc=_fmt(r["e_adc_pJ"], 3), etot=_fmt(r["e_total_pJ"], 3)))

    out.append("\n### Table C - trim sweep at the primary width n = 21\n")
    out.append("| Task | k | N_OTA | Trim area (mm^2) | Trim P (uW) | "
               "E trim (pJ) | E total (pJ) | sigma_res (%) | Cal time (ms) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["n"] != 21:
            continue
        out.append(
            "| {task} | {k} | {n_ota} | {ta} | {tp} | {et} | {etot} | {sig} "
            "| {cal} |".format(
                task=r["task"], k=r["trim_bits"], n_ota=r["n_ota"],
                ta=_fmt(r["area_trim_um2"] * 1e-6, 4),
                tp=_fmt(r["p_trim_W"] * 1e6, 3), et=_fmt(r["e_trim_pJ"], 3),
                etot=_fmt(r["e_total_pJ"], 3),
                sig=_fmt(r["residual_sigma_percent"], 3),
                cal=_fmt(r["trim_cal_time_s"] * 1e3, 3)))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT), help="output JSON path")
    ap.add_argument("--markdown", action="store_true",
                    help="print the markdown tables to stdout")
    ap.add_argument("--i-tail", type=float, default=DEFAULT_I_TAIL_A,
                    help="OTA tail current (A)")
    ap.add_argument("--c-load", type=float, default=DEFAULT_C_LOAD_F,
                    help="node capacitance (F)")
    ap.add_argument("--margin", type=float, default=MARGIN_DEFAULT,
                    help="certificate margin m")
    ap.add_argument("--n-list", default=",".join(str(x) for x in N_LIST))
    ap.add_argument("--trim-list", default=",".join(str(x) for x in TRIM_LIST))
    ap.add_argument("--input-bits", type=int, default=8)
    ap.add_argument("--output-bits", type=int, default=8)
    ap.add_argument("--digital-iters", type=int, default=None,
                    help="digital monDEQ solver iteration count for the baseline")
    args = ap.parse_args(argv)

    n_list = [int(x) for x in args.n_list.split(",") if x.strip()]
    trim_list = [int(x) for x in args.trim_list.split(",") if x.strip()]

    rows = sweep_rows(n_list=n_list, trim_list=trim_list,
                      i_tail=args.i_tail, c_load=args.c_load,
                      margin=args.margin, input_bits=args.input_bits,
                      output_bits=args.output_bits,
                      digital_iters=args.digital_iters)

    md = markdown_tables(rows)
    payload = {
        "description": ("Converter-inclusive and trim-inclusive first-order "
                        "energy/area model for the CMOS monDEQ."),
        "generator": "runs/power/energy_model.py",
        "operating_point": {
            "i_tail_A": args.i_tail,
            "c_load_F": args.c_load,
            "margin": args.margin,
            "input_bits": args.input_bits,
            "output_bits": args.output_bits,
            "digital_iters": args.digital_iters,
        },
        "assumptions": ASSUMPTIONS,
        "tasks": TASKS,
        "sweep": rows,
        "markdown": md,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    if args.markdown:
        print(md)
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
