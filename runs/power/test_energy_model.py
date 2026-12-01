"""Sanity tests for the converter-inclusive / trim-inclusive energy model.

Run with:  /home/annaik/miniconda3/bin/python -m pytest runs/power/test_energy_model.py -q
"""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402

ROOT = em.ROOT
POWER_BUDGET_JSON = ROOT / "runs/power/power_budget.json"


# ----------------------------------------------------------------------------
# Consistency with the first-order power budget (runs/power/power_budget.py)
# ----------------------------------------------------------------------------

def test_ota_count_matches_power_budget_json():
    """The OTA-count mapping must agree with the committed power budget."""
    data = json.loads(POWER_BUDGET_JSON.read_text())
    f2 = data["tasks"]["F2"]
    groups = em.ota_groups(21, 4, 1)
    assert groups == {"W": 441, "U": 84, "leak": 21, "readout": 21, "skip": 4}
    assert sum(groups.values()) == f2["N_OTA"] == 571


def test_gm_id_and_sigma_mirror_matches_power_budget_json():
    """The mirrored Spectre gm/Id table must reproduce power_budget.json."""
    data = json.loads(POWER_BUDGET_JSON.read_text())
    caps = data["tasks"]["F2"]["caps"]
    for cap in ("2000uW", "200uW", "20uW"):
        row = caps[cap]["50fF"]
        i = row["tail_current_A"]
        assert em.gm_id(i) == pytest.approx(row["gm_over_Id_V_inv"], rel=1e-9)
        assert em.sigma_gm(i) == pytest.approx(row["sigma_gm_fraction"], rel=1e-9)


# ----------------------------------------------------------------------------
# ota_array
# ----------------------------------------------------------------------------

def test_ota_array_internal_consistency():
    arr = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F)
    assert arr["n_ota"] == 571
    # tau = C / g_m
    assert arr["tau_s"] == pytest.approx(em.DEFAULT_C_LOAD_F / arr["gm_S"])
    # gm = I_tail * gm/Id
    assert arr["gm_S"] == pytest.approx(em.DEFAULT_I_TAIL_A * arr["gm_over_Id_V_inv"])
    # margin-linked settling law
    assert arr["mu_tilde"] == pytest.approx(arr["margin"] / em.MARGIN_REF)
    assert arr["t_settle_s"] == pytest.approx(arr["k_settle"] * arr["tau_s"] / arr["mu_tilde"])
    assert arr["settling_multiple_of_tau"] == pytest.approx(arr["k_settle"] / arr["mu_tilde"])
    # static power and energy
    assert arr["p_ota_W"] == pytest.approx(em.VDD_V * em.C_OTA * em.DEFAULT_I_TAIL_A * 571)
    assert arr["p_bias_W"] == pytest.approx(arr["p_ota_W"] * em.BIAS_OVERHEAD_FRACTION)
    assert arr["e_settle_J"] == pytest.approx(arr["p_ota_W"] * arr["t_settle_s"])
    assert arr["e_bias_J"] == pytest.approx(arr["p_bias_W"] * arr["t_settle_s"])


def test_settling_multiple_is_an_argument():
    a = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F, k_settle=5.0)
    b = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F, k_settle=10.0)
    assert b["t_settle_s"] == pytest.approx(2.0 * a["t_settle_s"])


def test_settle_time_shrinks_with_margin():
    """Theorem 2 links margin to bandwidth: more margin -> faster settling."""
    lo = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F, margin=0.05)
    hi = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F, margin=0.35)
    assert hi["t_settle_s"] < lo["t_settle_s"]
    assert hi["kappa_cert_rad_per_s"] > lo["kappa_cert_rad_per_s"]


def test_calibration_point_reproduces_power_budget_settling_proxy():
    """At the historical margin 0.02 the model reproduces the 25*tau proxy."""
    arr = em.ota_array(21, 4, 1, em.DEFAULT_I_TAIL_A, em.DEFAULT_C_LOAD_F, margin=0.02)
    assert arr["settling_multiple_of_tau"] == pytest.approx(25.0, rel=1e-9)


# ----------------------------------------------------------------------------
# trim_cost
# ----------------------------------------------------------------------------

def test_trim_area_power_and_bits():
    t = em.trim_cost(571, 5)
    assert t["cells_per_control"] == 31          # 2**k - 1 unit cells
    assert t["n_cells"] == 571 * 31
    assert t["bits_stored"] == 571 * 5
    assert t["t_calibration_s"] == pytest.approx(571 * em.TRIM_CAL_TIME_PER_OTA_S)
    assert t["area_total_um2"] == pytest.approx(
        t["area_dac_um2"] + t["area_logic_um2"] + t["area_storage_um2"])
    assert t["p_trim_W"] == pytest.approx(em.VDD_V * (
        t["n_cells"] * em.TRIM_UNIT_CURRENT_A
        + 571 * em.TRIM_BIAS_CURRENT_PER_OTA_A))


def test_trim_residual_matches_documented_table():
    """docs/icml_mondeq/why_mismatch_hurts.md section 8: 4/5/6-bit -> 1.26/0.63/0.32 %."""
    assert em.trim_cost(571, 4)["residual_sigma_percent"] == pytest.approx(1.26, abs=0.01)
    assert em.trim_cost(571, 5)["residual_sigma_percent"] == pytest.approx(0.63, abs=0.01)
    assert em.trim_cost(571, 6)["residual_sigma_percent"] == pytest.approx(0.32, abs=0.01)
    assert em.trim_cost(571, 0)["residual_sigma_percent"] == pytest.approx(11.6, abs=0.01)


def test_trim_is_monotone_in_bits():
    prev_area = prev_power = prev_energy = -1.0
    prev_sigma = float("inf")
    for k in (0, 2, 3, 4, 5, 6):
        t = em.trim_cost(571, k)
        assert t["area_total_um2"] >= prev_area
        assert t["p_trim_W"] >= prev_power
        e_trim = t["p_trim_W"] * 1e-7
        assert e_trim >= prev_energy
        assert t["residual_sigma_fraction"] <= prev_sigma
        prev_area, prev_power, prev_energy = t["area_total_um2"], t["p_trim_W"], e_trim
        prev_sigma = t["residual_sigma_fraction"]


# ----------------------------------------------------------------------------
# converters
# ----------------------------------------------------------------------------

def test_analog_in_zeroes_dac_energy():
    z = em.dac_energy(8, 4, analog_in=True)
    assert z["energy_J"] == 0.0
    r = em.end_to_end(21, 9, 1, analog_in=True)
    assert r["energy_J"]["input_dac"] == 0.0
    r2 = em.end_to_end(21, 9, 1, analog_in=False)
    assert r2["energy_J"]["input_dac"] > 0.0


def test_converter_energy_follows_walden():
    d = em.dac_energy(8, 4)
    e_conv = em.WALDEN_FOM_DAC_FJ * 1e-15 * 2 ** 8
    assert d["energy_per_conversion_J"] == pytest.approx(e_conv)
    assert d["energy_J"] == pytest.approx(4 * e_conv)
    a = em.adc_energy(8, 32)
    assert a["energy_J"] == pytest.approx(32 * em.WALDEN_FOM_ADC_FJ * 1e-15 * 2 ** 8)


def test_converter_energy_monotone_in_bits_and_channels():
    prev = -1.0
    for bits in (4, 6, 8, 10, 12):
        e = em.adc_energy(bits, 1)["energy_J"]
        assert e > prev
        prev = e
    assert em.adc_energy(8, 32)["energy_J"] > em.adc_energy(8, 1)["energy_J"]


# ----------------------------------------------------------------------------
# end_to_end
# ----------------------------------------------------------------------------

def test_end_to_end_breakdown_sums_to_total():
    r = em.end_to_end(21, 4, 1, trim_bits=4)
    e = r["energy_J"]
    parts = e["analog_settle"] + e["bias_overhead"] + e["input_dac"] + \
        e["output_adc"] + e["trim"] + e["digital"]
    assert e["total"] == pytest.approx(parts)
    for key in ("analog_settle", "bias_overhead", "input_dac", "output_adc",
                "trim", "total"):
        assert key in e


def test_end_to_end_monotone_in_width():
    prev_e = prev_a = -1.0
    for n in (16, 21, 32, 48, 64, 96):
        r = em.end_to_end(n, 4, 1, trim_bits=4)
        assert r["energy_J"]["total"] > prev_e
        assert r["area_um2"]["total"] > prev_a
        assert r["array"]["n_ota"] > 0
        prev_e, prev_a = r["energy_J"]["total"], r["area_um2"]["total"]


def test_end_to_end_monotone_in_trim_bits():
    prev_e = prev_area = -1.0
    for k in (0, 2, 3, 4, 5, 6):
        r = em.end_to_end(21, 4, 1, trim_bits=k)
        assert r["energy_J"]["total"] > prev_e
        assert r["area_um2"]["total"] > prev_area
        prev_e, prev_a = r["energy_J"]["total"], r["area_um2"]["total"]


def test_units_are_joules_and_square_micrometres():
    r = em.end_to_end(21, 4, 1, trim_bits=5)
    e = r["energy_J"]["total"]
    assert 1e-14 < e < 1e-9          # joules: tens of pJ
    assert 1e-4 < e * 1e12 < 1e4     # ... which is 10-10000 pJ
    area = r["area_um2"]["total"]
    assert 1.0 < area < 1e6          # square micrometres
    assert r["area_um2"]["total"] == pytest.approx(
        sum(r["area_um2"][k] for k in
            ("ota_array", "capacitors", "trim", "dac", "adc")))


def test_duty_cycle_lengthens_period_not_energy():
    a = em.end_to_end(21, 4, 1, duty_cycle=1.0)
    b = em.end_to_end(21, 4, 1, duty_cycle=0.5)
    assert b["array"]["t_period_s"] == pytest.approx(2.0 * a["array"]["t_period_s"])
    assert b["energy_J"]["analog_settle"] == pytest.approx(a["energy_J"]["analog_settle"])


# ----------------------------------------------------------------------------
# digital baselines
# ----------------------------------------------------------------------------

def test_digital_mondeq_energy_scales_with_iterations():
    lo = em.digital_mondeq_energy(21, 4, 1, iters=4)
    hi = em.digital_mondeq_energy(21, 4, 1, iters=16)
    assert hi["macs"] == 4 * lo["macs"]
    assert hi["energy_J"] > lo["energy_J"]
    assert lo["macs"] == 4 * (21 * 21 + 21 * 4 + 21 * 1 + 4 * 1)


def test_mlp_energy_counts_macs():
    d = em.mlp_energy([4, 21, 1])
    assert d["macs"] == 4 * 21 + 21 * 1
    assert d["energy_J"] > 0.0


def test_digital_baseline_is_wired_into_end_to_end():
    r = em.end_to_end(21, 4, 1, digital_iters=8)
    assert r["energy_J"]["digital"] > 0.0
    assert r["energy_J"]["total"] == pytest.approx(
        r["energy_J"]["analog_settle"] + r["energy_J"]["bias_overhead"]
        + r["energy_J"]["input_dac"] + r["energy_J"]["output_adc"]
        + r["energy_J"]["trim"] + r["energy_J"]["digital"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
