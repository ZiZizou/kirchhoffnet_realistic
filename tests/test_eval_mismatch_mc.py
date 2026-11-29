"""Monte-Carlo device-mismatch evaluation: the frozen-die semantics (WP6).

Fast tests on the toy network of ``tests/golden/make_golden.py``; the heavy
checkpoint path of ``scripts/eval_mismatch_mc.py`` is exercised by the MC runs
themselves (see ``.agent_scratch/wp6/results.md``).

What is checked here
--------------------
* with ``sigma = 0`` every die equals the nominal model *exactly* (bit-identical
  output), while a real sigma does move the chip - so the check is not vacuous;
* two dies with different seeds get different draws, the same seed reproduces
  its draw bit for bit;
* inside one die the draw is constant across batches (the frozen-die semantics
  a physical chip has), and without the freeze the model resamples per batch.
"""

import json
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, os.path.join(HERE, "golden"), os.path.join(REPO, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_golden as mg                                   # noqa: E402
import eval_mismatch_mc as mc                              # noqa: E402
from cell_library import make_cell_library                 # noqa: E402
from hw import HWConfig                                    # noqa: E402
from hw.constraints import (                               # noqa: E402
    HWConstraints,
    MISMATCH_DEFAULT,
    MISMATCH_KEYS,
)
from topology import build_net_from_config                 # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hw_of(**kwargs) -> HWConfig:
    return HWConfig(constraints=HWConstraints(**kwargs))


def build_toy(hw=None):
    """The toy net of ``make_golden`` (2 stages, 8 hidden nodes, 6 steps/stage)."""
    spec = dict(mg.TOY_NET)
    cfg = mg._build_cfg(spec)
    with mg.f64():
        mg.seed_all(int(spec["seed"]))
        cl = {k: v for k, v in spec["cell_lib"].items() if k != "name"}
        cell_lib = make_cell_library(spec["cell_lib"]["name"], **cl, hw=hw)
        kw = dict(spec["build"])
        kw["boundary_fan_out"] = mg._int_keys(kw["boundary_fan_out"])
        net = build_net_from_config(cfg, cell_lib=cell_lib, hw=hw, **kw)
    return net.double().eval()


def toy_input():
    return mg.make_inputs(dict(mg.TOY_NET))


def forward(net, x):
    with torch.no_grad():
        return mg.model_forward(net, x).detach().clone()


def toy_evaluator(net, x, y_ref):
    """A toy 'failure rule': how much the chip moved w.r.t. the nominal output.

    ``score`` is the mean absolute deviation from the nominal output (a
    continuous quantity, so two dies cannot coincide by accident) and
    ``failure_rate`` the fraction of output entries that moved at all.
    """
    def fn():
        y = forward(net, x)
        d = (y - y_ref).abs()
        return {"failure_rate": float((d > 0).to(torch.float64).mean()),
                "score": float(d.mean())}
    return fn


# ---------------------------------------------------------------------------
# sigma resolution
# ---------------------------------------------------------------------------
def test_resolve_sigma_scales_the_documented_defaults():
    s1 = mc.resolve_sigma(1.0)
    assert s1 == {"isat": 0.05, "g": 0.10, "a": 0.01, "b": 0.01, "theta": 0.1}
    s2 = mc.resolve_sigma(2.0)
    assert s2["isat"] == pytest.approx(0.10) and s2["g"] == pytest.approx(0.20)
    assert s2["theta"] == pytest.approx(0.20)
    assert set(s2) == set(MISMATCH_KEYS)


def test_resolve_sigma_reads_an_explicit_json_and_rejects_unknown_keys():
    s = mc.resolve_sigma(sigma_json=json.dumps({"isat": 0.03}))
    assert s["isat"] == pytest.approx(0.03)
    assert s["g"] == 0.0 and s["theta"] == 0.0          # missing keys are off
    with pytest.raises(ValueError):
        mc.resolve_sigma(sigma_json=json.dumps({"nope": 0.1}))


# ---------------------------------------------------------------------------
# 1) sigma = 0: every die equals the nominal model exactly
# ---------------------------------------------------------------------------
def test_sigma_zero_makes_every_die_equal_the_nominal_exactly():
    hw_zero = hw_of(hw_mismatch_sigma={k: 0.0 for k in MISMATCH_KEYS}, hw_mismatch_eval=True)
    hw_nom = hw_of(hw_mismatch_eval=True)                 # no mismatch at all
    hw_mm = hw_of(hw_mismatch_sigma=dict(MISMATCH_DEFAULT), hw_mismatch_eval=True)

    net_zero = build_toy(hw_zero)
    net_nom = build_toy(hw_nom)
    net_mm = build_toy(hw_mm)
    x = toy_input()
    y_nom = forward(net_nom, x)

    # the zero-sigma net is the nominal net, bit for bit
    torch.testing.assert_close(forward(net_zero, x), y_nom, rtol=0, atol=0)
    assert mc.find_mismatch(net_zero) is None           # no state at all (all sigmas 0)

    per_die = mc.mc_evaluate(mc.find_mismatch(net_zero), toy_evaluator(net_zero, x, y_nom),
                             dies=3, seed0=0)
    assert len(per_die) == 3
    for rec in per_die:
        assert rec["score"] == 0.0                      # exactly the nominal chip
        assert rec["failure_rate"] == 0.0
    assert [r["seed"] for r in per_die] == [0, 1, 2]

    # ... and the machinery is not vacuous: a real sigma does move the chip
    per_die_mm = mc.mc_evaluate(mc.find_mismatch(net_mm), toy_evaluator(net_mm, x, y_nom),
                                dies=3, seed0=0)
    assert all(r["score"] > 0.0 for r in per_die_mm)
    assert len({round(r["score"], 12) for r in per_die_mm}) > 1


# ---------------------------------------------------------------------------
# 2) the draws: different seeds differ, the same seed reproduces
# ---------------------------------------------------------------------------
def test_different_die_seeds_draw_differently_and_a_seed_reproduces():
    net = build_toy(hw_of(hw_mismatch_sigma=dict(MISMATCH_DEFAULT), hw_mismatch_eval=True))
    mm = mc.find_mismatch(net)
    assert mm is not None

    def draw(seed):
        with mc.FrozenDie(mm, seed):
            return mm.get("core", "isat", 8, training=False)

    d11, d12, d11b = draw(11), draw(12), draw(11)
    assert not torch.equal(d11, d12)                    # different seeds -> different draws
    assert torch.equal(d11, d11b)                       # the same seed -> the same draw
    assert d11.numel() == 8


def test_mc_loop_is_reproducible_and_seed_dependent():
    net = build_toy(hw_of(hw_mismatch_sigma=dict(MISMATCH_DEFAULT), hw_mismatch_eval=True))
    mm = mc.find_mismatch(net)
    x = toy_input()
    y_nom = forward(build_toy(hw_of(hw_mismatch_eval=True)), x)
    fn = toy_evaluator(net, x, y_nom)

    a = [r["score"] for r in mc.mc_evaluate(mm, fn, dies=2, seed0=0)]
    b = [r["score"] for r in mc.mc_evaluate(mm, fn, dies=2, seed0=0)]
    c = [r["score"] for r in mc.mc_evaluate(mm, fn, dies=2, seed0=100)]
    assert a == b                                         # reproducible
    assert a != c                                         # a different seed -> a different die


# ---------------------------------------------------------------------------
# 3) the frozen-die semantics: one draw for the whole die
# ---------------------------------------------------------------------------
def test_the_draw_is_constant_across_batches_inside_a_die():
    net = build_toy(hw_of(hw_mismatch_sigma=dict(MISMATCH_DEFAULT), hw_mismatch_eval=True))
    mm = mc.find_mismatch(net)
    x = toy_input()

    with mc.FrozenDie(mm, 7):
        y1 = forward(net, x)
        f1 = mm.get("core", "isat", 8, training=False)
        mm.new_batch()                                   # a no-op while the die is frozen
        f2 = mm.get("core", "isat", 8, training=False)
        y2 = forward(net, x)
    assert torch.equal(f1, f2)                           # same draw
    assert torch.equal(y1, y2)                           # same chip response

    # without the freeze the model resamples the mismatch at every batch
    mm.reseed(7)
    mm.new_batch()
    g1 = mm.get("core", "isat", 8, training=False)
    mm.new_batch()
    g2 = mm.get("core", "isat", 8, training=False)
    assert not torch.equal(g1, g2)


def test_the_freeze_is_undone_when_the_die_ends():
    net = build_toy(hw_of(hw_mismatch_sigma=dict(MISMATCH_DEFAULT), hw_mismatch_eval=True))
    mm = mc.find_mismatch(net)
    saved = mm.new_batch
    with mc.FrozenDie(mm, 3):
        assert mm.new_batch is not saved
    assert mm.new_batch == saved                         # the instance is restored


# ---------------------------------------------------------------------------
# the statistics helper
# ---------------------------------------------------------------------------
def test_mc_stats_reports_mean_std_percentiles_and_the_ci():
    rates = [0.10, 0.12, 0.14, 0.16, 0.18]
    st = mc.mc_stats(rates, nominal=0.09)
    assert st["n"] == 5
    assert st["mean"] == pytest.approx(0.14)
    assert st["std"] == pytest.approx(0.031622776601683793)
    assert st["p50"] == pytest.approx(0.14)
    assert st["p90"] == pytest.approx(0.172)
    assert st["p95"] == pytest.approx(0.176)
    assert st["max"] == pytest.approx(0.18)
    assert st["ci95_lo"] < st["mean"] < st["ci95_hi"]
    assert st["mean_delta_vs_nominal"] == pytest.approx(0.05)
    assert st["frac_dies_worse_than_nominal"] == pytest.approx(1.0)
