"""Tests for the equilibrium benchmarks (lms_eq, lasso/lasso_dyn, heat1d).

Run from the repo root: python -m pytest bench/test_equilibrium_benchmarks.py -q
"""
import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench import datasets, streaming_equalizer as se, lasso as la, heat1d as h  # noqa: E402

MANIFEST = json.loads((datasets.DATA_DIR / "manifest.json").read_text())["datasets"]


@pytest.fixture(scope="module")
def built_lms():
    return se.build()


@pytest.fixture(scope="module")
def built_lasso():
    return la.build()


@pytest.fixture(scope="module")
def built_heat():
    return h.build()


# --- determinism: regenerate == stored hash ---------------------------------

def _check_hashes(name, arrays):
    stored = MANIFEST[name]["array_sha256"]
    got = datasets.array_hashes(arrays)
    for k in stored:
        assert got[k] == stored[k], f"{name}:{k} hash mismatch"


def test_lms_determinism(built_lms):
    _check_hashes("lms_eq", built_lms[0])


def test_lasso_determinism(built_lasso):
    _check_hashes("lasso", built_lasso[0])


def test_heat_determinism(built_heat):
    _check_hashes("heat1d", built_heat[0])


def test_stored_npz_matches_manifest():
    for name in ("lms_eq", "lasso", "heat1d"):
        path = datasets.DATA_DIR / f"{name}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == MANIFEST[name]["sha256_file"]


# --- shapes ------------------------------------------------------------------

def test_loader_contract_and_shapes():
    d = datasets.load("lms_eq")
    assert d["X_train"].shape == (16000, 9) and d["X_val"].shape == (4000, 9) and d["X_test"].shape == (8000, 9)
    assert d["y_train"].shape == (16000,)
    d = datasets.load("lasso")
    assert d["X_train"].shape == (16000, 16) and d["y_train"].shape == (16000, 32)
    assert d["X_val"].shape == (4000, 16) and d["X_test"].shape == (8000, 16)
    d = datasets.load("heat1d")
    assert d["X_train"].shape == (8000, 8) and d["y_train"].shape == (8000, 16)
    assert d["X_val"].shape == (2000, 8) and d["X_test"].shape == (4000, 8)
    assert d["X_test_ood"].shape == (4000, 8) and d["y_test_ood"].shape == (4000, 16)
    for name in ("lms_eq", "lasso", "heat1d"):
        assert all(torch.isfinite(v).all() for k, v in datasets.load(name).items() if torch.is_tensor(v))


def test_rmse_raw_roundtrip():
    d = datasets.load("heat1d")
    st = d["stats"]
    assert abs(float(datasets.rmse_raw(d["y_test"], d["y_test"], st))) == 0.0


def test_legacy_datasets_still_load():
    for name in ("friedman1", "friedman2", "smooth2d"):
        d = datasets.load(name)
        assert d["X_train"].shape[0] == 20000 and "stats" in d


# --- LASSO KKT ----------------------------------------------------------------

def test_lasso_kkt_on_samples(built_lasso):
    arrays, _ = built_lasso
    A = la.dictionary()
    X = arrays["X_test"][:5].astype(np.float64)
    Z = la.lasso_exact(X, A).numpy()
    assert la.kkt_residual(Z, X, A) < 1e-6


def test_lasso_ista_fista_converge(built_lasso):
    A = la.dictionary()
    X = np.random.default_rng(0).standard_normal((16, 16)) * 0.5
    z_star = la.lasso_exact(X, A).numpy()
    e5 = np.abs(la.fista(X, A, K=5).numpy() - z_star).max()
    e100 = np.abs(la.fista(X, A, K=100).numpy() - z_star).max()
    assert e100 < e5


# --- heat residual ------------------------------------------------------------

def test_heat_residual_small(built_heat):
    arrays, _ = built_heat
    for x in arrays["X_test"][:10]:
        _, r = h.solve_point(x.astype(float))
        assert r < 1e-10


def test_heat_ood_residual_small():
    rng = np.random.default_rng(7)
    for _ in range(3):
        x = h.sample_inputs(1, rng, *h.AMP_OOD)[0]
        _, r = h.solve_point(x)
        assert r < 1e-10


def test_heat_conditioning_recorded(built_heat):
    _, meta = built_heat
    assert meta["conditioning"]["ood_test"]["median"] > 0
    assert np.isfinite(meta["conditioning"]["ood_test"]["max"])


# --- Wiener baseline ----------------------------------------------------------

def test_wiener_beats_unequalized(built_lms):
    _, meta = built_lms
    b = meta["baselines"]
    assert b["wiener"]["test"]["ser"] < b["unequalized"]["test_ser"]
    assert b["wiener"]["test"]["mse"] < 1.0


def test_wiener_beats_lms(built_lms):
    _, meta = built_lms
    b = meta["baselines"]
    assert b["wiener"]["test"]["mse"] <= b["lms"]["test"]["mse"] * 1.05


# --- stream functions ---------------------------------------------------------

def test_make_stream_shapes_and_smooth():
    s = se.make_stream(T=30.0, oversample=8, seed=3)
    N = len(s["t"])
    assert s["r"].shape == (N,) and s["x"].shape == (N, 9) and s["target"].shape == (N,)
    assert np.all(np.isfinite(s["r"])) and np.all(np.isfinite(s["x"]))
    assert np.max(np.abs(np.diff(s["r"]))) / s["dt"] < 1e3  # bounded finite differences
    assert set(np.unique(s["target"][s["t"] > 10])) <= {-1.0, 1.0}


def test_make_dynamic_stream_runs_and_smooth():
    d = la.make_dynamic_stream(T=20.0, dt=0.05, seed=4, drift_rate=0.05)
    assert d["x"].shape == (400, 16) and d["z_star"].shape == (400, 32)
    assert np.all(np.isfinite(d["z_star"]))
    dz = np.diff(d["z_star"], axis=0) / 0.05
    assert np.max(np.abs(dz)) < 10.0


def test_make_dynamic_stream_kkt_sample():
    d = la.make_dynamic_stream(T=4.0, dt=0.05, seed=9)
    A = la.dictionary()
    assert la.kkt_residual(d["z_star"][:4], d["x"][:4], A) < 1e-6
