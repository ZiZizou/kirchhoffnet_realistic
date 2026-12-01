"""Sparse-coding / LASSO benchmarks: static ``lasso`` and time-varying ``lasso_dyn``.

Dictionary A in R^{16x32}: i.i.d. Gaussian entries (seed 0), columns normalised to
unit norm. Ground-truth codes have 3 or 4 nonzeros (uniform), amplitudes U(0.5,1.5)
with random sign. Measurements x = A z_true + N(0, 0.02^2 I).

Regression target: exact LASSO solution z_lambda(x) = argmin 0.5||Az-x||^2 + lambda||z||_1
with lambda = 0.1, computed in float64 by FISTA (5000 iterations from z=0). Each
split is KKT-checked by build(). Inputs are stored raw (16-dim). Targets (32-dim) are
normalised with one global scalar mean/std from the training split, so
datasets.rmse_raw applies unchanged.

Splits: 16k train / 4k val / 8k test. Test seed 2027.
"""
from pathlib import Path
import numpy as np
import torch

try:
    from bench.datasets import write_frozen
except ImportError:  # executed from inside bench/
    from datasets import write_frozen

NAME = "lasso"
M_MEAS = 16
K_ATOMS = 32
S_RANGE = (3, 4)
LAM = 0.1
NOISE_STD = 0.02
DICT_SEED = 0
EXACT_ITERS = 5000
N_TRAIN, N_VAL, N_TEST = 16000, 4000, 8000
SEEDS = {"train": 3001, "val": 3002, "test": 2027}
BASELINE_KS = (5, 10, 20, 50, 100)


def dictionary():
    rng = np.random.default_rng(DICT_SEED)
    A = rng.standard_normal((M_MEAS, K_ATOMS))
    return A / np.linalg.norm(A, axis=0, keepdims=True)


def _soft(v, t):
    return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


def _lip(A):
    return float(torch.linalg.matrix_norm(A, ord=2) ** 2)


def ista(x, A, lam=LAM, K=100):
    """Batched ISTA from z=0 with step 1/L, L = ||A||_2^2. x is (B, M); returns (B, K_ATOMS) float64."""
    x = torch.as_tensor(x, dtype=torch.float64)
    A = torch.as_tensor(A, dtype=torch.float64)
    step = 1.0 / _lip(A)
    z = torch.zeros(x.shape[0], A.shape[1], dtype=torch.float64)
    for _ in range(K):
        grad = (z @ A.T - x) @ A
        z = _soft(z - step * grad, step * lam)
    return z


def fista(x, A, lam=LAM, K=100):
    """Batched FISTA (Beck & Teboulle) from z=0, same step as ista()."""
    x = torch.as_tensor(x, dtype=torch.float64)
    A = torch.as_tensor(A, dtype=torch.float64)
    step = 1.0 / _lip(A)
    z = torch.zeros(x.shape[0], A.shape[1], dtype=torch.float64)
    y = z.clone()
    t = 1.0
    for _ in range(K):
        grad = (y @ A.T - x) @ A
        z_new = _soft(y - step * grad, step * lam)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = z_new + ((t - 1.0) / t_new) * (z_new - z)
        z, t = z_new, t_new
    return z


def lasso_exact(x, A, lam=LAM, iters=EXACT_ITERS):
    return fista(x, A, lam, iters)


def kkt_residual(z, x, A, lam=LAM, zero_tol=1e-10):
    """Max KKT violation of 0.5||Az-x||^2 + lam||z||_1 over a batch.

    Active coords (|z|>zero_tol): |g + lam*sign(z)|. Zero coords: max(|g|-lam, 0).
    g = A^T (A z - x). Returns a float.
    """
    z = torch.as_tensor(z, dtype=torch.float64)
    x = torch.as_tensor(x, dtype=torch.float64)
    A = torch.as_tensor(A, dtype=torch.float64)
    g = (z @ A.T - x) @ A
    active = z.abs() > zero_tol
    res_active = (g + lam * torch.sign(z)).abs()
    res_zero = torch.clamp(g.abs() - lam, min=0.0)
    return float(torch.where(active, res_active, res_zero).max())


def sample_codes(n, rng):
    nnz = rng.integers(S_RANGE[0], S_RANGE[1] + 1, size=n)
    scores = rng.random((n, K_ATOMS))
    rank = np.argsort(np.argsort(scores, axis=1), axis=1)
    mask = rank < nnz[:, None]
    amp = rng.uniform(0.5, 1.5, size=(n, K_ATOMS)) * rng.choice([-1.0, 1.0], size=(n, K_ATOMS))
    return np.where(mask, amp, 0.0)


def generate_split(n, seed, A=None):
    """Return float64 (X, Z_lambda, Z_true) for n samples."""
    A = dictionary() if A is None else A
    rng = np.random.default_rng(seed)
    Z_true = sample_codes(n, rng)
    X = Z_true @ A.T + NOISE_STD * rng.standard_normal((n, M_MEAS))
    Z = lasso_exact(X, A).numpy()
    return X, Z, Z_true


def make_dynamic_stream(T, dt, seed, drift_rate=0.05, A=None):
    """Time-varying LASSO stream with smooth code dynamics.

    Three fixed atoms p, q, r (seeded). Atoms p and q rotate: z_p = env*cos(theta),
    z_q = env*sin(theta), theta = 2*pi*drift_rate*t. Atom r fades in and out.
    env = 1 + 0.2 sin(pi*drift_rate*t + phase). Measurements x(t) = A z(t) + noise.
    Returns dict: t (N,), x (N,16), z_star (N,32) exact LASSO codes per sample, z_true (N,32).
    """
    A = dictionary() if A is None else A
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    t = np.arange(n) * dt
    p, q, r = rng.choice(K_ATOMS, size=3, replace=False)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    theta = 2.0 * np.pi * drift_rate * t
    env = 1.0 + 0.2 * np.sin(np.pi * drift_rate * t + phase)
    fade = 0.8 * (0.5 + 0.5 * np.cos(2.0 * np.pi * 0.5 * drift_rate * t + phase))
    Z = np.zeros((n, K_ATOMS))
    Z[:, p] = env * np.cos(theta)
    Z[:, q] = env * np.sin(theta)
    Z[:, r] = fade
    X = Z @ A.T + NOISE_STD * rng.standard_normal((n, M_MEAS))
    Z_star = lasso_exact(X, A).numpy()
    return {"t": t, "x": X, "z_star": Z_star, "z_true": Z}


def mutual_coherence(A):
    G = np.abs(A.T @ A)
    np.fill_diagonal(G, 0.0)
    return float(G.max())


def build():
    A = dictionary()
    raw = {k: generate_split(n, SEEDS[k], A) for k, n in
           (("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST))}
    X_tr, Z_tr, _ = raw["train"]
    y_mean = float(Z_tr.mean())
    y_std = float(Z_tr.std())
    norm = lambda Z: (Z - y_mean) / y_std

    kkt = {k: kkt_residual(raw[k][1], raw[k][0], A) for k in raw}
    if max(kkt.values()) >= 1e-6:
        raise RuntimeError(f"KKT residual too large: {kkt}")

    X_te, Z_te, _ = raw["test"]
    base = {}
    for K in BASELINE_KS:
        zi = ista(X_te, A, LAM, K).numpy()
        zf = fista(X_te, A, LAM, K).numpy()
        base[f"ista_K{K}"] = {
            "test_rmse_raw": float(np.sqrt(np.mean((zi - Z_te) ** 2))),
            "test_rmse_norm": float(np.sqrt(np.mean((zi - Z_te) ** 2)) / y_std),
        }
        base[f"fista_K{K}"] = {
            "test_rmse_raw": float(np.sqrt(np.mean((zf - Z_te) ** 2))),
            "test_rmse_norm": float(np.sqrt(np.mean((zf - Z_te) ** 2)) / y_std),
        }

    arrays = {
        "X_train": X_tr, "y_train": norm(Z_tr),
        "X_val": raw["val"][0], "y_val": norm(raw["val"][1]),
        "X_test": X_te, "y_test": norm(Z_te),
        "A": A,
        "y_mean": np.array([y_mean]), "y_std": np.array([y_std]),
        "input_min": X_tr.min(axis=0), "input_range": np.maximum(np.ptp(X_tr, axis=0), 1e-8),
    }
    meta = {
        "description": "Sparse-coding LASSO regression: x=Az+noise -> exact LASSO code z_lambda(x).",
        "params": {
            "M": M_MEAS, "K": K_ATOMS, "nnz": list(S_RANGE), "lambda": LAM,
            "noise_std": NOISE_STD, "dictionary_seed": DICT_SEED, "exact_fista_iters": EXACT_ITERS,
            "seeds": SEEDS, "split_sizes": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
            "dictionary_mutual_coherence": mutual_coherence(A),
        },
        "stats": {
            "y_mean": y_mean, "y_std": y_std,
            "input_min": arrays["input_min"].tolist(), "input_range": arrays["input_range"].tolist(),
        },
        "kkt_max_residual": kkt,
        "baselines": base,
    }
    return arrays, meta


def freeze():
    arrays, meta = build()
    return write_frozen(NAME, arrays, meta)


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        entry = freeze()
        print(json.dumps({"kkt": entry["kkt_max_residual"], "baselines": entry["baselines"]}, indent=2))
    else:
        _, meta = build()
        print(json.dumps(meta["baselines"], indent=2))
