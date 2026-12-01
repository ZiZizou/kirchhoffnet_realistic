"""1-D steady nonlinear heat equation benchmark (``heat1d``).

PDE on s in (0,1), Dirichlet u(0)=u(1)=0:
    -(kappa(s) u'(s))' + C_REACT * u(s)^3 = f(s)
kappa is positive, so the operator is monotone and the solution is unique.
Input x in R^8: kappa coefficients a in R^3 and forcing coefficients b in R^5 with
    log kappa(s) = sum_{m=1..3} a_m sin(m pi s),   f(s) = sum_{m=1..5} b_m sin(m pi s).
Target y in R^16: u at s_p = p/17, p = 1..16 (grid nodes 16p of a 272-cell grid).

Ground truth: second-order finite differences on 272 cells (h = 1/272, 271 interior
unknowns, >= 256 as required), kappa sampled at cell faces, damped Newton with a banded
(tridiagonal) solve. Residual of the discrete equation is checked against RES_TOL.
Note: the discrete solution has O(h^2) error relative to the continuum solution.

ID splits: a ~ U(-1,1), b ~ U(-4,4), 8k train / 2k val / 4k test (test seed 2027).
OOD test: a ~ U(-2.5,2.5), b ~ U(-8,8) (higher diffusivity contrast and larger
forcing), 4k samples, stored as X_test_ood, y_test_ood.
Targets are normalised with one global scalar mean/std from the training split.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded

try:
    from bench.datasets import write_frozen
except ImportError:  # executed from inside bench/
    from datasets import write_frozen

NAME = "heat1d"
N_CELLS = 272
H = 1.0 / N_CELLS
N_INT = N_CELLS - 1
N_KAPPA = 3
N_FORCE = 5
C_REACT = 10.0
RES_TOL = 1e-10
OBS_J = 16 * np.arange(1, 17)          # grid nodes; s = j/272 = p/17
S_INT = np.arange(1, N_CELLS) * H      # interior nodes, length 271
S_FACE = (np.arange(N_CELLS) + 0.5) * H  # cell faces, length 272
S_OBS_IDX = OBS_J - 1
N_TRAIN, N_VAL, N_TEST, N_TEST_OOD = 8000, 2000, 4000, 4000
SEEDS = {"train": 4001, "val": 4002, "test": 2027, "ood": 2028}
AMP_ID = (1.0, 4.0)
AMP_OOD = (2.5, 8.0)


def sample_inputs(n, rng, amp_a, amp_b):
    a = rng.uniform(-amp_a, amp_a, (n, N_KAPPA))
    b = rng.uniform(-amp_b, amp_b, (n, N_FORCE))
    return np.concatenate([a, b], axis=1)


def fields(x):
    """Return kappa at faces (n, 272) and forcing at interior nodes (n, 271)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    a = x[:, :N_KAPPA]
    b = x[:, N_KAPPA:]
    kap = np.exp(a @ np.sin(np.outer(np.arange(1, N_KAPPA + 1), S_FACE) * np.pi))
    f = b @ np.sin(np.outer(np.arange(1, N_FORCE + 1), S_INT) * np.pi)
    return kap, f


def residual(u, kf, f):
    """Physical-unit residual of the discrete equation at the 271 interior nodes."""
    up = np.concatenate(([0.0], u, [0.0]))
    flux = kf * (up[1:] - up[:-1])
    return -np.diff(flux) / H ** 2 + u ** 3 - f


def _jac_parts(u, kf):
    diag = (kf[1:] + kf[:-1]) / H ** 2 + 3.0 * u ** 2
    off = -kf[1:N_INT] / H ** 2
    return diag, off


def jacobian_dense(u, kf):
    diag, off = _jac_parts(u, kf)
    return np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)


def res_scale(u, kf, f):
    """Scale of the operator and forcing terms; roundoff in the residual is ~eps*scale."""
    up = np.concatenate(([0.0], u, [0.0]))
    return max(1.0, float(np.max(np.abs(kf * np.diff(up))) / H ** 2), float(np.max(np.abs(f))))


def solve_one(kf, f, tol=RES_TOL, max_iter=100):
    """Damped Newton with banded solves. Returns interior solution u (271,).

    Convergence: max|residual| <= tol * res_scale(u), i.e. a relative residual with
    scale >= 1. The absolute residual floor of float64 grows with kappa up to e^24 in
    the OOD split, so an absolute 1e-10 is not reachable there.
    """
    u = np.zeros(N_INT)
    R = residual(u, kf, f)
    nR = np.linalg.norm(R)
    for _ in range(max_iter):
        if np.max(np.abs(R)) <= 0.1 * tol * res_scale(u, kf, f):
            break
        diag, off = _jac_parts(u, kf)
        ab = np.zeros((3, N_INT))
        ab[0, 1:] = off
        ab[1] = diag
        ab[2, :-1] = off
        d = solve_banded((1, 1), ab, -R)
        alpha = 1.0
        while True:
            un = u + alpha * d
            Rn = residual(un, kf, f)
            nn = np.linalg.norm(Rn)
            if nn <= (1.0 - 1e-4 * alpha) * nR or alpha < 1e-8:
                break
            alpha *= 0.5
        u, R, nR = un, Rn, nn
    rel = float(np.max(np.abs(R))) / res_scale(u, kf, f)
    if rel > tol:
        raise RuntimeError(f"Newton did not reach relative residual {tol}: got {rel}")
    return u


def solve_point(x):
    """Solve one input. Returns (u_interior, relative max |residual|)."""
    kap, f = fields(x)
    u = solve_one(kap[0], f[0])
    rel = float(np.max(np.abs(residual(u, kap[0], f[0])))) / res_scale(u, kap[0], f[0])
    return u, rel


def make_split(n, seed, amp_a, amp_b, want_cond=False):
    rng = np.random.default_rng(seed)
    X = sample_inputs(n, rng, amp_a, amp_b)
    kap, f = fields(X)
    Y = np.zeros((n, len(OBS_J)))
    conds = np.full(n, np.nan)
    for i in range(n):
        u = solve_one(kap[i], f[i])
        Y[i] = u[S_OBS_IDX]
        if want_cond:
            conds[i] = np.linalg.cond(jacobian_dense(u, kap[i]))
    return X, Y, conds


def _cond_stats(c):
    return {"median": float(np.median(c)), "p95": float(np.percentile(c, 95)),
            "max": float(np.max(c)), "mean": float(np.mean(c))}


def build():
    X_tr, Y_tr, _ = make_split(N_TRAIN, SEEDS["train"], *AMP_ID)
    X_va, Y_va, _ = make_split(N_VAL, SEEDS["val"], *AMP_ID)
    X_te, Y_te, c_te = make_split(N_TEST, SEEDS["test"], *AMP_ID, want_cond=True)
    X_oo, Y_oo, c_oo = make_split(N_TEST_OOD, SEEDS["ood"], *AMP_OOD, want_cond=True)
    y_mean = float(Y_tr.mean())
    y_std = float(Y_tr.std())
    norm = lambda Y: (Y - y_mean) / y_std
    arrays = {
        "X_train": X_tr, "y_train": norm(Y_tr),
        "X_val": X_va, "y_val": norm(Y_va),
        "X_test": X_te, "y_test": norm(Y_te),
        "X_test_ood": X_oo, "y_test_ood": norm(Y_oo),
        "y_mean": np.array([y_mean]), "y_std": np.array([y_std]),
        "input_min": X_tr.min(axis=0), "input_range": np.maximum(np.ptp(X_tr, axis=0), 1e-8),
    }
    meta = {
        "description": "1-D steady nonlinear heat equation -(k u')' + c u^3 = f, Dirichlet; x=(log-kappa coeffs, forcing coeffs) -> u at 16 points.",
        "params": {
            "operator": "-(kappa u')' + C_REACT*u^3 = f", "C_REACT": C_REACT,
            "kappa": "exp(sum_m a_m sin(m pi s)), m=1..3", "forcing": "sum_m b_m sin(m pi s), m=1..5",
            "grid_cells": N_CELLS, "interior_unknowns": N_INT, "newton_residual_tol": RES_TOL,
            "obs_points": "s=p/17, p=1..16", "amp_id": {"a": AMP_ID[0], "b": AMP_ID[1]},
            "amp_ood": {"a": AMP_OOD[0], "b": AMP_OOD[1]},
            "seeds": SEEDS, "split_sizes": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST, "test_ood": N_TEST_OOD},
        },
        "stats": {
            "y_mean": y_mean, "y_std": y_std,
            "input_min": arrays["input_min"].tolist(), "input_range": arrays["input_range"].tolist(),
        },
        "conditioning": {
            "linearized_operator": "J = K + 3 C diag(u^2) (cond = 2-norm condition number, dense, at the solution)",
            "id_test": _cond_stats(c_te),
            "ood_test": _cond_stats(c_oo),
        },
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
        print(json.dumps(entry["conditioning"], indent=2))
    else:
        _, meta = build()
        print(json.dumps(meta["conditioning"], indent=2))
