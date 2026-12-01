"""Streaming LMS/Wiener equalizer benchmark (``lms_eq``).

Signal chain (BPSK, unit-power symbols):
  s_k in {-1,+1} -> causal linear ISI channel CHANNEL (unit energy)
  -> memoryless nonlinearity u + NL_ALPHA*tanh(u) -> AWGN at SNR_DB
  (noise power set from the nonlinear output power of each split) -> r_k.

Discrete benchmark: x_t = (r_t, r_{t-1}, ..., r_{t-d+1}) in R^d, d configurable
in 5..16 (default 9). Target s_{t-DELAY}, DELAY = (d-1)//2 so the target sits
mid-window. Splits: 16k train / 4k val / 8k test windows, each with its own seed
(test seed 2027).

Continuous-time export: make_stream() builds r(t) = sum_k v_k p(t - k) with a
raised-cosine pulse (roll-off 0.3, span +-6 symbols). The pulse is Nyquist, so
r(k) equals v_k before noise. x(t) holds symbol-spaced taps r(t - j), j=0..d-1,
and the target is the held symbol s_{floor(t)-DELAY}.
"""
from pathlib import Path
import numpy as np

try:
    from bench.datasets import write_frozen
except ImportError:  # executed from inside bench/
    from datasets import write_frozen

NAME = "lms_eq"
CHANNEL = np.array([0.3, 1.0, 0.45, -0.2, 0.1])
CHANNEL = CHANNEL / np.linalg.norm(CHANNEL)
NL_ALPHA = 0.2
SNR_DB = 20.0
ROLL_OFF = 0.3
PULSE_SPAN = 6
D_TAPS = 9
DELAY = (D_TAPS - 1) // 2
N_TRAIN, N_VAL, N_TEST = 16000, 4000, 8000
SEEDS = {"train": 1001, "val": 1002, "test": 2027}
LMS_MU = 0.01


def symbols(n, rng):
    return rng.choice(np.array([-1.0, 1.0]), size=n)


def channel_output(s):
    u = np.convolve(s, CHANNEL)[: len(s)]
    return u + NL_ALPHA * np.tanh(u)


def awgn(v, rng, snr_db=SNR_DB):
    sigma = np.sqrt(np.mean(v ** 2) / 10 ** (snr_db / 10))
    return v + sigma * rng.standard_normal(len(v))


def make_split(n_win, seed, d=D_TAPS, delay=None):
    """Return (X, y): X is (n_win, d) tapped-delay windows, y is (n_win,) BPSK targets."""
    delay = (d - 1) // 2 if delay is None else delay
    if not 0 <= delay <= d - 1:
        raise ValueError("delay must lie in [0, d-1]")
    rng = np.random.default_rng(seed)
    s = symbols(n_win + d - 1, rng)
    r = awgn(channel_output(s), rng)
    t = np.arange(d - 1, len(r))
    X = np.stack([r[t - j] for j in range(d)], axis=1)
    y = s[t - delay]
    return X, y


def wiener_fit(X, y):
    """Closed-form linear MMSE equalizer from sample autocorrelation R and cross-correlation p."""
    n = len(X)
    R = X.T @ X / n
    p = X.T @ y / n
    return np.linalg.solve(R, p)


def lms_fit(X, y, mu=LMS_MU):
    """One online pass of plain LMS from w=0 over the training windows."""
    w = np.zeros(X.shape[1])
    for x_t, y_t in zip(X, y):
        w += mu * (y_t - x_t @ w) * x_t
    return w


def evaluate(pred, y):
    return {"mse": float(np.mean((pred - y) ** 2)), "ser": float(np.mean(np.sign(pred) != y))}


def unequalized_ser(X, y, delay=DELAY):
    """Decision on the raw received sample aligned with the target, no equalizer."""
    return float(np.mean(np.sign(X[:, delay]) != y))


def _pulse(tau):
    """Raised-cosine pulse, tau in symbol periods, roll-off ROLL_OFF."""
    b = ROLL_OFF
    tau = np.asarray(tau, dtype=float)
    den = 1.0 - (2.0 * b * tau) ** 2
    singular = np.abs(den) < 1e-10
    safe = np.where(singular, 1.0, den)
    val = np.sinc(tau) * np.cos(np.pi * b * tau) / safe
    return np.where(singular, np.pi / 4 * np.sinc(1 / (2 * b)), val)


def make_stream(T, oversample, seed, symbol_rate=1.0, d=D_TAPS, delay=None, snr_db=SNR_DB):
    """Continuous-time stream for integrator-driven experiments (no reset needed).

    T is the duration in seconds; the symbol period is 1/symbol_rate.
    Returns a dict with:
      t       (N,)   time grid, N = round(T*symbol_rate*oversample)
      r       (N,)   pulse-shaped noisy received waveform r(t)
      x       (N,d)  tapped-delay-line input, x[:, j] = r(t - j/symbol_rate)
      target  (N,)   held transmitted symbol s_{floor(t*symbol_rate) - delay}
      dt      float  grid step
    The first PULSE_SPAN + d symbols are a start-up transient (zero-padded taps).
    """
    delay = (d - 1) // 2 if delay is None else delay
    L = int(oversample)
    n_grid = int(round(T * symbol_rate * L))
    n_sym = int(np.ceil(T * symbol_rate)) + PULSE_SPAN + d + delay + 2
    rng = np.random.default_rng(seed)
    s = symbols(n_sym, rng)
    v = channel_output(s)
    up = np.zeros(n_sym * L)
    up[::L] = v
    m = np.arange(-PULSE_SPAN * L, PULSE_SPAN * L + 1)
    g = _pulse(m / L)
    full = np.convolve(up, g)
    off = PULSE_SPAN * L
    r_clean = full[off: off + n_grid]
    sigma = np.sqrt(np.mean(r_clean ** 2) / 10 ** (snr_db / 10))
    r = r_clean + sigma * rng.standard_normal(n_grid)
    rp = np.concatenate([np.zeros(d * L), r])
    X = np.stack([rp[d * L - j * L: d * L - j * L + n_grid] for j in range(d)], axis=1)
    kk = np.arange(n_grid) // L - delay
    target = np.where(kk >= 0, s[np.clip(kk, 0, None)], 0.0)
    dt = 1.0 / (L * symbol_rate)
    return {"t": np.arange(n_grid) * dt, "r": r, "x": X, "target": target, "dt": dt}


def build():
    X_tr, y_tr = make_split(N_TRAIN, SEEDS["train"])
    X_va, y_va = make_split(N_VAL, SEEDS["val"])
    X_te, y_te = make_split(N_TEST, SEEDS["test"])
    w_wie = wiener_fit(X_tr, y_tr)
    w_lms = lms_fit(X_tr, y_tr)
    baselines = {
        "unequalized": {"val_ser": unequalized_ser(X_va, y_va), "test_ser": unequalized_ser(X_te, y_te)},
        "wiener": {
            "val": evaluate(X_va @ w_wie, y_va),
            "test": evaluate(X_te @ w_wie, y_te),
            "taps": w_wie.tolist(),
        },
        "lms": {
            "mu": LMS_MU,
            "val": evaluate(X_va @ w_lms, y_va),
            "test": evaluate(X_te @ w_lms, y_te),
            "taps": w_lms.tolist(),
        },
    }
    y_mean = float(y_tr.mean())
    y_std = float(y_tr.std())
    norm = lambda y: (y - y_mean) / y_std
    in_min = X_tr.min(axis=0)
    in_range = np.maximum(X_tr.max(axis=0) - in_min, 1e-8)
    arrays = {
        "X_train": X_tr, "y_train": norm(y_tr),
        "X_val": X_va, "y_val": norm(y_va),
        "X_test": X_te, "y_test": norm(y_te),
        "y_mean": np.array([y_mean]), "y_std": np.array([y_std]),
        "input_min": in_min, "input_range": in_range,
    }
    zeros = np.roots(CHANNEL)
    meta = {
        "description": "Streaming LMS/Wiener equalizer; BPSK over ISI channel + tanh NL + AWGN; target s_{t-DELAY}.",
        "params": {
            "channel_taps_normalised": CHANNEL.tolist(),
            "channel_zeros_abs": sorted(float(abs(z)) for z in zeros),
            "channel_nonminimum_phase_zeros": int(np.sum(np.abs(zeros) > 1)),
            "nl_alpha_tanh": NL_ALPHA, "snr_db": SNR_DB, "modulation": "BPSK",
            "d_taps": D_TAPS, "decision_delay": DELAY, "roll_off": ROLL_OFF,
            "pulse_span_symbols": PULSE_SPAN, "lms_mu": LMS_MU,
            "seeds": SEEDS, "split_sizes": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
        },
        "stats": {
            "y_mean": y_mean, "y_std": y_std,
            "input_min": in_min.tolist(), "input_range": in_range.tolist(),
        },
        "baselines": baselines,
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
        print(json.dumps({"baselines": entry["baselines"]}, indent=2))
    else:
        _, meta = build()
        print(json.dumps(meta["baselines"], indent=2))
