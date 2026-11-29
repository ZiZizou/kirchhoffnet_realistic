#!/usr/bin/env python3
"""Monte-Carlo device-mismatch robustness of a trained hardware checkpoint.

One *die* = one physical chip = ONE fixed set of per-slot mismatch draws that is
held for the whole evaluation split.  The plain code path does NOT do that:
``KirchhoffNet.forward`` calls ``self.mismatch.new_batch()`` at every forward
(``kirchhoff_net.py:172-175``) and ``MismatchState.new_batch()`` clears the draw
cache (``hw/constraints.py:531-532``), so the device mismatch is resampled per
batch.  A real chip keeps its mismatch from fabrication to death, so this script
freezes one draw per die (see ``FrozenDie``) and evaluates the whole split with it.

The mismatch model (hw/constraints.py:480-551)
-----------------------------------------------
* keys ``isat, g, a, b, theta`` (``hw/constraints.py:40-41``; documented defaults
  ``isat=0.05, g=0.10, a=0.01, b=0.01, theta=0.1``).
* multiplicative log-normal ``exp(sigma*eps)`` for ``isat/g/a/b``, additive
  ``sigma*eps`` (state units) for ``theta`` - i.e. the sigmas are *relative*
  (log-std) except for ``theta`` which is absolute.
* ``eps ~ N(0,1)`` drawn per physical slot (edge) of a family
  (``core``/``boundary``/``sense``/``output_ode``) and shared by every stage
  (one fabric): the state caches per ``(family, name)`` so slot *i* of a family
  keeps the same epsilon in every stage.
* applied at eval time only when ``hw_mismatch_eval`` is True
  (``hw/constraints.py:534-535``, ``topology.py:1925-1927``).
* the draw comes from the state's own ``torch.Generator`` (seed ``MISMATCH_SEED``,
  ``hw/constraints.py:42``); ``reseed()`` re-seeds it (``hw/constraints.py:518-521``).

Nothing of the model is modified: the freeze is an *instance* patch of
``new_batch`` that is undone at the end of the die.

Usage
-----
    python scripts/eval_mismatch_mc.py --checkpoint CKPT [--sigma-json JSON | --sigma-scale S] \
        --dies N --seed0 K --split test [--steps-per-stage 40] --out JSON
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
_SCRIPTS = os.path.join(REPO, "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from hw import HWConfig                                          # noqa: E402
from hw.constraints import (                                      # noqa: E402
    MISMATCH_DEFAULT,
    MISMATCH_KEYS,
    MismatchState,
)

# The arch the hardware checkpoints were trained with (--kn-isat-max 16
# --kn-gm-max 4.241970 --kn-steps-per-stage 40); the cell bounds are not in the
# state_dict, so they have to be overridden at build time.
DEFAULT_GM_MAX = 4.241970
DEFAULT_ISAT_MAX = 16.0
DEFAULT_STEPS_PER_STAGE = 40


# ---------------------------------------------------------------------------
# sigma
# ---------------------------------------------------------------------------
def resolve_sigma(sigma_scale: float = 1.0, sigma_json: Optional[str] = None) -> Dict[str, float]:
    """The per-key mismatch sigmas.

    ``sigma_json`` (a path to a JSON file or an inline JSON object) is
    authoritative: the keys it lists are used, the missing ones are 0 (off).
    Otherwise the documented defaults (``hw/constraints.py:40``) are scaled by
    ``sigma_scale`` (1.0 = the documented sigma, 2.0 = twice as much mismatch).
    """
    if sigma_json is not None:
        raw = sigma_json
        if os.path.isfile(raw):
            with open(raw) as fh:
                raw = fh.read()
        spec = json.loads(raw)
        if not isinstance(spec, dict):
            raise ValueError("--sigma-json must be a JSON object {key: sigma}")
        bad = set(spec) - set(MISMATCH_KEYS)
        if bad:
            raise ValueError(f"unknown mismatch keys {sorted(bad)}; allowed {list(MISMATCH_KEYS)}")
        return {k: float(spec.get(k, 0.0)) for k in MISMATCH_KEYS}
    scale = float(sigma_scale)
    return {k: float(MISMATCH_DEFAULT[k]) * scale for k in MISMATCH_KEYS}


def build_mismatch_hw(base: HWConfig, sigma: Dict[str, float], eval_on: bool = True) -> HWConfig:
    """A copy of ``base`` with the mismatch sigmas and the eval gate set."""
    hw = base.copy()
    hw.constraints.hw_mismatch_sigma = dict(sigma)
    hw.constraints.hw_mismatch_eval = bool(eval_on)
    return hw


def build_nominal_hw(base: HWConfig) -> HWConfig:
    """A copy of ``base`` with the mismatch switched off (the nominal chip)."""
    hw = base.copy()
    hw.constraints.hw_mismatch_sigma = None
    hw.constraints.hw_mismatch_eval = False
    return hw


# ---------------------------------------------------------------------------
# the frozen die
# ---------------------------------------------------------------------------
def _frozen_new_batch() -> None:
    """Replacement for ``MismatchState.new_batch``: keep the cached draw."""
    return None


class FrozenDie:
    """One die = one chip = ONE fixed mismatch draw for the whole split.

    ``MismatchState.new_batch()`` clears the per-``(family, name)`` draw cache,
    so the plain path resamples the device mismatch at every forward.  For a
    Monte-Carlo die we

    1. ``reseed(seed)`` the state -> a fresh reproducible generator and an
       empty cache (``hw/constraints.py:518-521``), and
    2. replace the *instance* attribute ``new_batch`` by a no-op, so the cache
       is never cleared and every batch of the die reuses the very same draw
       (the first ``get`` of the die fills the cache).

    Both are undone when the die ends (``__exit__`` restores ``new_batch``);
    no library, model or evaluation code is touched.
    """

    def __init__(self, mismatch: Optional[MismatchState], seed: int) -> None:
        self.mm = mismatch
        self.seed = int(seed)
        self._saved = None

    def __enter__(self) -> "FrozenDie":
        if self.mm is not None:
            self.mm.reseed(self.seed)
            self._saved = self.mm.new_batch
            self.mm.new_batch = _frozen_new_batch
        return self

    def __exit__(self, *exc) -> bool:
        if self.mm is not None and self._saved is not None:
            self.mm.new_batch = self._saved
            self._saved = None
        return False


def find_mismatch(model) -> Optional[MismatchState]:
    """The ``MismatchState`` of a built network (the one shared by all stages)."""
    seen = set()
    stack = [model]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        mm = getattr(obj, "mismatch", None)
        if isinstance(mm, MismatchState):
            return mm
        if isinstance(obj, torch.nn.Module):
            stack.extend(list(obj.children()))
    return None


def draw_snapshot(mm: Optional[MismatchState]) -> Dict[str, dict]:
    """A summary of the draw currently cached in the state (per family/name)."""
    if mm is None:
        return {}
    out: Dict[str, dict] = {}
    for key, t in getattr(mm, "_cache", {}).items():
        t = t.detach().to(torch.float64)
        out[f"{key[0]}:{key[1]}"] = {
            "n": int(t.numel()),
            "mean": float(t.mean()),
            "std": float(t.std()) if t.numel() > 1 else 0.0,
        }
    return out


def mc_evaluate(mismatch: Optional[MismatchState],
                evaluate_fn: Callable[[], dict],
                dies: int = 20,
                seed0: int = 0,
                on_die: Optional[Callable[[int, dict], None]] = None) -> List[dict]:
    """The Monte-Carlo loop: one frozen draw (one chip) per die.

    ``evaluate_fn`` is called once per die with that die's draw frozen; it must
    return a dict (the record is copied and annotated with the die index/seed).
    """
    per_die: List[dict] = []
    for i in range(int(dies)):
        seed = int(seed0) + i
        with FrozenDie(mismatch, seed):
            rec = dict(evaluate_fn())
        rec["die"] = i
        rec["seed"] = seed
        per_die.append(rec)
        if on_die is not None:
            on_die(i, rec)
    return per_die


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
_T975_FALLBACK = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
    40: 2.021, 60: 2.000, 120: 1.980,
}


def student_t_975(df: int) -> float:
    """The two-sided 95 % Student-t quantile (scipy if available, else a table)."""
    df = int(df)
    if df <= 0:
        return float("nan")
    try:
        from scipy.stats import t as _t              # noqa: PLC0415
        return float(_t.ppf(0.975, df))
    except Exception:
        pass
    keys = sorted(_T975_FALLBACK)
    for k in keys:
        if df <= k:
            return _T975_FALLBACK[k]
    return 1.959964


def mean_t_ci(values, conf: float = 0.95) -> tuple:
    """(mean, lo, hi) of the t-based CI of the mean."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = sum(vals) / n
    if n == 1:
        return mean, float("nan"), float("nan")
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    alpha = 1.0 - conf
    tq = student_t_975(n - 1)
    half = tq * math.sqrt(var / n)
    return mean, mean - half, mean + half


def mc_stats(rates, nominal: Optional[float] = None) -> dict:
    """Mean / std / percentiles / 95 % CI of the mean of the per-die rates."""
    r = np.asarray([float(v) for v in rates], dtype=float)
    out: dict = {"n": int(r.size)}
    if r.size == 0:
        return out
    mean, lo, hi = mean_t_ci(r.tolist())
    out["mean"] = float(mean)
    out["std"] = float(r.std(ddof=1)) if r.size > 1 else 0.0
    out["min"] = float(r.min())
    out["max"] = float(r.max())
    for q in (50, 90, 95):
        out[f"p{q}"] = float(np.percentile(r, q))
    out["ci95_lo"] = float(lo)
    out["ci95_hi"] = float(hi)
    out["ci95_width"] = float(hi - lo)
    if nominal is not None:
        out["nominal"] = float(nominal)
        out["mean_delta_vs_nominal"] = float(mean - float(nominal))
        out["max_delta_vs_nominal"] = float(r.max() - float(nominal))
        out["frac_dies_worse_than_nominal"] = float(np.mean(r > float(nominal)))
    return out


# ---------------------------------------------------------------------------
# evaluation of one model on one split
# ---------------------------------------------------------------------------
def evaluate_split(ev, specs, threshold: float) -> dict:
    """The failure rate of one model on one split (the 10 % degrade rule)."""
    mask, m = ev.identify_failures(specs, threshold=threshold)
    bm = m["is_boundary"]
    return {
        "failure_rate": float(mask.mean()),
        "n_failed": int(mask.sum()),
        "n": int(len(specs)),
        "boundary_failure_rate": float(m["boundary_failure"].sum() / max(1, bm.sum())),
        "interior_failure_rate": float(m["interior_failure"].sum() / max(1, (~bm).sum())),
        "invalid_rate": float(m["invalid_mask"].mean()),
        "dim_fail_rates": [float(v) for v in m["dim_fail_rates"]],
    }


def _load_splits(canonical_path: str, split: str, limit: int = 0):
    from ctle_dagger_common import load_canonical_flow_dataset     # noqa: PLC0415
    canonical = load_canonical_flow_dataset(canonical_path)
    idx = np.asarray(canonical[f"{split}_idx"], dtype=np.int64)
    specs = canonical["specs"][idx]
    if limit:
        specs = specs[: int(limit)]
    return specs


def _make_evaluator(model, zig_dir: str, device: str = "cpu"):
    from ctle_dagger_common import StudentEvaluator                # noqa: PLC0415
    from eval_paper_checkpoint import load_zig                      # noqa: PLC0415
    zig, scaler_X, scaler_y_p, cfg = load_zig(zig_dir, device)
    return StudentEvaluator(model, scaler_X, zig, cfg["eye_scale_h"], cfg["eye_scale_w"],
                            cfg["eye_scale_j"], scaler_y_p, torch.device(device))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="the trained checkpoint (.pt)")
    ap.add_argument("--hw-config", default=None,
                    help="the HW config (default: hw_config.json beside the checkpoint)")
    ap.add_argument("--sigma-json", default=None,
                    help="explicit mismatch sigmas (JSON file or inline JSON object)")
    ap.add_argument("--sigma-scale", type=float, default=1.0,
                    help="the documented default sigmas multiplied by this factor")
    ap.add_argument("--dies", type=int, default=20, help="number of Monte-Carlo dies")
    ap.add_argument("--seed0", type=int, default=0, help="seed of die 0 (die i uses seed0+i)")
    ap.add_argument("--split", default="test", help="train | val | test")
    ap.add_argument("--steps-per-stage", type=int, default=DEFAULT_STEPS_PER_STAGE)
    ap.add_argument("--gm-max", type=float, default=DEFAULT_GM_MAX)
    ap.add_argument("--isat-max", type=float, default=DEFAULT_ISAT_MAX)
    ap.add_argument("--limit", type=int, default=0, help="0 = the whole split")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--canonical-dataset", default=None)
    ap.add_argument("--zig-dir", default=None)
    ap.add_argument("--out", default=None, help="the JSON output file")
    a = ap.parse_args()

    if a.threads:
        torch.set_num_threads(int(a.threads))
    if a.sigma_json is not None and a.sigma_scale != 1.0:
        raise SystemExit("--sigma-json and --sigma-scale are mutually exclusive")

    from ctle_metrics_config import DEGRADE_REL_THRESHOLD         # noqa: PLC0415
    from eval_paper_checkpoint import DEFAULT_CANONICAL, DEFAULT_ZIG_DIR   # noqa: PLC0415

    ckpt = os.path.abspath(a.checkpoint)
    if not os.path.isfile(ckpt):
        raise SystemExit(f"no such checkpoint: {ckpt}")
    hw_path = a.hw_config or os.path.join(os.path.dirname(ckpt), "hw_config.json")
    if not os.path.isfile(hw_path):
        raise SystemExit(f"no HW config: {hw_path} (pass --hw-config)")
    canonical_path = a.canonical_dataset or DEFAULT_CANONICAL
    zig_dir = a.zig_dir or DEFAULT_ZIG_DIR

    sigma = resolve_sigma(a.sigma_scale, a.sigma_json)
    base_hw = HWConfig.from_json(hw_path)
    threshold = float(DEGRADE_REL_THRESHOLD)
    specs = _load_splits(canonical_path, a.split, a.limit)
    print(f"[mc] checkpoint   = {ckpt}", flush=True)
    print(f"[mc] hw config    = {hw_path}", flush=True)
    print(f"[mc] sigma        = {sigma}", flush=True)
    print(f"[mc] split        = {a.split}  n = {len(specs)}  rows", flush=True)

    arch = {"num_steps_per_stage": int(a.steps_per_stage),
            "gm_max": float(a.gm_max), "isat_max": float(a.isat_max)}
    from hw import audit as A                                     # noqa: PLC0415

    # ---- the nominal chip (no mismatch at all) ----
    t0 = time.time()
    nominal_model = A.load_model(ckpt, build_nominal_hw(base_hw), arch=arch)
    nominal_model.eval()
    nominal_ev = _make_evaluator(nominal_model, zig_dir)
    nominal = evaluate_split(nominal_ev, specs, threshold)
    nominal["secs"] = time.time() - t0
    print(f"[mc] nominal      = {nominal['failure_rate']*100:.3f}%  "
          f"({nominal['n_failed']}/{nominal['n']})  [{nominal['secs']:.1f}s]", flush=True)

    # ---- the mismatch chips ----
    t0 = time.time()
    mm_hw = build_mismatch_hw(base_hw, sigma, eval_on=True)
    model = A.load_model(ckpt, mm_hw, arch=arch)
    model.eval()
    build_secs = time.time() - t0
    mm = find_mismatch(model)
    if mm is None:
        print("[mc] note: no MismatchState was created (every sigma is 0) - "
              "every die equals the nominal model", flush=True)
    ev = _make_evaluator(model, zig_dir)

    def one_die() -> dict:
        t = time.time()
        rec = evaluate_split(ev, specs, threshold)
        rec["secs"] = time.time() - t
        rec["draw"] = draw_snapshot(mm)
        return rec

    t0 = time.time()
    per_die = mc_evaluate(mm, one_die, dies=a.dies, seed0=a.seed0,
                          on_die=lambda i, r: print(
                              f"[mc] die {i:3d} (seed {r['seed']:6d})  "
                              f"failure {r['failure_rate']*100:7.3f}%  "
                              f"({r['n_failed']}/{r['n']})  [{r['secs']:.1f}s]", flush=True))
    mc_secs = time.time() - t0

    rates = [r["failure_rate"] for r in per_die]
    stats = mc_stats(rates, nominal=nominal["failure_rate"])
    print(f"[mc] nominal      {nominal['failure_rate']*100:.3f}%", flush=True)
    print(f"[mc] MC mean      {stats['mean']*100:.3f}%  std {stats['std']*100:.3f} pp  "
          f"p50 {stats['p50']*100:.3f}%  p90 {stats['p90']*100:.3f}%  "
          f"p95 {stats['p95']*100:.3f}%  max {stats['max']*100:.3f}%", flush=True)
    print(f"[mc] 95% CI mean  [{stats['ci95_lo']*100:.3f}%, {stats['ci95_hi']*100:.3f}%]",
          flush=True)

    out = {
        "checkpoint": ckpt,
        "hw_config": hw_path,
        "arch": arch,
        "split": a.split,
        "n_rows": int(len(specs)),
        "threshold": threshold,
        "sigma": sigma,
        "sigma_scale": float(a.sigma_scale) if a.sigma_json is None else None,
        "sigma_source": ("defaults x %g" % a.sigma_scale) if a.sigma_json is None else "explicit json",
        "dies": int(a.dies),
        "seed0": int(a.seed0),
        "mismatch_state": mm is not None,
        "nominal": nominal,
        "per_die": per_die,
        "stats": stats,
        "timing_secs": {"nominal": nominal["secs"], "model_build": build_secs, "mc": mc_secs},
    }
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"[mc] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
