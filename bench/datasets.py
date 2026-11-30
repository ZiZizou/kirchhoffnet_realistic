"""Frozen benchmark dataset loading and metrics.

Generator provenance: /home/annaik/Documents/kirchhoffnet_refactor/train_script.py
(commit c39fc14b1f1d28e8937602a9cd66a208d4055190); Friedman and Franke
formulas, LHS, input scaling, and train/validation construction copied verbatim
in semantics from that canonical source. The older DEQ_experiments/train_script.py
has equivalent implementations for these three datasets (same formulas, seeds,
noise, and normalization); no generator differences found in the compared
functions/helpers. Importing train_script.py is intentionally avoided because it
pulls in training-only dependencies. Arrays are stored float32 in data/*.npz.
"""
from pathlib import Path
import json
import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent / "data"

def load(name: str) -> dict:
    if name not in {"friedman1", "friedman2", "smooth2d"}:
        raise ValueError(f"unknown dataset: {name}")
    with np.load(DATA_DIR / f"{name}.npz") as z:
        out = {k: torch.from_numpy(z[k].copy()) for k in z.files}
    stats = json.loads((DATA_DIR / "manifest.json").read_text())["datasets"][name]["stats"]
    out["stats"] = stats
    return out

def rmse_raw(pred_norm, y_norm, stats):
    pred = pred_norm * float(stats["y_std"]) + float(stats["y_mean"])
    truth = y_norm * float(stats["y_std"]) + float(stats["y_mean"])
    return torch.mean((pred - truth) ** 2).sqrt()
