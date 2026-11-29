#!/usr/bin/env python3
"""Generate the Friedman2 Kaggle training notebook (stdlib only)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "kaggle_friedman2.ipynb"


def cell(kind, text):
    cell_id = hashlib.sha1((kind + "\\0" + text).encode("utf-8")).hexdigest()[:8]
    return {"cell_type": kind, "id": cell_id, "metadata": {}, "source": text.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}


CLONE_CELL = '''import os, sys
from kaggle_secrets import UserSecretsClient

# Retrieve the token securely
user_secrets = UserSecretsClient()
token = user_secrets.get_secret("GITHUB_TOKEN")
branch = "hw-refactor"  # <--- Specify your branch here ("main" or "deq")

# Define your GitHub details
username = "ZiZizou"
repo = "kirchhoffnet_realistic"

# Clone the specific branch using the -b flag
os.system(f"git clone -b {branch} https://{username}:{token}@github.com/{username}/{repo}.git")


# The exact path to your cloned repository
repo_path = "/kaggle/working/"+repo

if repo_path not in sys.path:
    sys.path.insert(0, repo_path)
'''

TRAIN_CELL = '''import csv, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

VARIANTS = {"F2": None, "F2hw": "phase3a_full"}
DEFAULT_RUNS = "F2:0"
RUNS_TEXT = os.getenv("KNB_RUNS", DEFAULT_RUNS)
EPOCHS = int(os.getenv("KNB_EPOCHS", "400"))
SESSION_HOURS = float(os.getenv("KNB_SESSION_HOURS", "11"))
MIN_RUN_HOURS = float(os.getenv("KNB_MIN_RUN_HOURS", "0.75"))
OUT_DIR = Path(os.getenv("KNB_OUT_DIR", "/kaggle/working/out"))

# This task is synthetic; only variant:seed queue items are accepted.
def parse_runs(value):
    if not value.strip():
        value = DEFAULT_RUNS
    parsed = []
    for item in value.split(","):
        item = item.strip()
        if item.count(":") != 1:
            raise ValueError(f"malformed run item: {item!r}; expected F2|F2hw:SEED")
        variant, seed_text = (part.strip() for part in item.split(":"))
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected {tuple(VARIANTS)}")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(f"invalid seed in {item!r}") from exc
        if seed < 0:
            raise ValueError("seed must be non-negative")
        parsed.append((variant, seed))
    return parsed

RECIPE = ["--problem", "friedman2", "--target-noise-std", "1.0", "--num-hidden", "11",
 "--small-world-k", "2", "--small-world-p", "0.2", "--num-stages", "2", "--t-span", "7.125573",
 "--num-steps", "71", "--vca-rank", "4", "--boundary-fan-out", '{"0":[0,4],"1":[1,5],"2":[2,6],"3":[3,7]}',
 "--cell-library", "tanh_free", "--leak", "non-programmable", "--temporal-readout", "--freeze-read",
 "--vca", "--vca-core", "--vca-separate-core-bus", "--no-early-stop", "--hidden-family", "small_world",
 "--lr", "2.780425e-03", "--weight-decay", "2.920985e-03", "--batch-size", "512",
 "--x-max", "5.974929", "--gm-max", "1.957013", "--isat-max", "7.677601",
 "--sparsity-lambda", "0.0", "--entropy-lambda", "1e-6", "--device-l2-lambda", "5.433799e-05",
 "--interstage-activation", "residual-relu-tanh", "--mapper-lr-scale", "1.0", "--struct-lr-scale", "4",
 "--dyn-lr-scale", "1.0", "--grad-log", "--grad-log-every", "10", "--validate-every", "10",
 "--no-parallel", "--device", "cuda"]
REPO = Path(repo_path)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Install only missing dependencies.
import importlib.util
_missing = [pkg for mod, pkg in (("torchdiffeq", "torchdiffeq"), ("optuna", "optuna"), ("joblib", "joblib"), ("sklearn", "scikit-learn"), ("scipy", "scipy")) if importlib.util.find_spec(mod) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])
os.chdir(REPO)
import torch
print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("A Kaggle GPU accelerator (T4 recommended) is required")

runs = parse_runs(RUNS_TEXT)
results, queue_status = [], []
start = time.time()
item_estimate = None
reserve_hours = 0.25
for variant, seed in runs:
    elapsed = (time.time() - start) / 3600
    remaining = SESSION_HOURS - elapsed - reserve_hours
    estimate = item_estimate if item_estimate is not None else MIN_RUN_HOURS
    if remaining < MIN_RUN_HOURS or remaining < estimate:
        print(f"Skipping {variant}:{seed}: remaining {remaining:.2f}h, estimated item {estimate:.2f}h")
        queue_status.append({"variant": variant, "seed": seed, "status": "skipped", "error": "insufficient estimated session budget"})
        continue
    run_dir = OUT_DIR / f"{variant}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train_script.py", *RECIPE, "--epochs", str(EPOCHS), "--seed", str(seed), "--output", str(run_dir)]
    if VARIANTS[variant]: cmd += ["--hw-preset", VARIANTS[variant]]
    log_path = run_dir / "train.log"
    t0 = time.time()
    try:
        with log_path.open("w", buffering=1) as log:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                print(line, end=""); log.write(line)
            code = proc.wait()
        wall_s = time.time() - t0
        if code: raise subprocess.CalledProcessError(code, cmd)
        item_estimate = wall_s / 3600
        metrics_file = run_dir / "final_metrics.txt"
        metrics = {}
        for line in metrics_file.read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                try: metrics[key.strip()] = float(value.strip())
                except ValueError: metrics[key.strip()] = value.strip()
        # loss_history.txt records inverse-normalized RMSE directly; validate_with_inverse computes sqrt(mean(err_orig**2)) (train_script.py:1081-1128).
        history_path = run_dir / "loss_history.txt"
        with history_path.open(newline="") as history_file:
            history_rows = list(csv.DictReader(history_file, delimiter="\\t"))
        final_val = float(history_rows[-1]["rmse_orig"]) if history_rows else float("nan")
        params_match = re.search(r"trainable params:\\s*([\\d,]+)", log_path.read_text())
        row = {"variant": variant, "seed": seed, "params": int(params_match.group(1).replace(",", "")) if params_match else metrics.get("param_count", ""), "best_rmse_orig": metrics.get("best_rmse_orig", ""), "final_val_rmse": final_val, "epochs": EPOCHS, "wall_s": wall_s}
        results.append(row); queue_status.append({"variant": variant, "seed": seed, "status": "ok", "error": ""})
    except Exception as exc:
        traceback.print_exc()
        queue_status.append({"variant": variant, "seed": seed, "status": "failed", "error": str(exc)})

csv_path = OUT_DIR / "results_friedman2.csv"
fields = ["variant", "seed", "params", "best_rmse_orig", "final_val_rmse", "epochs", "wall_s"]
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(results)
print("\\nSummary (mean ± population std)")
for variant in VARIANTS:
    rows = [r for r in results if r["variant"] == variant]
    if rows:
        for metric in ("best_rmse_orig", "final_val_rmse"):
            a = [float(r[metric]) for r in rows if isinstance(r[metric], (int, float)) and math.isfinite(float(r[metric]))]
            if a:
                mean = sum(a)/len(a); std = (sum((x-mean)**2 for x in a)/len(a))**0.5
                print(f"{variant} {metric}: {mean:.5f} ± {std:.5f}; n={len(a)}")
'''

cells = [
    cell("markdown", "# Friedman2 training runs\nSynthetic Friedman2; queue variants with `KNB_RUNS=F2:0,F2hw:0`. See docs/kaggle_friedman2.md.\n"),
    cell("code", '''import os, time
SESSION_T0 = time.time()
KNB_RUNS = os.getenv("KNB_RUNS", "F2:0")
KNB_EPOCHS = int(os.getenv("KNB_EPOCHS", "400"))
KNB_SESSION_HOURS = float(os.getenv("KNB_SESSION_HOURS", "11"))
KNB_MIN_RUN_HOURS = float(os.getenv("KNB_MIN_RUN_HOURS", "0.75"))
'''),
    cell("code", CLONE_CELL),
    cell("code", '''import importlib.util, subprocess, sys
from pathlib import Path
import torch
# Install missing dependencies only; train_script imports scipy/sklearn/optuna as applicable.
mods = (("torchdiffeq", "torchdiffeq"), ("optuna", "optuna"), ("joblib", "joblib"), ("sklearn", "scikit-learn"), ("scipy", "scipy"))
missing = [pkg for mod, pkg in mods if importlib.util.find_spec(mod) is None]
if missing: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
repo = Path(repo_path); os.chdir(repo)
print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
'''),
    cell("code", TRAIN_CELL),
    cell("code", '''archive = shutil.make_archive(str(OUT_DIR.resolve()), "zip", root_dir=OUT_DIR)
print("results archive:", archive)
'''),
    cell("code", '''failed = [item for item in queue_status if item["status"] == "failed"]
if failed:
    raise RuntimeError("Queued Friedman2 runs failed: " + "; ".join(f"{x['variant']}:{x['seed']} ({x['error']})" for x in failed))
'''),
]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUT)
