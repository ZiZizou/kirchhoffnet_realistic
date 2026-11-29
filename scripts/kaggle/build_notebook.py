#!/usr/bin/env python3
"""Build the clean Kaggle HW retraining notebook using only stdlib json."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "kaggle_hw_retrain.ipynb"

def cell(kind, text):
    cell_id = hashlib.sha1((kind + "\\0" + text).encode("utf-8")).hexdigest()[:8]
    return {"cell_type": kind, "id": cell_id, "metadata": {}, "source": text.splitlines(True),
            **({"execution_count": None, "outputs": []} if kind == "code" else {})}

cells = [
cell("markdown", "# KirchhoffNet hardware retraining ladder\nRun one rung per session, or queue `RUNG:SEED` items with `KNB_RUNS`; set `KNB_*` environment variables before headless execution.\n"),
cell("code", '''import os
import time
from pathlib import Path
SESSION_T0 = time.time()
RUNS = os.getenv("KNB_RUNS", "")
SESSION_HOURS = float(os.getenv("KNB_SESSION_HOURS", "11.0"))
MIN_RUN_HOURS = float(os.getenv("KNB_MIN_RUN_HOURS", "0.75"))
RUNG = os.getenv("KNB_RUNG", "R0")
EPOCHS = int(os.getenv("KNB_EPOCHS", "300"))
SEED = int(os.getenv("KNB_SEED", "100"))
LR = float(os.getenv("KNB_LR", "0.007069359" if RUNG == "R0" else "0.03"))
STEPS_PER_STAGE = int(os.getenv("KNB_STEPS_PER_STAGE", "40"))  # 4x paper's 10 steps/stage on HW rungs
BATCH_SIZE = int(os.getenv("KNB_BATCH_SIZE", "512"))
COMPILE = os.getenv("KNB_COMPILE", "auto")  # auto compiles on CUDA sm_70+ (T4), skips on P100/CPU
MAX_HOURS = float(os.getenv("KNB_MAX_HOURS", "10.5"))  # clean stop before Kaggle's 12h timeout; <=0 disables
OUT_DIR = os.getenv("KNB_OUT_DIR", "/kaggle/working/out")
RESUME = os.getenv("KNB_RESUME", "")  # "" (fresh), "auto" (run_dir, else search KNB_RESUME_SEARCH_ROOT), or explicit path
RESUME_SEARCH_ROOT = os.getenv("KNB_RESUME_SEARCH_ROOT", "/kaggle/input")
SMOKE = os.getenv("KNB_SMOKE", "0").lower() in ("1", "true", "yes")
RUN_TOY_ABLATION = os.getenv("KNB_RUN_TOY_ABLATION", "0").lower() in ("1", "true", "yes")
TEACHER_CKPT = Path(os.getenv("KNB_TEACHER_CKPT", "/kaggle/input/models/awekill/improved-zig-nf-spline/pytorch/default/4/dagger_student_plain.pt"))
TEACHER_DIR = Path(os.getenv("KNB_TEACHER_DIR", str(TEACHER_CKPT.parent)))
CSV_DIR = Path(os.getenv("KNB_CSV_DIR", "/kaggle/input/datasets/awekill/augmented-cvae-ctle"))
CANONICAL = Path(os.getenv("KNB_CANONICAL", "/kaggle/working/kirchhoffnet_realistic/assets/canonical/canonical_ctle_phase_a_v2.npz"))
if SMOKE:
    EPOCHS, LR = 1, float(os.getenv("KNB_LR", "0.03"))
'''),
cell("code", '''import os, sys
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
'''),
cell("code", '''import os, shutil, subprocess, sys
from pathlib import Path
import torch
print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0), torch.cuda.get_device_properties(0))
# Install only missing runtime packages to keep session startup fast.
import importlib.util
_deps = [
    ("torchdiffeq", "torchdiffeq"),
    ("optuna", "optuna"),
    ("joblib", "joblib"),
    ("sklearn", "scikit-learn"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
]
_missing = [pkg for mod, pkg in _deps if importlib.util.find_spec(mod) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])
repo = Path(repo_path)
os.chdir(repo)
print("repository", repo, "canonical", CANONICAL, "teacher/ZIG", TEACHER_DIR, "CSV", CSV_DIR)
'''),
cell("code", '''# Required Kaggle inputs: verify files before evaluation or training.
import hashlib
CSV_FILES = [
    "dataset_log_part_1_may3.csv", "dataset_log_part_1_may4.csv",
    "dataset_log_part_2_may3.csv", "dataset_log_part_2_may4.csv",
    "dataset_log_part_3_may3.csv", "dataset_log_part_3_may4.csv",
    "dataset_log_part_4_may3.csv", "dataset_log_part_4_may4.csv",
    "dataset_log_part_5_may3.csv", "dataset_log_part_5_may4.csv",
    "dataset_log_part_6_may3.csv", "dataset_log_part_6_may4.csv",
    "dataset_log_may_7.csv", "dataset_log_march12.csv", "dataset_log_may_18.csv",
]
TEACHER_FILES = [
    "ctle_conditional_flow.pt", "flow_scaler_X.pkl", "flow_scaler_C.pkl",
    "hybrid_hurdle_ctle_model.pt", "hybrid_hurdle_scaler_X.pkl",
    "hybrid_hurdle_scaler_y_power.pkl", "hybrid_hurdle_config.pkl",
]
EXPECTED_INPUT_HASHES = {
    "dagger_student_plain.pt": "fa7391fc70be8818b6b89c2199447d2651c47f77f57a9fe087cf230c82d9c142",
    "ctle_conditional_flow.pt": "1d942852ac96bcfed08a76edee77179fed6f4863c1ca5bf6e8a81608c7c8e726",
    "flow_scaler_X.pkl": "109c6c45b889a7df652be4abe1ee411fd152f94aa6d7982b06e54848f579f685",
    "flow_scaler_C.pkl": "deee8f5125b4196cf3fbcd1a5ffc7bf6e90471bbb2b88a3b4f802b9571a00c7b",
    "hybrid_hurdle_ctle_model.pt": "9ea4d46a1e1b96dbc2ffcb18d9626b539ac52de0aa3f1cd4af331be362c5fda7",
    "hybrid_hurdle_scaler_X.pkl": "109c6c45b889a7df652be4abe1ee411fd152f94aa6d7982b06e54848f579f685",
    "hybrid_hurdle_scaler_y_power.pkl": "898dd523a3d6f66e3b7f9328fccf6e0f296f6a3e9c95dae1ef2aad4a6e21e9c1",
    "hybrid_hurdle_config.pkl": "1456a0d09140f9c36ae5e696e78de34525777e76432bf06bdd0a39792c1e395f",
}
required = [TEACHER_CKPT, CANONICAL] + [TEACHER_DIR / name for name in TEACHER_FILES] + [CSV_DIR / name for name in CSV_FILES]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing required Kaggle inputs:\\n" + "\\n".join(missing))
for path in [TEACHER_CKPT] + [TEACHER_DIR / name for name in TEACHER_FILES]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = EXPECTED_INPUT_HASHES.get(str(path), EXPECTED_INPUT_HASHES.get(path.name, "not recorded"))
    print(f"sha256 {path}: {digest} (expected reference: {expected})")
    if expected != "not recorded" and digest != expected:
        print(f"WARNING: {path.name} hash differs from ssr0 reference; Kaggle model version 4 may differ.")
DATA_CANONICAL = str(CANONICAL)
TEACHER_CKPT = str(TEACHER_CKPT)
TEACHER_DIR = str(TEACHER_DIR)
CSV_DIR = str(CSV_DIR)
'''),
cell("code", '''# Fast plumbing checks and exact paper-checkpoint validation.
subprocess.check_call([sys.executable, "-m", "pytest", "-q", "tests/test_hw_cli.py", "tests/test_kaggle_cli_resume.py"], cwd=repo)
eval_cmd = [sys.executable, "scripts/eval_paper_checkpoint.py", "--canonical-dataset", DATA_CANONICAL, "--zig-dir", TEACHER_DIR, "--threads", "2"]
eval_out = subprocess.check_output(eval_cmd, cwd=repo, text=True)
print(eval_out)
assert "val= 8.05%" in eval_out and "test= 8.15%" in eval_out
'''),
cell("code", '''# Define one rung trainer. Stream output to console and durable log as it arrives.
import importlib.util
import shutil
from datetime import datetime

# Load helpers by file path; scripts/ has no __init__.py.
_resume_spec = importlib.util.spec_from_file_location("resume_lookup", repo / "scripts/kaggle/resume_lookup.py")
_resume_mod = importlib.util.module_from_spec(_resume_spec)
_resume_spec.loader.exec_module(_resume_mod)
find_phase_a_checkpoints = _resume_mod.find_phase_a_checkpoints
compare_resume_hw_config = _resume_mod.compare_resume_hw_config
_queue_spec = importlib.util.spec_from_file_location("run_queue", repo / "scripts/kaggle/run_queue.py")
_queue_mod = importlib.util.module_from_spec(_queue_spec)
_queue_spec.loader.exec_module(_queue_mod)
parse_runs = _queue_mod.parse_runs
item_budget = _queue_mod.item_budget

def _warn_resume_epoch(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ep = ckpt.get("epoch")
    print("checkpoint epoch:", ep, "path:", path)
    if ep is not None and int(ep) + 1 >= EPOCHS:
        print(f"WARNING: resumed checkpoint epoch+1 ({int(ep)+1}) >= EPOCHS ({EPOCHS}); no additional epochs will run")
    return ckpt

def _check_external_hw(chosen, preset):
    print(compare_resume_hw_config(chosen.parent / "hw_config.json", preset))

rungs = {"R0": (None, [], []), "R1": ("phase3a_core", [], []), "R1d": ("phase3a_core_diff", [], []), "R2": ("phase3a_full", [], []), "R3": ("phase3b_tm", [], []), "R2id": ("phase3a_full", ["--kn-interstage-activation", "identity"], ["--kn-interstage-activation", "identity"]), "R2nf": ("phase3a_full", ["--kn-no-freeze-read"], ["--kn-no-freeze-read"]), "R2mm": ("phase3a_full_mm", [], []), "R2ow": ("phase3a_full_oneway", [], [])}

def train_one(rung, seed, max_hours):
    if rung not in rungs: raise ValueError(f"RUNG must be one of {list(rungs)}")
    preset, extra_train_args, extra_audit_args = rungs[rung]
    if preset and not (repo / "hw" / "presets" / f"{preset}.json").is_file():
        raise FileNotFoundError(f"Rung {rung} requires missing HW preset: {preset} (expected hw/presets/{preset}.json)")
    run_dir = Path(OUT_DIR) / f"{rung}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lr = float(os.getenv("KNB_LR", "0.007069359" if rung == "R0" else "0.03"))
    cmd = [sys.executable, "dagger-nuance-distillation-kirchhoffnet.py",
     "--canonical-dataset", DATA_CANONICAL, "--phase-a-epochs", str(EPOCHS),
     "--kn-num-stages", "7", "--kn-num-hidden", "11", "--kn-small-world-k", "2", "--kn-small-world-p", "0.2", "--kn-vca-rank", "3",
     "--kn-x-max", "4", "--kn-gm-max", "4.241970", "--kn-isat-max", "16" if preset else "28.68855",
     "--kn-mapper-lr-scale", "1", "--kn-struct-lr-scale", "4", "--kn-dyn-lr-scale", "1",
     "--lr", str(lr), "--weight-decay", "0.006087302", "--batch-size", str(BATCH_SIZE), "--earlystop-eval-every", "5",
     "--phase-a-validity-weight", "0.3", "--phase-a-validity-ramp-start", "10", "--phase-a-validity-ramp-epochs", "30",
     "--phase-a-mlp-weight", "1", "--phase-a-fwd-weight", "1", "--phase-a-power-weight", "0.0005", "--phase-a-power-norm", "train_mean",
     "--kn-readout", "shared-x2", "--kn-learnable-clip-sharpness", "--kn-gln-rails", "--kn-gln-B", "4", "--kn-gln-rank", "2", "--kn-gln-families", "boundary,readout",
     "--t-span", "4.660583", "--boundary-fan-out", '{"0": [0, 4], "1": [1, 5], "2": [2, 6], "3": [3, 7]}',
     "--phase-a-mlp-teacher-ckpt", str(TEACHER_CKPT),
     "--teacher-dir", TEACHER_DIR, "--data-dir", CSV_DIR, "--device", "cuda" if torch.cuda.is_available() else "cpu",
     "--compile-mode", COMPILE, "--seed", str(seed), "--output", str(run_dir)]
    if max_hours > 0: cmd += ["--max-hours", str(max_hours)]
    if rung != "R0": cmd += ["--kn-steps-per-stage", str(STEPS_PER_STAGE)]
    if preset: cmd += ["--hw-preset", preset]
    cmd += extra_train_args
    if SMOKE: cmd += ["--phase-a-sample-limit", "32"]
    resume_path = ""
    if RESUME.strip().lower() == "auto":
        local = run_dir / "phase_a_last.pt"
        if local.is_file():
            resume_path = str(local)
            print("resuming from:", resume_path)
            _warn_resume_epoch(resume_path)
        else:
            cands = find_phase_a_checkpoints(RESUME_SEARCH_ROOT, rung, seed)
            if not cands:
                print(f"KNB_RESUME=auto: no phase_a_last.pt in {run_dir} or under {RESUME_SEARCH_ROOT} for {rung}_seed{seed}")
            else:
                if len(cands) > 1:
                    print("multiple phase_a_last.pt candidates (newest first):")
                    for cand in cands: print(" ", cand, "mtime", cand.stat().st_mtime)
                chosen = cands[0]
                print("chosen external checkpoint:", chosen)
                _warn_resume_epoch(chosen)
                _check_external_hw(chosen, preset)
                shutil.copy2(chosen, local)
                resume_path = str(local)
                print("resuming from:", resume_path)
    elif RESUME.strip():
        resume_path = RESUME.strip()
        print("resuming from:", resume_path)
        try: _warn_resume_epoch(resume_path)
        except Exception as exc: print("WARNING: could not read resume checkpoint epoch:", exc)
    if resume_path: cmd += ["--resume", resume_path]
    log_path = run_dir / "train.log"
    with open(log_path, "a", buffering=1) as log:
        proc = subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end=""); log.write(line)
        code = proc.wait()
    if code: raise subprocess.CalledProcessError(code, cmd)
    print("finished", datetime.now().isoformat(), run_dir)
    return run_dir
'''),
cell("code", '''# Evaluate each best model against the canonical 10% failure rule.
import json, csv, math, traceback

def evaluate_one(rung, seed, run_dir):
    history_file = run_dir / "phase_a_history.json"
    hist = json.loads(history_file.read_text())
    if hist.get("stopped_by_time_budget"):
        print(f"NOTE: stopped cleanly at wall-clock budget after {hist.get('completed_epochs')}/{EPOCHS} epochs; set KNB_RESUME='auto' (or path to {run_dir / 'phase_a_last.pt'}) to continue.")
    final = hist["final"]
    for split in ("train", "val", "test"):
        rate = final[split]["failure_rate"]
        print(split, f"failure rate at DEGRADE_REL_THRESHOLD=10%: {rate*100:.3f}%")
        assert math.isfinite(rate), f"{split} evaluation is non-finite"
    best = run_dir / "phase_a_best.pt"
    if preset:
        audit = [sys.executable, "-m", "hw.audit", "--checkpoint", str(best), "--kn-isat-max", "16", "--kn-gm-max", "4.241970", "--kn-steps-per-stage", str(STEPS_PER_STAGE), "--canonical", DATA_CANONICAL, "--json", str(run_dir / "hw_audit.json"), *extra_audit_args]
        subprocess.run(audit, cwd=repo, check=True)
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        h = hist["history"]
        for key in ("train_loss", "val_loss", "val_failure_rate"):
            ep = np.asarray(h["epoch"], dtype=float)
            y = np.asarray(h[key], dtype=float)
            finite = np.isfinite(ep) & np.isfinite(y)
            plt.figure(); plt.plot(ep[finite], y[finite]); plt.xlabel("epoch"); plt.ylabel(key); plt.grid(True)
            plt.savefig(run_dir / f"{key}.png", dpi=140, bbox_inches="tight"); plt.close()
    except Exception as exc: print("plot warning", exc)
    result = {"rung": rung, "seed": seed, "lr": float(os.getenv("KNB_LR", "0.007069359" if rung == "R0" else "0.03")), "epochs": EPOCHS, **{f"{s}_failure": final[s]["failure_rate"] for s in ("train", "val", "test")}, "checkpoint": str(best)}
    csv_path = Path(OUT_DIR) / "results.csv"
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result))
        if csv_path.stat().st_size == 0: writer.writeheader()
        writer.writerow(result)
    print(result)
    return result

queue = parse_runs(RUNS, RUNG, SEED)
queue_status = []
for rung, seed in queue:
    ok, mh = item_budget(MAX_HOURS, SESSION_HOURS, (time.time() - SESSION_T0) / 3600.0, 0.25, MIN_RUN_HOURS)
    if not ok:
        print(f"Skipping {rung}:{seed}: less than {MIN_RUN_HOURS} hours remain before session reserve")
        queue_status.append({"rung": rung, "seed": seed, "status": "skipped", "run_dir": None, "error": "insufficient session budget"})
        continue
    if MAX_HOURS <= 0 and not RUNS.strip(): mh = 0
    try:
        run_dir = train_one(rung, seed, mh)
        res = evaluate_one(rung, seed, run_dir)
        queue_status.append({"rung": rung, "seed": seed, "status": "ok", "run_dir": run_dir, "result": res, "error": ""})
    except Exception as exc:
        print(traceback.format_exc())
        queue_status.append({"rung": rung, "seed": seed, "status": "failed", "run_dir": Path(OUT_DIR) / f"{rung}_seed{seed}", "error": str(exc)})

print("rung seed status completed_epochs val_failure test_failure")
for item in queue_status:
    run_dir = item["run_dir"]
    history_file = run_dir / "phase_a_history.json" if run_dir else None
    epochs_done = "-"
    val_failure = test_failure = "-"
    if history_file and history_file.is_file():
        try:
            summary_hist = json.loads(history_file.read_text())
            epochs_done = summary_hist.get("completed_epochs", "-")
            final_summary = summary_hist.get("final", {})
            val_failure = final_summary.get("val", {}).get("failure_rate", "-")
            test_failure = final_summary.get("test", {}).get("failure_rate", "-")
        except Exception: pass
    print(item["rung"], item["seed"], item["status"], epochs_done, val_failure, test_failure)
'''),
cell("code", '''# Optional toy ablation is deliberately isolated from the CTLE ladder.
if RUN_TOY_ABLATION:
    ablation_dir = Path(OUT_DIR) / "toy_ablation"
    seeds = int(os.getenv("KNB_TOY_SEEDS", "10"))
    steps = int(os.getenv("KNB_TOY_STEPS", "400"))
    jobs = int(os.getenv("KNB_TOY_JOBS", str(max(1, min(32, (os.cpu_count() or 2) // 2)))))
    subprocess.check_call([sys.executable, str(repo / "scripts/hw_toy_ablation.py"),
        "--seeds", str(seeds), "--steps", str(steps), "--jobs", str(jobs),
        "--threads-per-job", "1", "--out-dir", str(ablation_dir)], cwd=repo)
    print("toy ablation reports:", ablation_dir / "toy_ablation_summary.md")
'''),
cell("code", '''# Downloadable artifact for Kaggle Output / persistence.
archive = shutil.make_archive(str(Path(OUT_DIR).resolve()), "zip", root_dir=OUT_DIR)
print("results archive:", archive)
'''),
cell("code", '''# Surface queue failures only after the artifact ZIP has been created.
failed = [item for item in queue_status if item["status"] == "failed"]
if failed:
    details = "; ".join(f"{item['rung']}:{item['seed']} ({item['error']})" for item in failed)
    raise RuntimeError("Queued runs failed: " + details)
''')]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUT)
