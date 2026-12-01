"""Equal-budget digital baselines for the equilibrium benchmarks (lms_eq, lasso, heat1d).

Per dataset (run as separate processes, 4 threads each):
    python bench/baselines_equilibrium.py --dataset lms_eq --threads 4
    python bench/baselines_equilibrium.py --dataset lasso --threads 4
    python bench/baselines_equilibrium.py --dataset heat1d --threads 4
Then assemble the final file:
    python bench/baselines_equilibrium.py --merge

Each dataset job writes a partial JSON to /tmp/eqb_parts/<dataset>.json. The merge
step writes bench/results/equilibrium_baselines.json.

Contents per dataset:
  * equal-parameter MLPs (1 and 2 hidden layers) matched to CMOSMonDEQ(d, n, out)
    parameter counts for n in {16, 32, 64}; seed-0 selection over lr x activation,
    then seeds 1 and 2 for the selected config;
  * ridge regression on raw inputs (closed form, lambda picked on validation);
  * lasso only: LISTA-K (K in {5, 10, 20}) initialised from ISTA with step 1/L;
  * mismatch robustness of the selected n=32-budget MLP: lognormal multiplicative
    mismatch, 20 dies, before and after a per-die ridge refit of the last layer.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BENCH))
from datasets import load, rmse_raw  # noqa: E402
from cmos_mondeq.model import CMOSMonDEQ  # noqa: E402

OUT = BENCH / "results" / "equilibrium_baselines.json"
PARTS = Path("/tmp/eqb_parts")
EQ_DATASETS = ("lms_eq", "lasso", "heat1d")
OUT_DIM = {"lms_eq": 1, "lasso": 32, "heat1d": 16}
CMOS_N = (16, 32, 64)
BATCH = 256
WD = 1e-4
EPOCHS = 300
MLP_GRID = [{"act": a, "lr": lr} for a in ("tanh", "silu") for lr in (0.003, 0.01)]
LISTA_KS = (5, 10, 20)
LISTA_GRID = [{"lr": lr} for lr in (0.003, 0.01)]
LAM = 0.1
MISMATCH_SIGMAS = (0.07, 0.116, 0.15, 0.20)
DIES = 20
REFIT_N = 512
REFIT_LAM = 1e-2
RIDGE_LAMS = (1e-6, 1e-3, 1e-1, 1e1, 1e3)


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def save_part(name, part):
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / f"{name}.json").write_text(json.dumps(part, indent=2, default=_jsonable) + "\n")


# ---------------------------------------------------------------- data helpers
DATA_KEYS = ("X_train", "X_val", "X_test", "X_test_ood", "y_train", "y_val", "y_test", "y_test_ood")


def prep(raw):
    D = {}
    for k in DATA_KEYS:
        if k in raw:
            v = raw[k].float()
            D[k] = v[:, None] if v.ndim == 1 else v
    D["stats"] = raw["stats"]
    return D


def splits_for(name):
    s = [("val", "X_val", "y_val"), ("test", "X_test", "y_test")]
    if name == "heat1d":
        s.append(("test_ood", "X_test_ood", "y_test_ood"))
    return s


@torch.no_grad()
def evaluate(predict, D, name, splits):
    """predict(x) -> normalized prediction (B, out). Returns metrics per split."""
    stats = D["stats"]
    ys, ym = float(stats["y_std"]), float(stats["y_mean"])
    out = {}
    for tag, xk, yk in splits:
        P = predict(D[xk])
        Y = D[yk]
        rec = {
            "rmse_norm": float(torch.sqrt(torch.mean((P - Y) ** 2))),
            "rmse_raw": float(rmse_raw(P, Y, stats)),
        }
        if name == "lms_eq":
            Pr = P * ys + ym
            Yr = Y * ys + ym
            rec["ser"] = float(torch.mean((torch.sign(Pr) != torch.sign(Yr)).float()))
        out[tag] = rec
    return out


def aggregate(runs):
    out = {}
    for tag in runs[0]["metrics"]:
        out[tag] = {}
        for k in runs[0]["metrics"][tag]:
            v = np.array([r["metrics"][tag][k] for r in runs], dtype=float)
            out[tag][k] = {"mean": float(v.mean()), "std": float(v.std()), "per_seed": v.tolist()}
    return out


def die_stats(recs):
    out = {}
    for tag in recs[0]:
        out[tag] = {}
        for k in recs[0][tag]:
            v = np.array([r[tag][k] for r in recs], dtype=float)
            out[tag][k] = {
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "worst": float(v.max()),
                "std": float(v.std()),
                "per_die": v.tolist(),
            }
    return out


# ---------------------------------------------------------------- models
def mlp_count(d, widths, out):
    total, prev = 0, d
    for w in list(widths) + [out]:
        total += prev * w + w
        prev = w
    return total


def cmos_params(d, n, out):
    m = CMOSMonDEQ(d, n, out)
    return sum(p.numel() for p in m.parameters())


def matched_archs(d, out, target):
    h1 = min(range(1, 5000), key=lambda h: abs(mlp_count(d, [h], out) - target))
    h2 = min(range(1, 2000), key=lambda h: abs(mlp_count(d, [h, h], out) - target))
    res = {}
    for key, w in (("1x", [h1]), ("2x", [h2, h2])):
        c = mlp_count(d, w, out)
        res[key] = {"widths": w, "params": c, "rel_err": abs(c - target) / target}
    return res


def build_mlp(widths, d, out, act):
    layers, prev = [], d
    for w in widths:
        layers += [nn.Linear(prev, w), nn.Tanh() if act == "tanh" else nn.SiLU()]
        prev = w
    layers.append(nn.Linear(prev, out))
    return nn.Sequential(*layers)


class LISTA(nn.Module):
    """Gregor-LeCun LISTA: z_{k+1} = soft(W_e x + S z_k, theta_k).

    W_e and S are shared across layers, thresholds are untied. Initialised from ISTA
    with step 1/L, so K layers at init equal ista(x, A, LAM, K) with z_0 = 0.
    """

    def __init__(self, A, K, lam):
        super().__init__()
        A = torch.as_tensor(A, dtype=torch.float64)
        step = 1.0 / float(torch.linalg.matrix_norm(A, ord=2) ** 2)
        self.K = K
        self.We = nn.Parameter((step * A.T).float().clone())
        self.S = nn.Parameter((torch.eye(A.shape[1], dtype=torch.float64) - step * (A.T @ A)).float().clone())
        self.th = nn.Parameter(torch.full((K,), step * lam))

    def forward(self, x):
        xw = x @ self.We.T
        z = torch.zeros(x.shape[0], self.S.shape[0], dtype=x.dtype)
        for k in range(self.K):
            v = xw + z @ self.S.T
            t = self.th[k].abs()
            z = torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)
        return z


# ---------------------------------------------------------------- training
def train(module, fwd, D, lr, seed, epochs):
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator().manual_seed(seed)
    X, Y = D["X_train"], D["y_train"]
    N = X.shape[0]
    for _ in range(epochs):
        module.train()
        perm = torch.randperm(N, generator=gen)
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.huber_loss(fwd(module, X[idx]), Y[idx], delta=1.0)
            loss.backward()
            opt.step()
        sched.step()
    module.eval()


def run_one(D, name, make, cfg, seed):
    t0 = time.time()
    mod, fwd = make(cfg, seed)
    params = sum(p.numel() for p in mod.parameters())
    train(mod, fwd, D, cfg["lr"], seed, EPOCHS)
    metrics = evaluate(lambda x: fwd(mod, x), D, name, splits_for(name))
    rec = {"config": cfg, "seed": seed, "params": params, "metrics": metrics,
           "time_s": round(time.time() - t0, 1)}
    print(name, cfg, "seed", seed, "params", params,
          "val", round(metrics["val"]["rmse_norm"], 5),
          "test", round(metrics["test"]["rmse_norm"], 5), f"{rec['time_s']}s", flush=True)
    return rec, mod


def select_and_run(D, name, make, cands):
    tuning, mods = [], []
    for cfg in cands:
        rec, mod = run_one(D, name, make, cfg, 0)
        tuning.append(rec)
        mods.append(mod)
    bi = min(range(len(tuning)), key=lambda i: tuning[i]["metrics"]["val"]["rmse_norm"])
    runs = [tuning[bi]]
    for s in (1, 2):
        rec, _ = run_one(D, name, make, tuning[bi]["config"], s)
        runs.append(rec)
    result = {"selected": tuning[bi]["config"], "tuning_seed0": tuning, "runs": runs,
              "summary": aggregate(runs)}
    return result, mods[bi]


def mlp_factory(d, out, widths):
    def make(cfg, seed):
        torch.manual_seed(seed)
        m = build_mlp(widths, d, out, cfg["act"])
        return m, (lambda mod, x: mod(x))
    return make


# ---------------------------------------------------------------- ridge
def ridge(D, name):
    X = D["X_train"].double()
    Y = D["y_train"].double()
    mu, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu, Y - ym
    G, c = Xc.T @ Xc, Xc.T @ Yc
    d = X.shape[1]
    best = None
    for lam in RIDGE_LAMS:
        W = torch.linalg.solve(G + lam * torch.eye(d, dtype=torch.float64), c)
        b = ym - mu @ W
        pred = lambda x, W=W, b=b: (x.double() @ W + b).float()
        m = evaluate(pred, D, name, splits_for(name))
        if best is None or m["val"]["rmse_norm"] < best["metrics"]["val"]["rmse_norm"]:
            best = {"lambda": lam, "metrics": m}
    print(name, "ridge", best["lambda"], best["metrics"]["test"], flush=True)
    return best


# ---------------------------------------------------------------- mismatch
@torch.no_grad()
def refit_last(module, Xr, Yr, lam=REFIT_LAM):
    layers = list(module)
    h = Xr
    for layer in layers[:-1]:
        h = layer(h)
    Hb = torch.cat([h, torch.ones(h.shape[0], 1)], 1).double()
    beta = torch.linalg.solve(Hb.T @ Hb + lam * torch.eye(Hb.shape[1], dtype=torch.float64),
                              Hb.T @ Yr.double())
    last = layers[-1]
    last.weight.copy_(beta[:-1].T.float())
    last.bias.copy_(beta[-1].float())


def mismatch(D, name, module):
    base = {k: v.detach().clone() for k, v in module.state_dict().items()}
    splits = [s for s in splits_for(name) if s[0] != "val"]
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(D["X_train"].shape[0], generator=g)[:REFIT_N]
    Xr, Yr = D["X_train"][idx], D["y_train"][idx]
    nominal = evaluate(lambda x: module(x), D, name, splits)
    out = {"nominal": nominal, "results": {}}
    for sigma in MISMATCH_SIGMAS:
        out["results"][str(sigma)] = {}
        for mode in ("weights", "weights+biases"):
            before, after = [], []
            for die in range(DIES):
                module.load_state_dict(base)
                gen = torch.Generator().manual_seed(die)
                with torch.no_grad():
                    for k, p in module.named_parameters():
                        if k.endswith("weight") or mode == "weights+biases":
                            p.mul_(torch.exp(sigma * torch.randn(p.shape, generator=gen)))
                before.append(evaluate(lambda x: module(x), D, name, splits))
                refit_last(module, Xr, Yr)
                after.append(evaluate(lambda x: module(x), D, name, splits))
            out["results"][str(sigma)][mode] = {"before": die_stats(before), "after": die_stats(after)}
            print(name, "mismatch", sigma, mode,
                  "before", round(out["results"][str(sigma)][mode]["before"]["test"]["rmse_raw"]["mean"], 4),
                  "after", round(out["results"][str(sigma)][mode]["after"]["test"]["rmse_raw"]["mean"], 4),
                  flush=True)
    module.load_state_dict(base)
    return out


# ---------------------------------------------------------------- LISTA
def lista_job(D, raw):
    A = raw["A"]
    ym, ys = float(D["stats"]["y_mean"]), float(D["stats"]["y_std"])
    out = {}
    for K in LISTA_KS:
        def make(cfg, seed, K=K):
            mod = LISTA(A, K, LAM)
            return mod, (lambda m, x: (m(x) - ym) / ys)
        init_mod = LISTA(A, K, LAM)
        init_metrics = evaluate(lambda x: (init_mod(x) - ym) / ys, D, "lasso", splits_for("lasso"))
        params = sum(p.numel() for p in init_mod.parameters())
        res, _ = select_and_run(D, "lasso", make, [dict(c, K=K) for c in LISTA_GRID])
        res.update({"K": K, "params": params, "init_ista_equivalent": init_metrics})
        out[f"K{K}"] = res
        print("LISTA K", K, "params", params, "selected", res["selected"],
              "test raw", res["summary"]["test"]["rmse_raw"]["mean"], flush=True)
    return out


# ---------------------------------------------------------------- jobs
def dataset_job(name, threads, epochs):
    global EPOCHS
    EPOCHS = epochs
    torch.set_num_threads(threads)
    raw = load(name)
    D = prep(raw)
    d = D["X_train"].shape[1]
    out = OUT_DIM[name]
    part = {"dataset": name, "d": d, "out": out, "epochs": EPOCHS, "batch": BATCH,
            "weight_decay": WD, "mlp": {}}
    part["ridge"] = ridge(D, name)
    save_part(name, part)

    mod32 = {}
    for n in CMOS_N:
        target = cmos_params(d, n, out)
        archs = matched_archs(d, out, target)
        part["mlp"][str(n)] = {"cmos_params": target}
        for key in ("1x", "2x"):
            widths = archs[key]["widths"]
            res, mod = select_and_run(D, name, mlp_factory(d, out, widths), MLP_GRID)
            res.update({"widths": widths, "params": archs[key]["params"], "rel_err": archs[key]["rel_err"]})
            part["mlp"][str(n)][key] = res
            if n == 32:
                mod32[key] = (mod, res)
            save_part(name, part)
            print(name, "n", n, key, widths, "params", archs[key]["params"],
                  "rel_err", round(archs[key]["rel_err"], 4), flush=True)

    key = min(("1x", "2x"), key=lambda k: mod32[k][1]["runs"][0]["metrics"]["val"]["rmse_norm"])
    mod, res = mod32[key]
    mm = mismatch(D, name, mod)
    part["mismatch"] = {"model": key, "widths": res["widths"], "selected": res["selected"],
                        "params": res["params"], **mm}
    save_part(name, part)
    print(name, "mismatch done, model", key, flush=True)

    if name == "lasso":
        part["lista"] = lista_job(D, raw)
        save_part(name, part)
    print(name, "complete", flush=True)


def merge():
    manifest = json.loads((BENCH / "data" / "manifest.json").read_text())["datasets"]
    out = {
        "protocol": {
            "optimizer": "AdamW, weight_decay 1e-4",
            "schedule": "cosine to zero over the run",
            "loss": "Huber(delta=1) on normalized targets",
            "batch": BATCH,
            "selection": "seed-0 validation normalized RMSE over MLP lr {0.003,0.01} x act {tanh,SiLU}; LISTA lr {0.003,0.01}",
            "seeds": [0, 1, 2],
            "mismatch": "exp(sigma*N(0,1)) per entry, 20 dies, test RMSE before and after last-layer ridge refit on 512 train samples (lambda 1e-2)",
        },
        "datasets": {},
        "reference": {},
    }
    for name in EQ_DATASETS:
        p = PARTS / f"{name}.json"
        if p.exists():
            out["datasets"][name] = json.loads(p.read_text())
    lm = manifest["lms_eq"]["baselines"]
    out["reference"]["lms_eq"] = {"unequalized": lm["unequalized"], "wiener": lm["wiener"], "lms": lm["lms"]}
    out["reference"]["lasso"] = manifest["lasso"]["baselines"]
    OUT.write_text(json.dumps(out, indent=2, default=_jsonable) + "\n")
    print("wrote", OUT, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=EQ_DATASETS)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge()
        return
    if args.dataset is None:
        ap.error("--dataset or --merge is required")
    dataset_job(args.dataset, args.threads, args.epochs)


if __name__ == "__main__":
    main()
