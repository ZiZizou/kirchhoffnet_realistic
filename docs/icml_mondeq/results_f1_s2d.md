# CMOS monDEQ focused results: Friedman1 and smooth2d

**Status: preliminary; sweeps are running.** All training rows below use seed 0, batch 512, `ift-dense`, skip enabled. Target architecture selected by the CLI's 2% tolerance. One-epoch timing probes ran concurrently, so timings are indicative and affected by contention. A narrowed sweep (lr 0.01/0.02 × readout u/uz, margin 0.02) was chosen because the 100-epoch full 3×3×2 sweep would be much longer than the ~2.5-hour budget. Full logs/checkpoints live under `runs/friedman1_sweep/` and `runs/smooth2d_sweep/`; driver log: `runs/f1_s2d_driver.log`.

## One-epoch timing probes

| Dataset | Threads | Parameters | sec/epoch | Val RMSE raw (probe) | Test RMSE raw (probe) |
|---|---:|---:|---:|---:|---:|
| Friedman1 | 1 | 7,307 (target 7,267) | 11.99 | 1.6698 | pending / probe did not finish before timeout |
| Friedman1 | 2 | 7,307 (target 7,267) | 7.27 | 1.6698 | 1.6765 |
| smooth2d | 1 | 8,063 (target 8,088) | 12.88 | 0.06450 | pending / probe did not finish before timeout |
| smooth2d | 2 | 8,063 (target 8,088) | 7.40 | 0.06450 | 0.06535 |

Two threads were faster in these contended probes; the main sweep uses one thread per training process to stay within the CPU budget.

## Narrowed sweep progress

The model prints validation metrics each epoch; final test metrics are in each log's `final_evaluation` JSON object. At the time of writing, only first-epoch/early progress is available; do not interpret these as converged comparisons. The best entries in each dataset are selected by lowest validation raw RMSE after runs complete.

| Dataset | lr | margin | readout | Params | Best epoch | Val raw / normalized | Test raw / normalized | Max cap hits | Max Newton fwd iters | Min structural margin | sec/epoch |
|---|---:|---:|---|---:|---:|---|---|---:|---:|---:|---:|
| Friedman1 | 0.01 | 0.02 | u | 7,307 | in progress | 1.5749 / 0.3166 (epoch 1 so far) | pending | 0 so far | 9 so far | 0.0200 so far | ~7-12 |
| Friedman1 | 0.01 | 0.02 | uz | 7,267 | in progress | 2.3618 / 0.4748 (epoch 0 so far) | pending | 0 so far | 9 so far | 0.0200 so far | pending |
| Friedman1 | 0.02 | 0.02 | u | 7,307 | in progress | 2.3026 / 0.4628 (epoch 0 so far) | pending | 0 so far | 9 so far | 0.0200 so far | pending |
| Friedman1 | 0.02 | 0.02 | uz | 7,267 | in progress | pending | pending | pending | pending | pending | pending |
| smooth2d | 0.01 | 0.02 | u | 8,063 | in progress | 0.06450 / 0.22394 (epoch 0 so far) | pending | 0 so far | 10 so far | 0.0200 so far | ~7-13 |
| smooth2d | 0.01 | 0.02 | uz | 8,088 | in progress | 0.05778 / 0.20062 (epoch 0 so far) | pending | 0 so far | 10 so far | 0.0200 so far | pending |
| smooth2d | 0.02 | 0.02 | u | 8,063 | in progress | 0.08810 / 0.30589 (epoch 0 so far) | pending | 0 so far | 10 so far | 0.0200 so far | pending |
| smooth2d | 0.02 | 0.02 | uz | 8,088 | in progress | 0.07248 / 0.25166 (epoch 0 so far) | pending | 0 so far | 11 so far | 0.0200 so far | pending |

`ift-gmres` speed comparison and 400-epoch, three-seed extensions are not complete. Run completion remains necessary before treating any row as final.

## Baseline context

| Dataset | HR-KNet reference | MLP reference | Current monDEQ |
|---|---|---|---|
| Friedman1 | 7,267 params; raw validation RMSE 0.1406 | 6,821 params; raw validation RMSE 0.186 (400 epochs), 0.134 (800 epochs) | Preliminary; see table above |
| smooth2d / Franke | 8,088 params; raw validation RMSE 0.0018 | 9,937 params; raw validation RMSE 0.00628 | Preliminary; see table above |

References are the supplied HR-KNet/MLP baseline figures. Their validation protocol is assumed to match; confirm before publication. Raw RMSE values should be compared only to raw RMSE values, not normalized RMSE.
