# Friedman2 monDEQ results (focused experiment)

**Status: experiments still running; this is an interim record, not the final comparison.** The nine-seed runs and seven-point margin sweep are launched/queued under `runs/f2_final/`. Populate the final aggregate cells only after every log ends with `final_evaluation`; do not interpret incomplete logs as 400/200-epoch results.

## Experiment plan and current status

All jobs use `friedman2`, target budget 1,069 parameters, batch 512, `ift-dense`, one thread. Main runs are 400 epochs, seeds 0/1/2, margin 0.02, skip enabled. The margin sweep uses 200 epochs, seed 0, LR 0.01, readout `u`, skip enabled.

| Configuration | Params | Seeds / epochs | Val raw / normalized RMSE (mean ± SD) | Test raw / normalized RMSE (mean ± SD) | Best epoch | Max cap hits | Max forward Newton iters | Minimum structural margin | Wall time |
|---|---:|---|---|---|---|---:|---:|---:|---|
| LR .01, readout u, skip | 1,069 target | 0,1,2 / 400 | pending | pending | pending | pending | pending | pending | pending |
| LR .01, readout uz, skip | 1,069 target | 0,1,2 / 400 | pending | pending | pending | pending | pending | pending | pending |
| LR .02, readout u, skip | 1,069 target | 0,1,2 / 400 | pending | pending | pending | pending | pending | pending | pending |

Requested raw and normalized test metrics are only available after final evaluation. The training log's per-epoch validation records are not a substitute for test metrics.

### Margin Pareto (accuracy vs certified margin)

All runs below are scheduled through a monitor that respects the shared limit of ten concurrent training processes. Report each run's best validation raw RMSE, corresponding normalized validation RMSE, actual minimum structural margin, cap hits, forward iteration maximum, and elapsed time after completion.

| Requested margin | Best val raw / normalized RMSE | Minimum structural margin | Max cap hits | Max forward Newton iters | Wall time |
|---:|---|---:|---:|---:|---:|
| .005 | pending | pending | pending | pending | pending |
| .01 | pending | pending | pending | pending | pending |
| .02 | pending | pending | pending | pending | pending |
| .05 | pending | pending | pending | pending | pending |
| .1 | pending | pending | pending | pending | pending |
| .2 | pending | pending | pending | pending | pending |
| .5 | pending | pending | pending | pending | pending |

## Interim context (earlier runs; not the current-seed aggregate)

Prior 100-epoch Friedman2 sweep at approximately 1,055 parameters (hidden 21) found best validation raw RMSE 1.030 for LR .01 / margin .02 / readout `u` / skip, with raw test RMSE 1.103 reported for that run. Related validation results were 1.139 (`uz`, margin .02), 1.142 (`uz`, margin .05), and 1.171 (`uz`, margin .02, no skip). Margin .2 runs were substantially worse (about 1.67–2.4). Higher LR and smaller margin helped in that limited sweep; solver cap hits were zero and forward Newton iterations were at most 13.

| Comparator | Params | Reported RMSE | Scale / caveat |
|---|---:|---:|---|
| HR-KNet, paper Table I | 1,069 | 1.2718 | Table I scale convention is unclear; comparison may not be raw-unit aligned. |
| MLP, earlier repository benchmark | 1,069 | 8.53 validation | Under-tuned; not a fair optimized baseline. |
| MLP, larger earlier benchmark | 6,763 | 4.89 validation | Larger than target budget and also under-tuned. |

Do not claim a definitive win over HR-KNet until scale and split protocols are aligned. This study uses one Friedman2 split and only three seeds (and the Pareto sweep is one seed), limiting generalization. The MLP points are explicitly under-tuned. Table I's 1.2718 units are believed to be raw validation RMSE but the paper table does not specify units unambiguously.

## Log locations / completion checklist

Main logs: `runs/f2_final/u_lr01_seed{0,1,2}.log`, `runs/f2_final/uz_lr01_seed{0,1,2}.log`, and `runs/f2_final/u_lr02_seed{0,1,2}.log`. Pareto logs: `runs/f2_final/pareto_m{tag}.log`, with decimal points replaced by `p` (for example `pareto_m0p005.log`). The orchestration log is `runs/f2_final/pareto_driver.log`.

Before publishing final numbers, confirm all expected logs contain a `final_evaluation` record; compute per-seed best validation epoch and across-seed mean ± sample SD; collect test raw/normalized values, parameter count, cap-hit maximum, forward-iteration maximum, minimum recorded structural margin and wall-clock duration. Preserve the run logs/checkpoints; do not commit checkpoint files.
