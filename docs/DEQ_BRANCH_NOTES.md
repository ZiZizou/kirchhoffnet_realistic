# DEQ branch notes

Branch `deq-experiments` (checkout: `~/Documents/DEQ_experiments`).

- `deq_solver.py` and `deq_diagnostics.py` were deleted from `simplified` in
  commit 7b34b60. They are restored here from `7b34b60^` so that the imports in
  `differential_stage.py` (line ~2218), `train_script.py` (line ~237) and the
  5 call sites in `test_smoke.py` resolve.
- `origin/deq` holds the older DEQ lineage. Its merge-base with `simplified`
  is 2dae9fd (2026-07-03); `origin/deq` itself is only 1 commit beyond that
  (c463039, 2026-07-04, "Added friedman presets to train_script.py"), and
  `simplified` is 190 commits beyond it. The DEQ-era history (the 52 commits of
  2026-06-18 to 07-04 cited in `docs/analysis/experiments_deq_audit.md`; `git
  log --since=2026-06-18 --until=2026-07-05 origin/deq` shows 48 by date) sits
  in the shared ancestry of both branches. The audit also covers the notebooks,
  the DEQ formulation and why it did not converge (only the last stage trained).
- `torchdeq` is NOT installed in the venv; the restored solver is only
  smoke-tested (import level).
- `artifacts/` (untracked, in `.gitignore`) holds the trained DEQ run output
  from `trained_knet/deq/` and `realizable-kirchhoffnet_deq_run.ipynb`.
