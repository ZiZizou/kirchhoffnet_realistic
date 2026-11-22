# DEQ branch notes

Branch `deq-experiments` (checkout: `~/Documents/DEQ_experiments`).

- `deq_solver.py` and `deq_diagnostics.py` were deleted from `simplified` in
  commit 7b34b60. They are restored here from `7b34b60^` so that the imports in
  `differential_stage.py` (line ~2218), `train_script.py` (line ~237) and the
  5 call sites in `test_smoke.py` resolve.
- `origin/deq` holds the older DEQ lineage: merge-base with `simplified` is
  2dae9fd, plus 52 commits from 2026-06-18 to 2026-07-04. See
  `docs/analysis/experiments_deq_audit.md` for the audit of that lineage, the
  notebooks, the DEQ formulation and why it did not converge (only the last
  stage trained).
- `torchdeq` is NOT installed in the venv; the restored solver is only
  smoke-tested (import level).
- `artifacts/` (untracked, in `.gitignore`) holds the trained DEQ run output
  from `trained_knet/deq/` and `realizable-kirchhoffnet_deq_run.ipynb`.
