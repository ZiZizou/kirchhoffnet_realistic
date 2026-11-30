#!/usr/bin/env bash
# 20-die MC (test split) of the sigma-matched mismatch-aware checkpoints at
# sigma_gm in {3.5, 7, 11.6, 14}% (eval_mismatch multiplies a 0.10 base by the scale).
cd "$(dirname "$0")/../.."
mkdir -p runs/mm_sigma/mc
for c in "$@"; do
  OMP_NUM_THREADS=1 nohup venv/bin/python -m cmos_mondeq.eval_mismatch --checkpoint runs/mm_sigma/$c.pt \
    --dies 20 --sigma-scale 0.35 0.7 1.16 1.4 --split test --threads 1 \
    --json runs/mm_sigma/mc/$c.json > runs/mm_sigma/mc/$c.log 2>&1 &
done
