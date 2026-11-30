#!/usr/bin/env bash
# Mismatch-aware Friedman2 training at layout-realistic sigmas (lead, 2026-11-30).
# sigma 0.035 ~ interdigitated multi-finger weak-inversion mirror; 0.07 ~ single-finger, adj off; 0.14 = PDK default 3 um^2.
cd "$(dirname "$0")/.."
mkdir -p runs/mm_sigma
for sig in 0.035 0.07 0.14; do
  for m in 0.05 0.1; do
    tag=s${sig}_m${m}
    OMP_NUM_THREADS=1 nohup venv/bin/python -m cmos_mondeq.train --dataset friedman2 --target-params 1069 \
      --lr 1e-2 --readout u --skip --batch 512 --epochs 300 --seed 0 --grad ift-dense --threads 1 \
      --margin $m --mismatch-sigma $sig --mismatch-train --checkpoint runs/mm_sigma/$tag.pt > runs/mm_sigma/$tag.log 2>&1 &
  done
done
