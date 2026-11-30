#!/usr/bin/env bash
# Rerun F2 final (u, lr 1e-2, 400 ep, seeds 0-2) and margin Pareto (200 ep) with per-job
# checkpoints: the original runs shared the default checkpoint path, so their test-split
# numbers are invalid (lead, 2026-11-30).
cd "$(dirname "$0")/.."
mkdir -p runs/f2_rerun
common="--dataset friedman2 --target-params 1069 --lr 1e-2 --readout u --skip --batch 512 --grad ift-dense --threads 1"
for s in 0 1 2; do
  OMP_NUM_THREADS=1 nohup venv/bin/python -m cmos_mondeq.train $common --margin 0.02 --epochs 400 --seed $s \
    --checkpoint runs/f2_rerun/u_lr01_seed$s.pt > runs/f2_rerun/u_lr01_seed$s.log 2>&1 &
done
for m in 0.005 0.01 0.02 0.05 0.1 0.2 0.5; do
  OMP_NUM_THREADS=1 nohup venv/bin/python -m cmos_mondeq.train $common --margin $m --epochs 200 --seed 0 \
    --checkpoint runs/f2_rerun/pareto_m$m.pt > runs/f2_rerun/pareto_m$m.log 2>&1 &
done
