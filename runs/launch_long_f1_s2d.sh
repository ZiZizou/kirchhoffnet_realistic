#!/usr/bin/env bash
# 400-epoch x 3-seed runs for the best 100-epoch sweep configs (lead, 2026-11-30)
cd "$(dirname "$0")/.."
mkdir -p runs/f1_final runs/s2d_final
launch() { # dataset target lr readout tag outdir seed
  OMP_NUM_THREADS=1 nohup venv/bin/python -m cmos_mondeq.train --dataset "$1" --target-params "$2" \
    --lr "$3" --margin 0.02 --readout "$4" --skip --batch 512 --epochs 400 --seed "$7" \
    --grad ift-dense --threads 1 --checkpoint "$6/$5_seed$7.pt" > "$6/$5_seed$7.log" 2>&1 &
}
for s in 0 1 2; do
  launch friedman1 7267 1e-2 u u_lr01 runs/f1_final $s
  launch friedman1 7267 2e-2 uz uz_lr02 runs/f1_final $s
  launch smooth2d 8088 1e-2 u u_lr01 runs/s2d_final $s
done
