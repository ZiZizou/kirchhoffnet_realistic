#!/bin/bash
# Smoke runs for Algorithm 1 (yield-certified training) and the die-yield evaluation.
#
#   sweep A (as specified): margin 0.02, default bound kind (bernstein)
#   sweep B (informative)  : margin 0.5,  certified primary kind (split)
#
# Each: hidden 16, 3 epochs, --max-train 2000, --eval-dies 200, --eval-readout-refit,
#        die RMSE on the first 2000 test samples, Newton cap 40 for the die evaluation.
set -u
cd /home/annaik/Documents/DEQ_experiments
PY=/home/annaik/miniconda3/bin/python
export OMP_NUM_THREADS=4
mkdir -p runs/yieldcert
run () {  # $1 tag  $2 dataset  $3 margin  $4 kind  $5 extra
  local tag=$1 name=$2 margin=$3 kind=$4 extra=$5
  for mode in plain yield; do
    if [ "$mode" = "yield" ]; then suffix="_yield"; lam="--yield-lambda 1.0"; else suffix=""; lam=""; fi
    out=runs/yieldcert/smoke_${tag}${name}${suffix}.json
    log=runs/yieldcert/smoke_${tag}${name}${suffix}.log
    echo "=== ${tag}${name} $mode $(date +%T) ===" >> runs/yieldcert/smoke_times.txt
    /usr/bin/time -f "WALL %e s" $PY -m cmos_mondeq.train \
      --dataset $name --hidden 16 --epochs 3 --max-train 2000 --batch 256 \
      --threads 4 --seed 0 --margin $margin --yield-kind $kind $lam \
      --eval-dies 200 --eval-readout-refit --eval-test-samples 2000 --eval-max-iter 40 \
      --checkpoint runs/yieldcert/ck_${tag}${name}_${mode}.pt --out-json $out > $log 2>> runs/yieldcert/smoke_times.txt
    echo "DONE ${tag}${name} $mode $(date +%T)" >> runs/yieldcert/smoke_times.txt
  done
}
for name in friedman2 lms_eq lasso heat1d; do
  run ""      $name 0.02 bernstein ""
  run "split_" $name 0.5  split    ""
done
echo ALL_DONE >> runs/yieldcert/smoke_times.txt
