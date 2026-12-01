#!/bin/bash
# Diagnostic: does the yield regulariser actually move the certified margin when the
# target is reachable?  (margin sweep, no die evaluation -> fast)
set -u
cd /home/annaik/Documents/DEQ_experiments
PY=/home/annaik/miniconda3/bin/python
export OMP_NUM_THREADS=4
for m in 0.02 0.2 0.5 1.0; do
  for lam in 0 1.0; do
    $PY -m cmos_mondeq.train --dataset friedman2 --hidden 16 --epochs 3 --max-train 2000 \
      --batch 256 --threads 4 --seed 0 --margin $m --yield-lambda $lam \
      --checkpoint runs/yieldcert/ck_diag.pt \
      --out-json runs/yieldcert/diag_m${m}_lam${lam}.json 2>&1 | grep -E '"epoch"' | \
      python3 -c "
import sys, json
for l in sys.stdin:
    r=json.loads(l)
    print('margin=$m lam=$lam epoch=%d loss=%.4f huber=%.4f ym=%s phi=%s lam_min=%s gamma=?' % (
        r['epoch'], r['train_loss'], r.get('train_huber',float('nan')),
        round(r.get('yield_margin',float('nan')),3), round(r.get('phi',float('nan')),3),
        round(r.get('lambda_min',float('nan')),4)))
"
  done
done
