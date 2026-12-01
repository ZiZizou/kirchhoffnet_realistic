#!/bin/bash
# Where is the empirical-yield phase transition in the uniform margin?
# (die-only evaluation: no die RMSE -> fast)
set -u
cd /home/annaik/Documents/DEQ_experiments
PY=/home/annaik/miniconda3/bin/python
export OMP_NUM_THREADS=4
for m in 0.02 0.05 0.1 0.2 0.5 1.0; do
  $PY -m cmos_mondeq.train --dataset friedman2 --hidden 16 --epochs 2 --max-train 2000 \
    --batch 256 --threads 4 --seed 0 --margin $m --eval-dies 100 --eval-rmse-dies 0 \
    --eval-sigmas 0.07,0.116,0.15 --checkpoint runs/yieldcert/ck_yieldscan.pt \
    --out-json runs/yieldcert/yieldscan_m${m}.json > /dev/null 2>&1
  $PY - <<PYEOF
import json
s=json.load(open("runs/yieldcert/yieldscan_m${m}.json"))
de=s["die_evaluation"]
print("margin=${m}  testRMSE=%.4f" % s["test_rmse_normalized"],
      " ".join("sigma=%s: emp_yield=%.3f lam_med=%+.4f cert(.05)=%s" % (
        k, de[k]["empirical_yield"], de[k]["lambda_min_median"],
        de[k]["certified"]["delta_0.05"]["certified"]) for k in ("0.07","0.116","0.15")))
PYEOF
done
