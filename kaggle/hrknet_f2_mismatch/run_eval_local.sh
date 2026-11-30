#!/usr/bin/env bash
# Evaluate the Kaggle-trained HR-KNet checkpoints locally on CPU (the notebook's
# checkpoint discovery failed -> "missing.pt", so mismatch eval did not run on Kaggle).
# Sequential: the evaluator writes a shared /tmp/hrknet_eval/hw_config.json.
B=/home/annaik/Documents/DEQ_experiments/kaggle/hrknet_f2_mismatch
O=$B/output/hrknet_f2_mismatch
PY=/home/annaik/Documents/DEQ_experiments/venv/bin/python
cd /home/annaik/Documents/kirchhoffnet_refactor
for v in F2 F2mm; do
  ck=$(ls -d $O/${v}_seed0_2026*/model.pt | head -1)
  for split in val test; do
    OMP_NUM_THREADS=4 $PY $B/eval_f2_mismatch.py "$ck" --args-json $O/${v}_seed0/eval_args.json \
      --dies 20 --split $split --device cpu --out $B/output/eval_${v}_${split}.json > $B/output/eval_${v}_${split}.log 2>&1
    echo "$v $split exit $?"
  done
done
