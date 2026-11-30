#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_one() {
  local ds="$1" tp="$2" lr="$3" margin="$4" ro="$5"
  local out="runs/${ds}_sweep"
  mkdir -p "$out"
  local tag="lr${lr}_m${margin}_${ro}_skipon"
  venv/bin/python -m cmos_mondeq.train --dataset "$ds" --epochs 100 --target-params "$tp" --lr "$lr" --margin "$margin" --readout "$ro" --skip --batch 512 --seed 0 --grad ift-dense --threads 1 --checkpoint "$out/${tag}.pt" > "$out/${tag}.log" 2>&1
}
export -f run_one
cd "$(dirname "$0")/.."
printf '%s\n' \
  'friedman1 7267 1e-2 0.02 u' \
  'friedman1 7267 1e-2 0.02 uz' \
  'friedman1 7267 2e-2 0.02 u' \
  'friedman1 7267 2e-2 0.02 uz' \
  'smooth2d 8088 1e-2 0.02 u' \
  'smooth2d 8088 1e-2 0.02 uz' \
  'smooth2d 8088 2e-2 0.02 u' \
  'smooth2d 8088 2e-2 0.02 uz' | xargs -P 3 -n 5 bash -c 'run_one "$@"' _
