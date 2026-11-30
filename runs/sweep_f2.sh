#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/f2_sweep
run_one() {
  local lr="$1" margin="$2" readout="$3" skip="$4"
  local tag="lr${lr}_m${margin}_${readout}_skip${skip}"
  local skiparg=()
  [[ "$skip" == on ]] && skiparg=(--skip)
  venv/bin/python -m cmos_mondeq.train --dataset friedman2 --epochs 100 --target-params 1069 --lr "$lr" --margin "$margin" --readout "$readout" "${skiparg[@]}" --batch 512 --seed 0 --grad ift-dense --threads 1 --checkpoint "runs/f2_sweep/${tag}.pt" > "runs/f2_sweep/${tag}.log" 2>&1
}
export -f run_one
export PATH
printf '%s\n' \
  $(for lr in 1e-3 3e-3 1e-2; do for margin in 0.02 0.05 0.2; do for readout in u uz; do for skip in off on; do printf '%s %s %s %s\n' "$lr" "$margin" "$readout" "$skip"; done; done; done; done) | xargs -P 18 -n 4 bash -c 'run_one "$@"' _
