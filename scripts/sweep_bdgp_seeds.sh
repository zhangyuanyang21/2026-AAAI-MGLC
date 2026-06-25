#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MGLC_DATA_ROOT="${MGLC_DATA_ROOT:-/root/autodl-tmp/zyy/data}"

mkdir -p runs/sweep_logs

for seed in 0 1 2 3 4; do
  tag="seed${seed}_baseline"
  echo "===== ${tag} ====="
  python train.py \
    --config configs/bdgp.yaml configs/server_cu113.yaml \
    --seed "${seed}" \
    --output-dir "runs/sweep_bdgp" \
    2>&1 | tee "runs/sweep_logs/${tag}.log"
  python scripts/summarize_runs.py --runs-dir runs/sweep_bdgp --prefix BDGP_ --output runs/sweep_bdgp_summary.csv
done
