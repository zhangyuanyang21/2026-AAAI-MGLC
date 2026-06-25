#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MGLC_DATA_ROOT="${MGLC_DATA_ROOT:-/root/autodl-tmp/zyy/data}"

mkdir -p runs/sweep_logs

run_one() {
  local seed="$1"
  local dec="$2"
  local fcc="$3"
  local scc="$4"
  local xi="$5"
  local tag="seed${seed}_dec${dec}_fcc${fcc}_scc${scc}_xi${xi}"
  echo "===== ${tag} ====="
  python train.py \
    --config configs/bdgp.yaml configs/server_cu113.yaml \
    --seed "${seed}" \
    --lambda-dec "${dec}" \
    --lambda-fcc "${fcc}" \
    --lambda-scc "${scc}" \
    --xi "${xi}" \
    --output-dir "runs/sweep_bdgp" \
    2>&1 | tee "runs/sweep_logs/${tag}.log"
  python scripts/summarize_runs.py --runs-dir runs/sweep_bdgp --prefix BDGP_ --output runs/sweep_bdgp_summary.csv
}

# Stage 1: seeds with current best hyperparameters.
for seed in 0 1 2 3 4; do
  run_one "${seed}" 1.0 1.0 1.0 0.8
done

# Stage 2: small local grid around the current best.
for dec in 0.5 1.0 2.0; do
  for xi in 0.7 0.8 0.9; do
    run_one 0 "${dec}" 1.0 1.0 "${xi}"
  done
done

for fcc in 0.5 1.0; do
  for scc in 0.5 1.0; do
    run_one 0 1.0 "${fcc}" "${scc}" 0.8
  done
done
