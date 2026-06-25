#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MGLC_DATA_ROOT="${MGLC_DATA_ROOT:-/root/autodl-tmp/zyy/data}"
python train.py --config configs/youtubeface.yaml
