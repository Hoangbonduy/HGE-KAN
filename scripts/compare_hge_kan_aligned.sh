#!/usr/bin/env bash
set -euo pipefail

runner="$(dirname -- "${BASH_SOURCE[0]}")/run_hge_kan_directml.sh"
bash "$runner" --data ETTh1 --pred-len 96 --compare-aligned
bash "$runner" --data ETTh1 --pred-len 336 --compare-aligned
bash "$runner" --data ETTh2 --pred-len 96 --compare-aligned
