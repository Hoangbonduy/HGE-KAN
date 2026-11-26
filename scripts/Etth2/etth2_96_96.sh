#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --data ETTh2 --seq-len 96 --pred-len 96 "$@"
