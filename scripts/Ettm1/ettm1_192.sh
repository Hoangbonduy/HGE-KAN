#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --data ETTm1 --pred-len 192 "$@"
