#!/usr/bin/env bash
set -euo pipefail

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --data ETTm2 --pred-len 720 "$@"
