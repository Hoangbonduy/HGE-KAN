#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$scripts/run_hge_kan_directml.sh" --runner scripts/run_specconv_ebm.py \
  --model SpecPatch_UnrolledEBM --cases Weather_96 "$@"
