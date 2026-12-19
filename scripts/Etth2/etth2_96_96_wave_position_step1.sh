#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
VARIANT="${1:-both}"
case "$VARIANT" in 1A|1B|both) ;; *) echo 'Usage: bash scripts/Etth2/etth2_96_96_wave_position_step1.sh [1A|1B|both]' >&2; exit 2;; esac
if [[ -z ${DML_PYTHON:-} ]]; then
  windows_appdata=$(powershell.exe -NoLogo -NoProfile -NonInteractive -Command '$env:APPDATA' </dev/null)
  appdata=$(wslpath -u "${windows_appdata%$'\r'}")
  shopt -s nullglob
  candidates=("$appdata"/Code/User/workspaceStorage/*/openai.chatgpt/virtual-workspaces/*/.hge-directml-python/python.exe)
  if (( ${#candidates[@]} != 1 )); then
    echo 'Set DML_PYTHON to the WSL path of the DirectML python.exe.' >&2
    exit 1
  fi
  DML_PYTHON=${candidates[0]}
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
exec "$DML_PYTHON" -X utf8 -u -c '
import os, runpy, sys
from pathlib import Path
repo = Path(sys.argv.pop(1))
os.chdir(repo)
sys.path[:0] = [str(repo), str(repo / "scripts")]
runpy.run_path(str(repo / "scripts/step1_wave_calibration.py"), run_name="__main__")
' "$(wslpath -w "$ROOT")" --variant "$VARIANT" --device directml --gpu 0 --threads "$OMP_NUM_THREADS"
