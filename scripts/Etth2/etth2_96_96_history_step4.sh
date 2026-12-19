#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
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
for runner in ("scripts/extract_step4_history.py", "scripts/step4_history_calibration.py"):
    sys.argv = [str(repo / runner)]
    runpy.run_path(str(repo / runner), run_name="__main__")
' "$(wslpath -w "$ROOT")" "$@"
