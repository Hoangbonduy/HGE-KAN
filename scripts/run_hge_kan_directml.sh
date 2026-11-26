#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ -z ${DML_PYTHON:-} ]]; then
  windows_appdata=$(powershell.exe -NoLogo -NoProfile -NonInteractive -Command '$env:APPDATA' </dev/null)
  appdata=$(wslpath -u "${windows_appdata%$'\r'}")
  shopt -s nullglob
  candidates=("$appdata"/Code/User/workspaceStorage/*/openai.chatgpt/virtual-workspaces/*/.hge-directml-python/python.exe)
  if (( ${#candidates[@]} != 1 )); then
    printf 'Found %s DirectML Python installations. Set DML_PYTHON to the WSL path of python.exe.\n' "${#candidates[@]}" >&2
    if (( ${#candidates[@]} )); then
      printf '  %s\n' "${candidates[@]}" >&2
    fi
    exit 1
  fi
  DML_PYTHON=${candidates[0]}
fi
if [[ ! -f $DML_PYTHON || ! -x $DML_PYTHON ]]; then
  printf 'DirectML Python is not executable: %s\n' "$DML_PYTHON" >&2
  exit 1
fi

exec "$DML_PYTHON" -X utf8 -u -c '
import os
import runpy
import sys
from pathlib import Path

repo = Path(sys.argv.pop(1))
os.chdir(repo)
sys.path[:0] = [str(repo), str(repo / "scripts")]
runpy.run_path(str(repo / "scripts/run_hge_kan_ett.py"), run_name="__main__")
' "$(wslpath -w "$PWD")" "$@"
