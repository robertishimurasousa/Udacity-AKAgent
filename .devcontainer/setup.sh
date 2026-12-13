#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Resolve both sets together so incompatible lesson pins fail during setup.
python_bin=/opt/venv/bin/python
uv pip install --python "$python_bin" -r requirements.txt -r lessons/requirements.txt
"$python_bin" -m pip check
"$python_bin" -m ipykernel install --user --name udahub --display-name "UDA-Hub (Python 3.12)"

# The README uses the SQLite CLI to look up a synthetic demo customer.
if ! command -v sqlite3 >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends sqlite3
fi
