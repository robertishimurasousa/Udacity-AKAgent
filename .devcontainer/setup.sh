#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# The project uses the image's Python. Lessons pin a separate set of packages.
project=/opt/venv
lessons="$HOME/.venvs/akagent-lessons"
if [[ ! -x "$lessons/bin/python" ]]; then
  uv venv --python "$project/bin/python" --seed "$lessons"
fi

setup_kernel() {
  local env_dir=$1 requirements=$2 name=$3 label=$4
  uv pip install --python "$env_dir/bin/python" -r "$requirements"
  "$env_dir/bin/python" -m pip check
  "$env_dir/bin/python" -m ipykernel install --user --name "$name" --display-name "$label" \
    --env VIRTUAL_ENV "$env_dir" --env PATH "$env_dir/bin:$PATH"
}

setup_kernel "$project" requirements.txt udahub "UDA-Hub (Python 3.12)"
setup_kernel "$lessons" lessons/requirements.txt akagent-lessons "AKAgent Lessons (Python 3.12)"

# The README uses the SQLite CLI to look up a synthetic demo customer.
if ! command -v sqlite3 >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends sqlite3
fi
