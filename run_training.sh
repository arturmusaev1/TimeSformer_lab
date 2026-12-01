#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if (( $# < 3 )); then
    printf 'Usage: %s DATA_ROOT SPLIT_DIR OUTPUT_DIR [train.py options]\n' "$0" >&2
    exit 2
fi

data_root=$1
split_dir=$2
output_dir=$3
shift 3

if [[ ! -d "$data_root" || ! -d "$split_dir" ]]; then
    printf 'UCF101 video and split directories must exist.\n' >&2
    exit 2
fi
if [[ -e "$output_dir" ]]; then
    printf 'Output path already exists: %s\n' "$output_dir" >&2
    exit 2
fi

venv_dir=${TIMESFORMER_VENV:-"$repo_dir/.venv"}
if [[ ! -x "$venv_dir/bin/python" ]]; then
    "${TIMESFORMER_BOOTSTRAP_PYTHON:-python3}" -m venv "$venv_dir"
fi
python="$venv_dir/bin/python"
"$python" -m pip install -r "$repo_dir/requirements.txt"
exec "$python" -u "$repo_dir/train.py" \
    --data-root "$data_root" --split-dir "$split_dir" --output "$output_dir" \
    --device cuda "$@"
