#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: %s DATA_ROOT SPLIT_DIR OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
classes=(
    ApplyLipstick Billiards Nunchucks Rowing TableTennisShot
    PlayingDaf PlayingDhol PlayingSitar PlayingTabla YoYo
)
exec "$repo_dir/run_training.sh" --three-seeds "$@" \
    --head-epochs 10 --finetune-epochs 15 --classes "${classes[@]}"
