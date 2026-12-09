#!/bin/bash
# One training run. Usage: bash scripts/train.sh DATASET METHOD MODEL SEED [STRONG] [more launch.py options]
# Example: bash scripts/train.sh psg care 3b 0 --dry-run  bash scripts/train.sh grefcoco ipw 7b 1 judge --dry-run
# STRONG is labels (default) or judge. Anything else in its place is passed on to launch.py.
if [ "$#" -lt 4 ]; then
    echo "usage: bash scripts/train.sh DATASET METHOD MODEL SEED [labels|judge] [more launch.py options]" >&2
    exit 2
fi
strong=labels
rest=("${@:5}")
if [ "${5:-}" = labels ] || [ "${5:-}" = judge ]; then
    strong="$5"
    rest=("${@:6}")
fi
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" run --dataset "$1" --method "$2" --model "$3" --seed "$4" --strong "$strong" "${rest[@]}"
