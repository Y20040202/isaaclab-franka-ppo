#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  printf 'Usage: bash %s LOW_X_RUN_A_DIRECTORY\n' "$0" >&2
  exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ref="$1"
sha256sum --check "$ref/checkpoint.sha256"
checkpoint="$(cat "$ref/checkpoint-path.txt")"
out="$(mktemp -d "$PWD/evidence/i03/action-smoothing-XXXXXX")"
cases=(hold-007 hold-009 hold-011 hold-017)
printf 'I03 smoothing outputs: %s\n' "$out"

python -u scripts/evaluate_i02_suite.py --checkpoint "$checkpoint" \
  --case-id "${cases[@]}" --action-smoothing-alpha 1.0 --output-dir "$out/control"
python -u scripts/evaluate_i02_suite.py --checkpoint "$checkpoint" \
  --case-id "${cases[@]}" --action-smoothing-alpha 0.5 --output-dir "$out/smoothed"
python -u scripts/analyze_i03_checkpoints.py \
  --compare-suites "$out/control" "$out/smoothed" --cases "${cases[@]}"
