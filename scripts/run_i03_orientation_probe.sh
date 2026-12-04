#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 1 ]; then
  printf 'Usage: bash %s [orientation_weight]\n' "$0" >&2
  exit 2
fi
weight="${1:--0.03}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ref=evidence/i03/pilot-20261204T063714Z-tzoto_zv
baseline=evidence/i03/budget-seed1001-QxE7nA/model-599

if [ ! -s "$baseline/summary.json" ]; then
  printf 'Missing A development summary: %s\n' "$baseline/summary.json" >&2
  exit 1
fi
sha256sum --check "$ref/A/checkpoint.sha256"
printf 'I03 orientation probe weight: %s\n' "$weight"

log="$(mktemp -t franka-i03-orientation-XXXXXX)"
trap 'rm -f "$log"' EXIT
python -u scripts/run_i03_pilot.py \
  --reference-run "$ref" \
  --orientation-tracking-weight "$weight" | tee "$log"
summary="$(sed -n 's/^I03 pilot completed: //p' "$log")"
test -s "$summary"
trial="${summary%/summary.json}/E"
sha256sum --check "$trial/checkpoint.sha256"
python -u scripts/evaluate_i02_suite.py \
  --checkpoint "$(cat "$trial/checkpoint-path.txt")" \
  --suite configs/i03-development-v1.json \
  --output-dir "$trial/development"
python - "$baseline" "$trial/development" <<'PY' | tee "$trial/development/position-orientation.txt"
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

roots = [Path(name) for name in sys.argv[1:]]
suites = [json.loads((root / "summary.json").read_text()) for root in roots]
if suites[0]["suite_sha256"] != suites[1]["suite_sha256"] or suites[0]["case_ids"] != suites[1]["case_ids"]:
    raise SystemExit("A and E must use the same development suite.")

print("group case reached longest_hold_steps final_1s_mm final_1s_deg")
for label, root, suite in zip(("A", "E"), roots, suites, strict=True):
    for case in suite["case_ids"]:
        folder = root / "cases" / case
        summary = json.loads((folder / "summary.json").read_text())
        with (folder / "trajectory.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != summary["planned_steps"]:
            print(label, case, "incomplete")
            continue
        tail = rows[-math.ceil(1 / summary["control_dt_s"]):]
        angle = math.degrees(fmean(float(row["orientation_error_rad"]) for row in tail))
        print(label, case, summary["reached"], summary["longest_hold_steps"],
              round(summary["final_1s_mean_position_error_mm"], 2), round(angle, 2))
PY
