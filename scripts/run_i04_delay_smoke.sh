#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
ref=evidence/i03/pilot-20261202T135733Z-aos7hkts/A
sha256sum --check "$ref/checkpoint.sha256"
checkpoint="$(cat "$ref/checkpoint-path.txt")"
mkdir -p evidence/i04
out="$(mktemp -d "$PWD/evidence/i04/delay-dev001-XXXXXX")"
printf 'I04 delay outputs: %s\n' "$out"

for delay in 0 1 2; do
  python -u scripts/evaluate_i02.py --checkpoint "$checkpoint" \
    --case configs/i02-dev-001.json --delay-steps "$delay" \
    --output-dir "$out/delay-$delay"
done

python - "$out" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
results = []
signatures = set()
for delay in (0, 1, 2):
    folder = root / f"delay-{delay}"
    summary = json.loads((folder / "summary.json").read_text())
    signatures.add((summary["checkpoint_sha256"], summary["case_sha256"], summary["control_dt_s"]))
    with (folder / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not (len(rows) > delay and len(rows) == summary["planned_steps"] == summary["recorded_steps"]):
        raise SystemExit(f"Incomplete evaluation: {folder}")
    if summary["delay_steps"] != delay:
        raise SystemExit(f"Unexpected delay setting: {folder}")
    clip = summary["action_clip"]
    for i, row in enumerate(rows):
        if int(row["step"]) != i + 1 or int(row["delay_steps"]) != delay:
            raise SystemExit(f"Unexpected step or delay in trajectory: {folder} step {i + 1}")
        if i < delay:
            continue
        source = rows[i - delay]
        for joint in range(1, 8):
            expected = float(source[f"policy_action_{joint}"])
            if clip is not None:
                expected = min(clip, max(-clip, expected))
            applied = float(row[f"applied_action_{joint}"])
            if not math.isclose(expected, applied, rel_tol=0, abs_tol=1e-6):
                raise SystemExit(f"Action mismatch: {folder} step {i + 1}, joint {joint}")
    results.append({
        "delay_steps": delay,
        "delay_ms": summary["delay_ms"],
        "verified_action_steps": len(rows) - delay,
        "reached": summary["reached"],
        "time_to_reach_s": summary["time_to_reach_s"],
        "final_1s_mean_position_error_mm": summary["final_1s_mean_position_error_mm"],
    })
if len(signatures) != 1:
    raise SystemExit("The delay conditions use different checkpoints, cases, or control periods.")
report = json.dumps(results, indent=2, allow_nan=False)
(root / "delay-verification.json").write_text(report + "\n")
print(report)
print(f"I04 action alignment verified: {root / 'delay-verification.json'}")
PY
