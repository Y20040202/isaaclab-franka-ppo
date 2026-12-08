#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 1 ]; then
  printf 'Usage: bash %s [reference_group_dir]\n' "$0" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ref="${1:-evidence/i03/pilot-20261202T135733Z-aos7hkts/A}"
sha256sum --check "$ref/checkpoint.sha256"
read -r checkpoint_sha _ < "$ref/checkpoint.sha256"
checkpoint="$(cat "$ref/checkpoint-path.txt")"
mkdir -p evidence/i04
out="$(mktemp -d "$PWD/evidence/i04/delay-dev001-XXXXXX")"
printf 'I04 delay outputs: %s\n' "$out"

for delay in 0 1 2; do
  python -u scripts/evaluate_i02.py --checkpoint "$checkpoint" \
    --case configs/i02-dev-001.json --delay-steps "$delay" \
    --output-dir "$out/delay-$delay"
done

python - "$out" "$checkpoint_sha" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from verify_i04_delay import verify_rollout

root = Path(sys.argv[1])
expected_sha = sys.argv[2]
results = []
signatures = set()
for delay in (0, 1, 2):
    folder = root / f"delay-{delay}"
    summary, metrics = verify_rollout(folder, delay, expected_sha)
    signatures.add((summary["case_sha256"], summary["control_dt_s"]))
    results.append(metrics)
if len(signatures) != 1:
    raise SystemExit("The delay conditions use different checkpoints, cases, or control periods.")
report = json.dumps(results, indent=2, allow_nan=False)
(root / "delay-verification.json").write_text(report + "\n")
print(report)
print(f"I04 action alignment verified: {root / 'delay-verification.json'}")
PY
