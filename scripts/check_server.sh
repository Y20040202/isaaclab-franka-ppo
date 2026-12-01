#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$root/evidence/i01"
run_dir="$(mktemp -d "$root/evidence/i01/server-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
log="$run_dir/server-check.log"
status=0
{
  date -u
  cat /etc/os-release
  uname -m
  if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; then
    echo "GPU query failed. Check the instance GPU assignment and driver." >&2
    status=1
  fi
  free -h
  df -h "$root"
  git --version
  if command -v conda >/dev/null; then conda --version; fi
} > "$log" 2>&1
cat "$log"
echo "Server check: $log"
exit "$status"
