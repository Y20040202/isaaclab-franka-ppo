#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$(pwd -P)"
repo=Y20040202/isaaclab-franka-ppo
head="$(git rev-parse HEAD)"

prepare_only=false
case "${1:-}" in
    "") ;;
    --prepare-only) prepare_only=true ;;
    *) printf 'Usage: bash scripts/publish_i06_release.sh [--prepare-only]\n' >&2; exit 2 ;;
esac
if ! "$prepare_only"; then
    if ! command -v gh >/dev/null; then
        printf 'Install GitHub CLI, then run gh auth login --hostname github.com --web.\n' >&2
        exit 1
    fi
    gh auth status --hostname github.com
fi

package_path="$(python - <<'PY'
import hashlib
import json
from pathlib import Path

report = json.loads(Path("evidence/i06/acceptance-v1-benchmark.json").read_text())
package = report["package"]
path = Path(package["server_path"])
with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != package["sha256"]:
        raise ValueError(f"Delivery package does not match the I06 checksum: {path}")
print(path)
PY
)"

stage="$(mktemp -d "${TMPDIR:-/tmp}/franka-i06-release.XXXXXX")"
printf 'Preparing release assets in %s\n' "$stage"
{
    git ls-files --cached -z
    git ls-files --others --exclude-standard -z -- .github configs docs scripts tests README.md
    for dir in evidence outputs logs; do
        if [[ -d "$dir" ]]; then
            find "$dir" \( -name .git -o -name __pycache__ -o -name .venv \) -prune -o \
                \( -type f -o -type l \) -print0
        fi
    done
} | sort -zu > "$stage/project-files.nul"

tr '\000' '\n' < "$stage/project-files.nul" > "$stage/project-files.txt"
tar -C "$root" --null --verbatim-files-from --no-recursion -czf - -T "$stage/project-files.nul" |
    split -b 1900M -a 4 --numeric-suffixes=1 - "$stage/franka-project.tar.gz.part-"
cp -- "$package_path" "$stage/franka-reach-onnx.zip"

cd -- "$stage"
sha256sum -- franka-reach-onnx.zip > franka-reach-onnx.zip.sha256
sha256sum -- franka-project.tar.gz.part-* project-files.txt franka-reach-onnx.zip \
    franka-reach-onnx.zip.sha256 > SHA256SUMS
sha256sum -c --status SHA256SUMS
assets=(franka-project.tar.gz.part-* project-files.txt franka-reach-onnx.zip franka-reach-onnx.zip.sha256 SHA256SUMS)
printf 'Packaged %s project files in %s.\n' "$(wc -l < project-files.txt)" "$stage"
if "$prepare_only"; then
    exit 0
fi

tag="i06-full-${head:0:8}-$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Full project archive for commit `%s`.\n\n' "$head" > release-notes.md
cat >> release-notes.md <<'EOF'
The archive contains the repository source and the server's experiment evidence,
training outputs, and logs.

Verify the assets with `sha256sum -c SHA256SUMS`. Extract the full archive with
`cat franka-project.tar.gz.part-* | tar -xzf -`.

The accepted CPU inference bundle is also available as `franka-reach-onnx.zip`.
Open `GETTING-STARTED.md` inside that ZIP for the independent ONNX check.
EOF
gh release create "$tag" "${assets[@]}" --repo "$repo" --target "$head" --draft \
    --title "Franka Reach PPO complete I06 archive" --notes-file release-notes.md

gh release view "$tag" --repo "$repo" --json assets > uploaded-assets.json
python - "${assets[@]}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

uploaded = {asset["name"]: asset for asset in json.loads(Path("uploaded-assets.json").read_text())["assets"]}
for name in sys.argv[1:]:
    path = Path(name)
    remote = uploaded.get(name)
    if remote is None or remote["size"] != path.stat().st_size:
        raise ValueError(f"Release is missing a complete asset: {name}")
    digest = remote.get("digest")
    if digest:
        with path.open("rb") as stream:
            if digest != "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest():
                raise ValueError(f"Uploaded asset checksum differs: {name}")
PY
gh release edit "$tag" --repo "$repo" --draft=false
gh release view "$tag" --repo "$repo" --json url --jq .url
