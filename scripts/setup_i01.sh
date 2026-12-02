#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lab="$root/external/IsaacLab"
if command -v conda >/dev/null; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  for prefix in "$HOME/miniconda3" "$HOME/miniforge3" /opt/conda; do
    if [[ -r "$prefix/etc/profile.d/conda.sh" ]]; then
      source "$prefix/etc/profile.d/conda.sh"
      break
    fi
  done
fi
if ! command -v conda >/dev/null; then
  echo "Conda unavailable. Activate the server's Conda or install Miniforge, then rerun." >&2
  exit 1
fi
mkdir -p "$root/external" "$root/evidence/i01"
logdir="$(mktemp -d "$root/evidence/i01/setup-XXXXXX")"
echo "Setup log: $logdir/setup.log"
(
  set -e
  if ! conda activate franka232 2>/dev/null; then
    conda create -y -n franka232 --override-channels -c conda-forge python=3.11 pip
    conda activate franka232
  fi
  python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
  python -m pip install --upgrade "pip>=25.3"
  python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
  python -c 'import torch; assert torch.cuda.is_available(), "Torch CUDA unavailable"; print(torch.cuda.get_device_name(0))'
  python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
  if [[ ! -e "$lab" ]]; then
    git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$lab"
  fi
  cd "$lab"
  head_sha="$(git rev-parse HEAD)"
  tag_sha="$(git rev-parse 'refs/tags/v2.3.2^{commit}')"
  [[ "$head_sha" == "$tag_sha" ]] || { echo "Expected Isaac Lab v2.3.2 in $lab"; exit 1; }
  # flatdict 4.0.1 imports pkg_resources during its source build.
  printf '%s\n' 'setuptools==80.9.0' > "$logdir/flatdict-build.txt"
  python -m pip install --build-constraint "$logdir/flatdict-build.txt" 'flatdict==4.0.1'
  python -c 'from importlib.metadata import version; print("flatdict:", version("flatdict"))'
  python -m pip install --only-binary=tensordict "torch==2.7.0+cu128" "tensordict==0.8.3"
  ./isaaclab.sh --install rsl-rl
  python -c 'from importlib.metadata import version; print({n:version(n) for n in ("isaaclab","isaacsim","rsl-rl-lib","torch")})'
  python -c 'from rsl_rl.runners import DistillationRunner, OnPolicyRunner; from importlib.metadata import version; print("RSL-RL runners import OK; tensordict:", version("tensordict"))'
  echo "I01 environment ready."
) 2>&1 | tee "$logdir/setup.log"
