#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
lab="$root/external/IsaacLab"
entry="$lab/scripts/reinforcement_learning/rsl_rl"
if [[ "${CONDA_DEFAULT_ENV:-}" != franka232 ]]; then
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
  if ! command -v conda >/dev/null; then echo "Run bash scripts/setup_i01.sh first." >&2; exit 1; fi
  conda activate franka232
fi
set -u
mkdir -p "$root/evidence/i01"
if [[ $# == 0 ]]; then
  run="$(mktemp -d "$root/evidence/i01/smoke-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
  echo "I01 run: $run"
  work="$root/outputs/$(basename "$run")"
  mkdir -p "$work"
  cd "$work"
  git -C "$root" rev-parse HEAD > "$run/project-commit.txt"
  git -C "$lab" rev-parse HEAD > "$run/isaaclab-commit.txt"
  python -m pip freeze --exclude-editable > "$run/packages.txt"
  args=(--task Isaac-Reach-Franka-v0 --headless --num_envs 32 --max_iterations 10 --seed 1000 --run_name i01_smoke agent.save_interval=10 agent.logger=tensorboard)
  printf '%q ' "$lab/isaaclab.sh" -p "$entry/train.py" "${args[@]}" > "$run/train-command.txt"
  printf '\n' >> "$run/train-command.txt"
  "$lab/isaaclab.sh" -p "$entry/train.py" "${args[@]}" 2>&1 | tee "$run/train.log"
  shopt -s nullglob
  models=("$work"/logs/rsl_rl/*/*_i01_smoke/model_9.pt)
  if [[ ${#models[@]} != 1 || ! -s "${models[0]:-}" ]]; then
    echo "Expected one non-empty final checkpoint (model_9.pt) from this 10-iteration run." >&2
    exit 1
  fi
  checkpoint="${models[0]}"
  cp "$(dirname "$checkpoint")"/params/{env,agent}.yaml "$run/"
  realpath --relative-to="$root" "$checkpoint" > "$run/checkpoint-path.txt"
  (cd "$root" && sha256sum "$(cat "$run/checkpoint-path.txt")") > "$run/checkpoint.sha256"
elif [[ $# == 2 && ( $1 == replay || $1 == replay-trace ) ]]; then
  run="$(cd "$2" && pwd)"
else
  echo "Usage: bash scripts/run_i01.sh [replay|replay-trace RUN_DIRECTORY]" >&2
  exit 2
fi
cd "$root"
sha256sum --check "$run/checkpoint.sha256"
checkpoint="$root/$(cat "$run/checkpoint-path.txt")"

if [[ "${1:-}" == replay-trace ]]; then
  attempt="$(mktemp -d "$run/trace-XXXXXX")"
  echo "Replay log: $attempt/play.log"
  ENABLE_CAMERAS=0 LIVESTREAM=0 "$lab/isaaclab.sh" -p "$root/scripts/replay_i01_trace.py" \
    "$checkpoint" "$attempt/rollout.csv" 2>&1 | tee "$attempt/play.log"
  if [[ ! -s "$attempt/rollout.csv" ]]; then
    echo "Physics replay did not produce a complete rollout.csv." >&2
    exit 1
  fi
  python "$root/scripts/render_i01_trace.py" "$attempt/rollout.csv" "$attempt/replay-trace.mp4"
  echo "I01 trace replay completed: $attempt/replay-trace.mp4"
  exit 0
fi

attempt="$(mktemp -d "$run/replay-XXXXXX")"
# The upstream player writes videos and exports beside its input checkpoint.
# A separate directory prevents a retry from reusing an earlier video.
playwork="$(dirname "$checkpoint")/$(basename "$attempt")"
mkdir "$playwork"
ln "$checkpoint" "$playwork/model_9.pt"
echo "Replay log: $attempt/play.log"
"$lab/isaaclab.sh" -p "$entry/play.py" --task Isaac-Reach-Franka-Play-v0 \
  --checkpoint "$playwork/model_9.pt" --num_envs 1 --seed 1000 --headless \
  --video --video_length 60 2>&1 | tee "$attempt/play.log"
shopt -s nullglob
videos=("$playwork"/videos/play/*.mp4)
if [[ ${#videos[@]} != 1 || ! -s "${videos[0]:-}" ]]; then echo "Replay video missing." >&2; exit 1; fi
cp "${videos[0]}" "$attempt/replay.mp4"
echo "I01 smoke completed: $attempt/replay.mp4"
