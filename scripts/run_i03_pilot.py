"""Train two Franka PPO policies with matched budgets and evaluate one development case."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import yaml

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "external/IsaacLab"
TRAIN = LAB / "scripts/reinforcement_learning/rsl_rl/train.py"
POSITION_FIELDS = (
    "recorded_steps", "planned_steps", "reached", "time_to_reach_s",
    "min_position_error_mm", "final_1s_mean_position_error_mm",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_logged(command, directory, log_path):
    print(f"  Log: {log_path}", flush=True)
    started = time.monotonic()
    with log_path.open("w") as log, subprocess.Popen(
        command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1", "ENABLE_CAMERAS": "0", "LIVESTREAM": "0"},
    ) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            iteration = re.search(r"Learning iteration (\d+)/", line)
            if (iteration and int(iteration[1]) % 25 == 0) or line.startswith("Training time:"):
                print(f"  {line.strip()}", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"Command exited with status {code}. See {log_path}")
    return time.monotonic() - started


def yaml_node(tree, *keys):
    for key in keys:
        tree = next(value for name, value in tree.value if name.value == key)
    return tree


def check_training_config(evidence, config, weight):
    env = yaml.compose((evidence / "env.yaml").read_text())
    agent = yaml.compose((evidence / "agent.yaml").read_text())
    effective = {
        "num_envs": int(yaml_node(env, "scene", "num_envs").value),
        "num_steps_per_env": int(yaml_node(agent, "num_steps_per_env").value),
        "max_iterations": int(yaml_node(agent, "max_iterations").value),
        "seed": int(yaml_node(agent, "seed").value),
        "joint_vel_weight": float(yaml_node(env, "rewards", "joint_vel", "weight").value),
        "action_rate_weight": float(yaml_node(env, "rewards", "action_rate", "weight").value),
    }
    expected = {key: config[key] for key in effective if key != "action_rate_weight"}
    expected["action_rate_weight"] = weight
    environment_seed = int(yaml_node(env, "seed").value)
    curriculum_enabled = {
        name: yaml_node(env, "curriculum", name).tag != "tag:yaml.org,2002:null"
        for name in ("action_rate", "joint_vel")
    }
    write_json(evidence / "effective-config.json", {
        **effective, "environment_seed": environment_seed, "curriculum_enabled": curriculum_enabled,
    })
    if effective != expected or environment_seed != config["seed"] or any(curriculum_enabled.values()):
        raise RuntimeError(f"Resolved training config differs from the pilot design. See {evidence}")


def summarize_motion(trajectory):
    with trajectory.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f"Expected at least two recorded control steps in {trajectory}.")
    actions = [[float(row[f"policy_action_{i}"]) for i in range(1, 8)] for row in rows]
    joint_targets = [[float(row[f"joint_target_rad_{i}"]) for i in range(1, 8)] for row in rows]
    return {
        "mean_policy_action_delta_l2": fmean(math.dist(a, b) for a, b in zip(actions, actions[1:])),
        "mean_joint_target_delta_l2_rad": fmean(math.dist(a, b) for a, b in zip(joint_targets, joint_targets[1:])),
        "joint_velocity_rms_rad_s": math.sqrt(fmean(
            float(row[f"joint_vel_rad_s_{i}"]) ** 2 for row in rows for i in range(1, 8)
        )),
    }


def run_group(group, weight, config, case, evidence, work):
    evidence.mkdir()
    work.mkdir(parents=True)
    run_name = f"i03_{group}"
    command = [
        str(LAB / "isaaclab.sh"), "-p", str(TRAIN),
        "--headless", "--task", "Isaac-Reach-Franka-v0",
        "--seed", str(config["seed"]), "--num_envs", str(config["num_envs"]),
        "--max_iterations", str(config["max_iterations"]), "--run_name", run_name,
        "agent.logger=tensorboard", f"agent.num_steps_per_env={config['num_steps_per_env']}",
        "env.curriculum.action_rate=null", "env.curriculum.joint_vel=null",
        f"env.rewards.joint_vel.weight={config['joint_vel_weight']}",
        f"env.rewards.action_rate.weight={weight}",
    ]
    write_json(evidence / "train-command.json", command)
    print(f"I03 {group}: training with action_rate weight {weight}", flush=True)
    elapsed = run_logged(command, work, evidence / "train.log")
    index = config["max_iterations"] - 1
    checkpoints = list(work.glob(f"logs/rsl_rl/*/*_{run_name}/model_{index}.pt"))
    if len(checkpoints) != 1 or checkpoints[0].stat().st_size == 0:
        raise RuntimeError(f"Final checkpoint model_{index}.pt missing or ambiguous. See {evidence / 'train.log'}")
    checkpoint = checkpoints[0]
    for name in ("env.yaml", "agent.yaml"):
        shutil.copyfile(checkpoint.parent / "params" / name, evidence / name)
    check_training_config(evidence, config, weight)
    checksum = sha256(checkpoint)
    (evidence / "checkpoint-path.txt").write_text(str(checkpoint.relative_to(ROOT)) + "\n")
    (evidence / "checkpoint.sha256").write_text(f"{checksum}  {checkpoint.relative_to(ROOT)}\n")

    print(f"I03 {group}: evaluating dev-001 with the final checkpoint", flush=True)
    evaluation = evidence / "evaluation"
    run_logged([
        sys.executable, "-u", str(ROOT / "scripts/evaluate_i02.py"),
        "--checkpoint", str(checkpoint), "--case", str(case), "--output-dir", str(evaluation),
    ], ROOT, evidence / "eval.log")
    summary_file = evaluation / "summary.json"
    if not summary_file.is_file():
        raise RuntimeError(f"Evaluation summary missing. See {evidence / 'eval.log'}")
    summary = json.loads(summary_file.read_text())
    if summary["checkpoint_sha256"] != checksum or summary["case_sha256"] != sha256(case):
        raise RuntimeError(f"Checkpoint or development case changed. See {summary_file}")
    if summary["recorded_steps"] != summary["planned_steps"]:
        raise RuntimeError(f"Incomplete development evaluation. See {summary_file}")
    result = {
        "action_rate_weight": weight,
        "training_wall_time_s": elapsed,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        **{key: summary[key] for key in POSITION_FIELDS},
        **summarize_motion(evaluation / "trajectory.csv"),
    }
    write_json(evidence / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iterations", type=int, help="Use this iteration budget for both groups.")
    args = parser.parse_args()
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive.")
    config_path = ROOT / "configs/i03-pilot.json"
    if not TRAIN.is_file():
        raise SystemExit(f"Isaac Lab training entry missing: {TRAIN}")
    config = json.loads(config_path.read_text())
    if args.max_iterations is not None:
        config["max_iterations"] = args.max_iterations
    evidence = ROOT / "evidence/i03"
    evidence.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"pilot-{stamp}-", dir=evidence))
    work = ROOT / "outputs" / run.name
    case = run / "dev-001.json"
    shutil.copyfile(ROOT / "configs/i02-dev-001.json", case)
    write_json(run / config_path.name, config)
    write_json(run / "revisions.json", {
        name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        for name, path in {"project": ROOT, "IsaacLab": LAB}.items()
    })
    print(f"I03 pilot: {run}", flush=True)
    results = {
        group: run_group(group, weight, config, case, run / group, work / group)
        for group, weight in config["action_rate_weights"].items()
    }
    summary = {
        "case_id": "dev-001",
        "seed": config["seed"],
        "max_iterations": config["max_iterations"],
        "training_env_steps_per_group": config["num_envs"] * config["num_steps_per_env"] * config["max_iterations"],
        "groups": results,
    }
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"I03 pilot completed: {run / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
