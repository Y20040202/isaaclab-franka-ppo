"""Train matching Franka PPO policies and evaluate one fixed development case."""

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
POSITION_TERM = "end_effector_position_tracking"
DEFAULT_POSITION_WEIGHT = -0.2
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
        "position_tracking_weight": float(yaml_node(env, "rewards", POSITION_TERM, "weight").value),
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
        f"env.rewards.{POSITION_TERM}.weight={config['position_tracking_weight']}",
    ]
    write_json(evidence / "train-command.json", command)
    print(
        f"I03 {group}: training with action_rate={weight}, "
        f"position_tracking={config['position_tracking_weight']}",
        flush=True,
    )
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
        "position_tracking_weight": config["position_tracking_weight"],
        "training_wall_time_s": elapsed,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        **{key: summary[key] for key in POSITION_FIELDS},
        **summarize_motion(evaluation / "trajectory.csv"),
    }
    write_json(evidence / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max-iterations", type=int, help="Use this iteration budget for both groups.")
    budget.add_argument("--reference-run", type=Path, help="Inherit the budget and case from a completed pilot.")
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument("--candidate-weight", type=float, help="Train C with this action_rate weight.")
    candidate.add_argument("--position-tracking-weight", type=float, help="Train D with stronger position tracking.")
    args = parser.parse_args()
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive.")
    candidate_weight = args.candidate_weight if args.candidate_weight is not None else args.position_tracking_weight
    if (args.reference_run is None) != (candidate_weight is None):
        parser.error("A candidate weight and --reference-run must be supplied together.")
    if candidate_weight is not None and (not math.isfinite(candidate_weight) or candidate_weight >= 0):
        parser.error("The candidate weight must be finite and negative.")
    if not TRAIN.is_file():
        raise SystemExit(f"Isaac Lab training entry missing: {TRAIN}")

    revisions = {
        name: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        for name, path in {"project": ROOT, "IsaacLab": LAB}.items()
    }
    config_path = ROOT / "configs/i03-pilot.json"
    case_source = ROOT / "configs/i02-dev-001.json"
    reference_metadata = {}
    if args.reference_run is not None:
        reference = args.reference_run.resolve(strict=True)
        config_path = reference / config_path.name
        case_source = reference / "dev-001.json"
        summary_path = reference / "summary.json"
        original = json.loads(summary_path.read_text())
        reference_groups = ("A", "B") if args.candidate_weight is not None else ("C",)
        if set(original["groups"]) != set(reference_groups):
            parser.error(f"The reference run must contain completed results for {', '.join(reference_groups)}.")
        reference_revision = json.loads((reference / "revisions.json").read_text())["IsaacLab"]
        if revisions["IsaacLab"] != reference_revision:
            parser.error("The Isaac Lab revision differs from the reference run.")
        saved_config = json.loads(config_path.read_text())
        saved_position_weight = saved_config.get("position_tracking_weight", DEFAULT_POSITION_WEIGHT)
        case_checksum = sha256(case_source)
        for group in reference_groups:
            group_dir = reference / group
            summary_file = group_dir / "evaluation/summary.json"
            if json.loads(summary_file.read_text())["case_sha256"] != case_checksum:
                parser.error(f"The copied development case differs from reference group {group}.")
            effective = json.loads((group_dir / "effective-config.json").read_text())
            env = yaml.compose((group_dir / "env.yaml").read_text())
            position_weight = float(yaml_node(env, "rewards", POSITION_TERM, "weight").value)
            shared = ("num_envs", "num_steps_per_env", "max_iterations", "seed", "joint_vel_weight")
            if (
                any(effective[key] != saved_config[key] for key in shared)
                or effective["action_rate_weight"] != saved_config["action_rate_weights"][group]
                or position_weight != saved_position_weight
                or any(effective["curriculum_enabled"].values())
            ):
                parser.error(f"The saved design differs from the effective settings for reference group {group}.")
        reference_metadata = {
            "reference_run": reference.name,
            "reference_summary_sha256": sha256(summary_path),
        }

    config = json.loads(config_path.read_text())
    config.setdefault("position_tracking_weight", DEFAULT_POSITION_WEIGHT)
    if args.max_iterations is not None:
        config["max_iterations"] = args.max_iterations
    if args.candidate_weight is not None:
        if args.candidate_weight in config["action_rate_weights"].values():
            parser.error("The candidate weight already exists in the reference run.")
        config["action_rate_weights"] = {"C": args.candidate_weight}
    if args.position_tracking_weight is not None:
        if args.position_tracking_weight >= config["position_tracking_weight"]:
            parser.error("D requires a stronger position tracking penalty than C.")
        config["position_tracking_weight"] = args.position_tracking_weight
        config["action_rate_weights"] = {"D": config["action_rate_weights"]["C"]}
    evidence = ROOT / "evidence/i03"
    evidence.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"pilot-{stamp}-", dir=evidence))
    work = ROOT / "outputs" / run.name
    case = run / "dev-001.json"
    shutil.copyfile(case_source, case)
    write_json(run / config_path.name, config)
    write_json(run / "revisions.json", revisions)
    print(f"I03 pilot: {run}", flush=True)
    results = {
        group: run_group(group, weight, config, case, run / group, work / group)
        for group, weight in config["action_rate_weights"].items()
    }
    summary = {
        **reference_metadata,
        "case_id": json.loads(case.read_text())["case_id"],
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
