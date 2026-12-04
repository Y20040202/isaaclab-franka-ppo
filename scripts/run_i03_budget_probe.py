"""Audit A and test training budget, position reward, or parallel environment count."""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import fmean

import yaml

from evaluate_i03_pair import check_checkpoint
from run_i03_pilot import FINE_POSITION_TERM, LAB, ORIENTATION_TERM, ROOT, sha256, train_group, write_json, yaml_node

DESIGN = ROOT / "configs/i03-formal-v1.json"
SUITE = ROOT / "configs/i03-development-v1.json"
MAX_ITERATIONS = 1500
INTERMEDIATE_INDEX = 1000
SEEDS = (1000, 1001, 1002)


def reference_run(seed):
    archived = json.loads((ROOT / f"evidence/i03/formal-v1/seed-{seed}.json").read_text())
    return ROOT / "evidence/i03" / archived["references"]["A"], archived


def audit():
    suite = json.loads(SUITE.read_text())
    fields = ("pos_x", "pos_y", "pos_z", "roll", "pitch", "yaw")
    reports = []
    for seed in SEEDS:
        reference, _ = reference_run(seed)
        env = yaml.compose((reference / "A/env.yaml").read_text())
        agent = yaml.compose((reference / "A/agent.yaml").read_text())
        pose = yaml_node(env, "commands", "ee_pose")
        ranges = {field: [float(node.value) for node in yaml_node(pose, "ranges", field).value] for field in fields}
        outside = {}
        for goal in suite["goals"]:
            case = {**suite["common"], **goal}
            values = [*case["target_pos_base_m"], *case["target_rpy_base_rad"]]
            mismatched = [
                field for field, value in zip(fields, values, strict=True)
                if not ranges[field][0] - 1e-6 <= value <= ranges[field][1] + 1e-6
            ]
            if mismatched:
                outside[case["case_id"]] = mismatched
        algorithm = yaml_node(agent, "algorithm")
        policy = yaml_node(agent, "policy")
        reports.append({
            "seed": seed,
            "reference_run": reference.name,
            "training_command_ranges": ranges,
            "development_targets_outside_training_ranges": outside,
            "training_command_resample_s": [
                float(node.value) for node in yaml_node(pose, "resampling_time_range").value
            ],
            "training_observation_corruption": yaml_node(
                env, "observations", "policy", "enable_corruption",
            ).value.lower() == "true",
            "schedule": yaml_node(algorithm, "schedule").value,
            "desired_kl": float(yaml_node(algorithm, "desired_kl").value),
            "learning_rate": float(yaml_node(algorithm, "learning_rate").value),
            "num_learning_epochs": int(yaml_node(algorithm, "num_learning_epochs").value),
            "num_mini_batches": int(yaml_node(algorithm, "num_mini_batches").value),
            "actor_obs_normalization": yaml_node(policy, "actor_obs_normalization").value.lower() == "true",
            "critic_obs_normalization": yaml_node(policy, "critic_obs_normalization").value.lower() == "true",
            "action_rate_weight": float(yaml_node(env, "rewards", "action_rate", "weight").value),
            "joint_vel_weight": float(yaml_node(env, "rewards", "joint_vel", "weight").value),
        })
    print(json.dumps(reports, indent=2, allow_nan=False))


def train(seed, fine_position_std_m=None, num_envs=None):
    design = json.loads(DESIGN.read_text())
    reference, archived = reference_run(seed)
    isaaclab_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    baseline, baseline_hash = check_checkpoint(reference, "A", seed, design, isaaclab_revision)
    if baseline_hash != archived["groups"]["A"]["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint differs from the archived I03 result.")

    baseline_env = yaml.compose((reference / "A/env.yaml").read_text())
    orientation = float(yaml_node(baseline_env, "rewards", ORIENTATION_TERM, "weight").value)
    config = {**design["training"], "seed": seed, "orientation_tracking_weight": orientation}
    if num_envs is not None:
        mode = "parallel"
        if num_envs <= config["num_envs"]:
            raise ValueError(f"The parallel probe needs more than {config['num_envs']} environments.")
        config["num_envs"] = num_envs
        final_label = f"parallel-{num_envs}-599"
    elif fine_position_std_m is not None:
        mode = "precision"
        original_std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
        if not 0 < fine_position_std_m < original_std:
            raise ValueError(f"The finer position reward needs 0 < std < {original_std:g} m.")
        config["fine_position_std_m"] = fine_position_std_m
        final_label = "precision-599"
    else:
        mode = "budget"
        config["max_iterations"] = MAX_ITERATIONS
        final_label = "extended-1499"
    parent = ROOT / "evidence/i03"
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{mode}-seed{seed}-{config['max_iterations']}-", dir=parent))
    print(f"I03 {mode} run: {run}", flush=True)
    env_steps = config["num_envs"] * config["num_steps_per_env"] * config["max_iterations"]
    print(f"Training budget: {config['num_envs']} environments, {env_steps:,} environment steps.", flush=True)
    write_json(run / "training-config.json", config)
    final, final_hash, elapsed = train_group(
        "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
    )
    checkpoints = [("baseline-599", baseline, baseline_hash)]
    if mode == "budget":
        middle = final.with_name(f"model_{INTERMEDIATE_INDEX}.pt")
        if not middle.is_file() or middle.stat().st_size == 0:
            raise RuntimeError(f"Intermediate checkpoint missing: {middle}. Final checkpoint saved at {final}.")
        checkpoints.append(("extended-1000", middle, sha256(middle)))
    checkpoints.append((final_label, final, final_hash))
    write_json(run / "budget-study.json", {
        "mode": mode,
        "seed": seed,
        "baseline_run": reference.name,
        "isaaclab_revision": isaaclab_revision,
        "suite_sha256": sha256(SUITE),
        "num_envs": config["num_envs"],
        "max_iterations": config["max_iterations"],
        "training_env_steps": env_steps,
        "training_wall_time_s": elapsed,
        "checkpoints": [
            {"label": label, "path": str(path.relative_to(ROOT)), "sha256": digest}
            for label, path, digest in checkpoints
        ],
    })
    return run


def score_suite(directory, summary):
    held_at_end = []
    tail_angles = []
    for case_id in summary["case_ids"]:
        folder = directory / "cases" / case_id
        case = json.loads((folder / "summary.json").read_text())
        with (folder / "trajectory.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != case["planned_steps"] or case["recorded_steps"] != len(rows):
            raise ValueError(f"Expected a complete evaluation trajectory: {folder}")
        streak = case["hold_steps_required"]
        limit_m = case["position_limit_mm"] / 1000
        if len(rows) >= streak and all(
            float(row["position_error_m"]) <= limit_m for row in rows[-streak:]
        ):
            held_at_end.append(case_id)
        tail = rows[-math.ceil(1 / case["control_dt_s"]):]
        tail_angles.append(math.degrees(fmean(float(row["orientation_error_rad"]) for row in tail)))
    return {
        "reached": summary["reached"],
        "evaluated": summary["evaluated"],
        "held_at_end": len(held_at_end),
        "held_at_end_cases": held_at_end,
        "final_1s_mean_orientation_error_deg": fmean(tail_angles),
        **summary["full_window_means"],
    }


def evaluate(run):
    study = json.loads((run / "budget-study.json").read_text())
    if sha256(SUITE) != study["suite_sha256"]:
        raise ValueError("The development suite changed since the training run.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    if revision != study["isaaclab_revision"]:
        raise ValueError("The current Isaac Lab checkout differs from the training revision.")
    output = Path(tempfile.mkdtemp(prefix="development-", dir=run))
    scores = []
    for model in study["checkpoints"]:
        checkpoint = ROOT / model["path"]
        if sha256(checkpoint) != model["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")
        destination = output / model["label"]
        subprocess.run([
            sys.executable, "-u", str(ROOT / "scripts/evaluate_i02_suite.py"),
            "--checkpoint", str(checkpoint), "--suite", str(SUITE), "--output-dir", str(destination),
        ], cwd=ROOT, check=True)
        summary = json.loads((destination / "summary.json").read_text())
        if (summary["suite_sha256"] != study["suite_sha256"] or summary["checkpoint_sha256"] != model["sha256"]
                or summary["full_windows"] != len(summary["case_ids"])):
            raise ValueError(f"Unexpected evaluation provenance or incomplete episodes: {destination}")
        metrics = {"label": model["label"], **score_suite(destination, summary)}
        scores.append(metrics)
        print(json.dumps(metrics, allow_nan=False), flush=True)
    best = max(scores, key=lambda score: (
        score["held_at_end"], score["reached"], -score["final_1s_mean_position_error_mm"],
    ))
    report = output / "comparison.json"
    mode = study.get("mode", "budget")
    write_json(report, {"seed": study["seed"], "scores": scores, "development_choice": best["label"], "mode": mode})
    print(f"I03 {mode} comparison: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Train and evaluate one seed.")
    mode.add_argument("--evaluate-run", type=Path, help="Re-evaluate a finished run.")
    mode.add_argument("--audit", action="store_true", help="Read the saved baseline configurations without training.")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--fine-position-std", type=float, metavar="METRES",
                         help="With --seed, tighten the fine position reward and use the original 600 iterations.")
    variant.add_argument("--num-envs", type=int,
                         help="With --seed, increase the parallel environments and keep the original 600 iterations.")
    args = parser.parse_args()
    if args.seed is None and (args.fine_position_std is not None or args.num_envs is not None):
        parser.error("--fine-position-std and --num-envs are training options for --seed.")
    if args.audit:
        audit()
        return
    if args.seed is not None:
        run = train(args.seed, args.fine_position_std, args.num_envs)
    else:
        run = args.evaluate_run.resolve(strict=True)
    evaluate(run)


if __name__ == "__main__":
    main()
