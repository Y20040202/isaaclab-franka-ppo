"""Evaluate a matched I03 A/C pair on the frozen 30-goal suite."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import yaml

from run_i03_pilot import LAB, POSITION_TERM, ROOT, sha256, yaml_node

GROUPS = ("A", "C")
METRICS = (
    "reached", "time_to_reach_s", "min_position_error_mm",
    "final_1s_mean_position_error_mm", "mean_policy_action_delta_l2", "joint_velocity_rms_rad_s",
)


def check_checkpoint(reference, group, seed, design, isaaclab_revision):
    directory = reference / group
    revision = json.loads((reference / "revisions.json").read_text())["IsaacLab"]
    if revision != isaaclab_revision:
        raise ValueError(f"Isaac Lab revision differs from the training revision for {directory}.")
    effective = json.loads((directory / "effective-config.json").read_text())
    env = yaml.compose((directory / "env.yaml").read_text())
    observed = {
        **effective, "position_tracking_weight": float(yaml_node(env, "rewards", POSITION_TERM, "weight").value),
    }
    expected = {name: design["training"][name] for name in (
        "num_envs", "num_steps_per_env", "max_iterations", "joint_vel_weight", "position_tracking_weight",
    )}
    expected.update(seed=seed, environment_seed=seed, action_rate_weight=design["training"]["action_rate_weights"][group])
    mismatch = [key for key, value in expected.items() if observed.get(key) != value]
    if mismatch or any(effective["curriculum_enabled"].values()):
        raise ValueError(f"Training configuration differs from the frozen design for group {group}: {directory}")

    checkpoint = (ROOT / (directory / "checkpoint-path.txt").read_text().strip()).resolve(strict=True)
    checksum = sha256(checkpoint)
    logged_checksum = (directory / "checkpoint.sha256").read_text().split()[0]
    evaluation = json.loads((directory / "evaluation/summary.json").read_text())
    if checkpoint.name != f"model_{expected['max_iterations'] - 1}.pt" or not (
        checksum == logged_checksum == evaluation["checkpoint_sha256"]
    ):
        raise ValueError(f"Checkpoint does not match the final trained model for group {group}: {checkpoint}")
    return checkpoint, checksum


def evaluate(
    checkpoint, checksum, suite, suite_checksum, output, *, action_smoothing_alpha=1.0, delay_steps=0,
    case_ids=(), encoder_noise_std_rad=0.0, hand_mass_scale=1.0, guard_mode=None,
):
    command = [
        sys.executable, "-u", str(ROOT / "scripts/evaluate_i02_suite.py"),
        "--suite", str(suite), "--checkpoint", str(checkpoint), "--output-dir", str(output),
    ]
    if action_smoothing_alpha != 1.0:
        command.extend(("--action-smoothing-alpha", str(action_smoothing_alpha)))
    if delay_steps:
        command.extend(("--delay-steps", str(delay_steps)))
    if case_ids:
        command.extend(("--case-id", *case_ids))
    if encoder_noise_std_rad:
        command.extend(("--encoder-noise-std-rad", str(encoder_noise_std_rad)))
    if hand_mass_scale != 1.0:
        command.extend(("--hand-mass-scale", str(hand_mass_scale)))
    if guard_mode:
        command.extend(("--guard-mode", guard_mode))
    subprocess.run(command, cwd=ROOT, check=True)
    summary = json.loads((output / "summary.json").read_text())
    if summary["suite_sha256"] != suite_checksum or summary["checkpoint_sha256"] != checksum:
        raise RuntimeError(f"Suite or checkpoint changed during evaluation: {output}")
    if summary.get("action_smoothing_alpha", 1.0) != action_smoothing_alpha:
        raise RuntimeError(f"Unexpected smoothing setting: {output}")
    if summary.get("delay_steps", 0) != delay_steps:
        raise RuntimeError(f"Unexpected delay setting: {output}")
    if summary.get("encoder_noise_std_rad", 0.0) != encoder_noise_std_rad:
        raise RuntimeError(f"Unexpected encoder noise setting: {output}")
    if summary.get("hand_mass_scale", 1.0) != hand_mass_scale:
        raise RuntimeError(f"Unexpected hand mass scale: {output}")
    if summary.get("guard_mode") != guard_mode:
        raise RuntimeError(f"Unexpected simulation guard settings: {output}")
    return summary


def pair_episodes(run, summaries, expected_ids):
    tables = {}
    for group in GROUPS:
        with (run / group / "episodes.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        tables[group] = {row["case_id"]: row for row in rows}
        if [row["case_id"] for row in rows] != expected_ids or summaries[group]["case_ids"] != expected_ids:
            raise ValueError(f"Unexpected episode cases for group {group}.")
    paired = [{group: tables[group][case_id] for group in GROUPS} for case_id in expected_ids]
    with (run / "pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", *(f"{group}_{name}" for group in GROUPS for name in METRICS)])
        for case_id, row in zip(expected_ids, paired, strict=True):
            writer.writerow([case_id, *(row[group][name] for group in GROUPS for name in METRICS)])

    both = [row for row in paired if all(row[group]["reached"] == "True" for group in GROUPS)]
    complete = [
        row for row in paired
        if all(row[group]["recorded_steps"] == row[group]["planned_steps"] for group in GROUPS)
    ]
    paired_deltas = {}
    for metric in ("final_1s_mean_position_error_mm", "mean_policy_action_delta_l2", "joint_velocity_rms_rad_s"):
        paired_deltas[metric] = fmean(float(row["C"][metric]) - float(row["A"][metric]) for row in complete) if complete else None
    paired_deltas["time_to_reach_s"] = fmean(
        float(row["C"]["time_to_reach_s"]) - float(row["A"]["time_to_reach_s"]) for row in both
    ) if both else None
    return {
        "complete_window_pairs": len(complete),
        "both_reached": len(both),
        "A_only_reached": sum(row["A"]["reached"] == "True" and row["C"]["reached"] == "False" for row in paired),
        "C_only_reached": sum(row["C"]["reached"] == "True" and row["A"]["reached"] == "False" for row in paired),
        "mean_C_minus_A": paired_deltas,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--a-run", type=Path, required=True, help="Training run containing its A checkpoint.")
    parser.add_argument("--c-run", type=Path, required=True, help="Training run containing its C checkpoint.")
    args = parser.parse_args()
    design_path = ROOT / "configs/i03-formal-v1.json"
    design = json.loads(design_path.read_text())
    if args.seed not in design["seeds"]:
        parser.error(f"Expected a frozen training seed from {design['seeds']}.")
    suite = ROOT / design["holdout_suite"]
    if sha256(suite) != design["holdout_sha256"]:
        parser.error("Holdout suite differs from the frozen design.")
    expected_ids = [goal["case_id"] for goal in json.loads(suite.read_text())["goals"]]
    if len(expected_ids) != 30 or len(set(expected_ids)) != 30:
        parser.error("Expected 30 unique frozen holdout cases.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    references = {group: path.resolve(strict=True) for group, path in zip(GROUPS, (args.a_run, args.c_run), strict=True)}
    models = {
        group: check_checkpoint(reference, group, args.seed, design, revision)
        for group, reference in references.items()
    }

    evidence = ROOT / "evidence/i03"
    evidence.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"formal-{args.seed}-{stamp}-", dir=evidence))
    (run / design_path.name).write_bytes(design_path.read_bytes())
    print(f"I03 formal pair: {run}", flush=True)
    summaries = {}
    for group, (checkpoint, checksum) in models.items():
        print(f"I03 formal group {group}: {checkpoint}", flush=True)
        summaries[group] = evaluate(checkpoint, checksum, suite, design["holdout_sha256"], run / group)
    result = {
        "design_id": design["design_id"], "seed": args.seed, "holdout_sha256": design["holdout_sha256"],
        "references": {group: reference.name for group, reference in references.items()},
        "groups": {group: {key: summary[key] for key in (
            "checkpoint_sha256", "evaluated", "full_windows", "reached", "full_window_means",
        )} for group, summary in summaries.items()},
        **pair_episodes(run, summaries, expected_ids),
    }
    (run / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"I03 formal pair completed: {run / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
