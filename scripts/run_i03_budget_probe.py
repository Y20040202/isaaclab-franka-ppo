"""Probe a longer budget or a finer position reward against A on the development suite."""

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


def train(seed, fine_position_std_m=None):
    design = json.loads(DESIGN.read_text())
    archived = json.loads((ROOT / f"evidence/i03/formal-v1/seed-{seed}.json").read_text())
    reference = ROOT / "evidence/i03" / archived["references"]["A"]
    isaaclab_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    baseline, baseline_hash = check_checkpoint(reference, "A", seed, design, isaaclab_revision)
    if baseline_hash != archived["groups"]["A"]["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint differs from the archived I03 result.")

    baseline_env = yaml.compose((reference / "A/env.yaml").read_text())
    orientation = float(yaml_node(baseline_env, "rewards", ORIENTATION_TERM, "weight").value)
    config = {**design["training"], "seed": seed, "orientation_tracking_weight": orientation}
    if fine_position_std_m is None:
        mode = "budget"
        config["max_iterations"] = MAX_ITERATIONS
        final_label = "extended-1499"
    else:
        mode = "precision"
        original_std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
        if not 0 < fine_position_std_m < original_std:
            raise ValueError(f"The finer position reward needs 0 < std < {original_std:g} m.")
        config["fine_position_std_m"] = fine_position_std_m
        final_label = "precision-599"
    parent = ROOT / "evidence/i03"
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{mode}-seed{seed}-{config['max_iterations']}-", dir=parent))
    print(f"I03 {mode} run: {run}", flush=True)
    write_json(run / "training-config.json", config)
    final, final_hash, elapsed = train_group(
        "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
    )
    checkpoints = [("baseline-599", baseline, baseline_hash)]
    if fine_position_std_m is None:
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
    mode.add_argument("--seed", type=int, choices=(1000, 1001, 1002), help="Train and evaluate one seed.")
    mode.add_argument("--evaluate-run", type=Path, help="Re-evaluate a finished run.")
    parser.add_argument("--fine-position-std", type=float, metavar="METRES",
                        help="With --seed, tighten the fine position reward and use the original 600 iterations.")
    args = parser.parse_args()
    if args.evaluate_run is not None and args.fine_position_std is not None:
        parser.error("--fine-position-std is a training option for --seed.")
    run = train(args.seed, args.fine_position_std) if args.seed is not None else args.evaluate_run.resolve(strict=True)
    evaluate(run)


if __name__ == "__main__":
    main()
