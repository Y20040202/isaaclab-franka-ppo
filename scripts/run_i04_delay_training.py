"""Train a Franka PPO pilot with randomized 0/1-step action delay, then evaluate it separately."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

from evaluate_i02 import DELAY_STEPS
from evaluate_i02_suite import load_cases
from evaluate_i03_action_smoothing import INDEPENDENT_SUITE
from evaluate_i03_pair import evaluate
from evaluate_i03_parallel import parallel_checkpoint
from run_i03_budget_probe import SEEDS, reference_run
from run_i03_pilot import FINE_POSITION_TERM, LAB, ROOT, TRAIN, sha256, train_group, write_json, yaml_node
from run_i04_delay_benchmark import compare, read_condition
from train_i04_delay import AUDIT_PREFIX, DELAY_PROBABILITY

EVIDENCE = ROOT / "evidence/i04"
TRAINER = ROOT / "scripts/train_i04_delay.py"
MANIFEST = "delay-training.json"


def nominal_config(parent, seed):
    config = json.loads((parent / "training-config.json").read_text())
    baseline_env = yaml.compose((parent / "A/env.yaml").read_text())
    baseline_agent = yaml.compose((parent / "A/agent.yaml").read_text())
    std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
    if (
        (config["seed"], config["num_envs"], config["max_iterations"], config["num_steps_per_env"])
        != (seed, 2048, 600, 24)
        or std != 0.1
        or yaml_node(baseline_agent, "clip_actions").tag != "tag:yaml.org,2002:null"
    ):
        raise ValueError("Expected the 2048-environment nominal configuration with a 0.10 m fine reward.")
    return {**config, "fine_position_std_m": std}


def train(seed, smoke, parent, reference, revision, suite_sha):
    config = nominal_config(parent, seed)
    if smoke:
        config.update(num_envs=32, max_iterations=2)
    run = Path(tempfile.mkdtemp(prefix=f"delay-training-{'smoke-' if smoke else ''}{seed}-", dir=EVIDENCE))
    print(f"I04 delay training: {run}", flush=True)
    write_json(run / "training-config.json", config)
    checkpoint, digest, elapsed = train_group(
        "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
        training_entry=TRAINER,
    )
    with (run / "A/train.log").open() as stream:
        checks = [json.loads(line.removeprefix(AUDIT_PREFIX)) for line in stream if line.startswith(AUDIT_PREFIX)]
    if (
        [row["step"] for row in checks] != [1, 2]
        or not checks[0]["first_hold_checked"]
        or any(
            row["zero_step_envs"] < 1 or row["one_step_envs"] < 1
            or row["zero_step_envs"] + row["one_step_envs"] != config["num_envs"]
            or row["delay_probability"] != DELAY_PROBABILITY
            for row in checks
        )
    ):
        raise RuntimeError(f"Training delay did not pass its startup checks: {run / 'A/train.log'}")
    print(json.dumps(checks, ensure_ascii=False), flush=True)
    write_json(run / MANIFEST, {
        "seed": seed, "smoke": smoke, "isaaclab_revision": revision, "suite_sha256": suite_sha,
        "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest,
        "reference_checkpoint_sha256": reference, "training_wall_time_s": elapsed,
        "training_delay_probability": {"0": 1 - DELAY_PROBABILITY, "1": DELAY_PROBABILITY},
        "training_delay_granularity": "per_episode_per_environment",
        "startup_checks": checks,
        "training_env_steps": config["num_envs"] * config["max_iterations"] * config["num_steps_per_env"],
    })
    print(f"I04 delay training completed: {run / MANIFEST}", flush=True)


def evaluate_run(run, manifest, archived, revision, suite, suite_sha):
    checkpoint = ROOT / manifest["checkpoint"]
    if (
        manifest["smoke"] or manifest["suite_sha256"] != suite_sha
        or manifest["isaaclab_revision"] != revision
        or manifest["reference_checkpoint_sha256"] != archived["checkpoint_sha256"]
        or manifest["checkpoint_sha256"] != sha256(checkpoint)
    ):
        raise ValueError("Evaluation requires a complete training run with matching provenance.")
    candidate_sha = manifest["checkpoint_sha256"]
    reference_sha = manifest["reference_checkpoint_sha256"]
    baseline_path = ROOT / archived["comparison_file"]
    baseline = json.loads(baseline_path.read_text())
    if (
        baseline["seed"] != manifest["seed"] or baseline["checkpoint_sha256"] != reference_sha
        or baseline["suite_sha256"] != suite_sha or baseline["isaaclab_revision"] != revision
        or baseline["nominal_source"] != archived["nominal_source"]
    ):
        raise ValueError(f"Baseline delay benchmark differs from the archived configuration: {baseline_path}")

    cases = load_cases(json.loads(suite.read_text()), [])
    case_ids = [case["case_id"] for case in cases]
    if len(case_ids) != 24:
        raise ValueError("Expected 24 fixed targets.")
    output = Path(tempfile.mkdtemp(prefix="comparison-", dir=run))
    print(f"I04 original/candidate comparison: {output}", flush=True)
    conditions = {}
    for delay in DELAY_STEPS:
        baseline_folder = ROOT / baseline["nominal_source"] if delay == 0 else baseline_path.parent / f"delay-{delay}"
        before, before_rows, reference_signatures = read_condition(
            baseline_folder, delay, reference_sha, suite_sha, cases,
        )
        candidate_folder = output / f"delay-{delay}"
        evaluate(checkpoint, candidate_sha, suite, suite_sha, candidate_folder, delay_steps=delay)
        after, after_rows, signatures = read_condition(candidate_folder, delay, candidate_sha, suite_sha, cases)
        if signatures != reference_signatures:
            raise ValueError(f"The reference and optimized policies used different rollout settings at delay {delay}.")
        conditions[str(delay)] = {
            "baseline": before, "candidate": after, "paired_changes": compare(case_ids, before_rows, after_rows),
        }
        print(json.dumps({
            "delay_steps": delay,
            "reached": [before["reached"], after["reached"]],
            "held_at_end": [before["held_at_end"], after["held_at_end"]],
            "final_1s_mm": [group["final_1s_mean_position_error_mm"] for group in (before, after)],
        }), flush=True)
    report = output / "delay-training-comparison.json"
    write_json(report, {
        "seed": manifest["seed"], "baseline_source": archived["comparison_file"],
        "training_manifest": str((run / MANIFEST).relative_to(ROOT)),
        "checkpoint_sha256": {"baseline": reference_sha, "candidate": candidate_sha},
        "suite_sha256": suite_sha, "isaaclab_revision": revision, "conditions": conditions,
    })
    print(f"I04 delay training comparison completed: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--evaluate-run", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run two PPO iterations with 32 environments.")
    args = parser.parse_args()
    if args.smoke and args.evaluate_run:
        parser.error("--smoke requires --seed.")
    if not TRAIN.is_file():
        parser.error(f"Isaac Lab training entry missing: {TRAIN}")

    archive = json.loads((EVIDENCE / "delay-three-seed-benchmark.json").read_text())
    suite = INDEPENDENT_SUITE
    suite_sha = sha256(suite)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    if archive["suite_sha256"] != suite_sha or archive["isaaclab_revision"] != revision:
        raise ValueError("The independent suite or the current Isaac Lab revision differs from the delay benchmark.")

    if args.evaluate_run:
        run = args.evaluate_run.resolve(strict=True)
        if not run.is_relative_to(EVIDENCE):
            parser.error("Select a training run in evidence/i04.")
        manifest = json.loads((run / MANIFEST).read_text())
        reference = next(row for row in archive["results"] if row["seed"] == manifest["seed"])
        evaluate_run(run, manifest, reference, revision, suite, suite_sha)
    else:
        reference = next(row for row in archive["results"] if row["seed"] == args.seed)
        _, formal = reference_run(args.seed)
        parent, _, digest = parallel_checkpoint(args.seed, revision, formal["groups"]["A"]["checkpoint_sha256"])
        if digest != reference["checkpoint_sha256"]:
            raise ValueError("The nominal checkpoint differs from the I04 benchmark.")
        train(args.seed, args.smoke, parent, digest, revision, suite_sha)


if __name__ == "__main__":
    main()
