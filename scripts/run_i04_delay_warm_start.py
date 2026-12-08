"""Compare matched nominal and gradual-delay continuations of the I04 baseline."""

import argparse
import json
import math
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from evaluate_i02 import DELAY_STEPS
from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from evaluate_i03_parallel import parallel_checkpoint
from run_i03_budget_probe import reference_run
from run_i03_pilot import LAB, ROOT, TRAIN, sha256, train_group, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_training import EVIDENCE, INDEPENDENT_SUITE, TRAINER, nominal_config
from train_i04_delay import AUDIT_PREFIX, PHASE_PREFIX, WARM_START_PREFIX, DelaySchedule

SEED = 1002
UPDATES = 300
PHASE_ONE_UPDATES = 150
INITIAL_PROBABILITY = 0.25
SECOND_PROBABILITY = 0.50
TARGET_HELD_COUNTS = {"0": 20, "1": 12}
GROUPS = ("control", "curriculum")
MANIFEST = "warm-start.json"


def verify_training(log, reference_sha, num_envs, schedule):
    records = {prefix: [] for prefix in (WARM_START_PREFIX, AUDIT_PREFIX, PHASE_PREFIX)}
    with log.open() as stream:
        for line in stream:
            for prefix, rows in records.items():
                if line.startswith(prefix):
                    rows.append(json.loads(line.removeprefix(prefix)))
    warm = records[WARM_START_PREFIX]
    startup = records[AUDIT_PREFIX]
    phases = records[PHASE_PREFIX]
    if (
        len(warm) != 1 or [row["step"] for row in startup] != [1, 2]
        or not startup[0]["first_hold_checked"]
    ):
        raise ValueError(f"Warm start or startup verification failed: {log}")
    restored = warm[0]
    if (
        restored["checkpoint_sha256"] != reference_sha
        or restored["optimizer_restored"] is not True
        or restored["optimizer_parameter_states"] < 1
        or restored["source_iteration"] != 599
        or restored["start_iteration"] != 0
        or restored["learning_rate_schedule"] != "adaptive"
        or not 0 < restored["learning_rate"] < math.inf
        or len(restored["exploration_std"]) != 7
        or not all(0 < std < math.inf for std in restored["exploration_std"])
    ):
        raise ValueError(f"Restored PPO state differs from the warm-start design: {log}")
    for row in startup:
        zero, one = row["zero_step_envs"], row["one_step_envs"]
        expected = schedule.initial_probability
        if (
            row["delay_probability"] != expected or zero + one != num_envs
            or (expected == 0 and one != 0)
            or (0 < expected < 1 and min(zero, one) < 1)
        ):
            raise ValueError(f"Startup delay assignment differs from the configured schedule: {log}")
    if schedule.switch_step is not None:
        if (
            [row["stage"] for row in phases] != ["switch", "after_episode_window"]
            or phases[0]["control_step"] != schedule.switch_step
            or phases[1]["control_step"] != schedule.switch_step + phases[0]["max_episode_control_steps"]
            or phases[1]["environments_reset_under_second_probability"] != num_envs
            or any(
                row["delay_probability"] != schedule.second_probability
                or row["zero_step_envs"] + row["one_step_envs"] != num_envs
                for row in phases
            )
            or min(phases[1]["zero_step_envs"], phases[1]["one_step_envs"]) < 1
        ):
            raise ValueError(f"The phase switch or post-reset delay assignments could not be verified: {log}")
    elif phases:
        raise ValueError(f"Unexpected probability switch: {log}")
    return {"warm_start": restored, "startup_checks": startup, "phase_checks": phases}


def train_pair(revision, suite_sha, archived, smoke):
    _, formal = reference_run(SEED)
    parent, initial, reference_sha = parallel_checkpoint(SEED, revision, formal["groups"]["A"]["checkpoint_sha256"])
    if reference_sha != archived["checkpoint_sha256"]:
        raise ValueError("The warm-start checkpoint differs from the I04 reference.")
    config = nominal_config(parent, SEED)
    config["max_iterations"] = UPDATES
    phase_one_updates = PHASE_ONE_UPDATES
    if smoke:
        # Cover the probability switch and a full reset window in just two PPO updates.
        config.update(num_envs=32, max_iterations=2, episode_length_s=0.5)
        phase_one_updates = 1
    steps = config["num_steps_per_env"]
    schedules = {
        "control": DelaySchedule(initial_probability=0),
        "curriculum": DelaySchedule(INITIAL_PROBABILITY, phase_one_updates * steps, SECOND_PROBABILITY),
    }
    run = Path(tempfile.mkdtemp(prefix=f"delay-warm-start-{'smoke-' if smoke else ''}{SEED}-", dir=EVIDENCE))
    print(f"I04 delay warm-start pair: {run}", flush=True)
    write_json(run / "training-config.json", config)

    groups = {}
    for group, schedule in schedules.items():
        print(f"I04 {group} schedule: {asdict(schedule)}", flush=True)
        training_args = [
            "--i04-warm-start", str(initial), "--i04-reference-sha256", reference_sha,
            "--i04-probability", str(schedule.initial_probability),
        ]
        if schedule.switch_step is not None:
            training_args.extend((
                "--i04-switch-step", str(schedule.switch_step),
                "--i04-second-probability", str(schedule.second_probability),
            ))
        checkpoint, digest, elapsed = train_group(
            group, config["action_rate_weights"]["A"], config, run / group, ROOT / "outputs" / run.name / group,
            training_entry=TRAINER, training_args=training_args,
        )
        verification = verify_training(run / group / "train.log", reference_sha, config["num_envs"], schedule)
        print(json.dumps({"group": group, **verification}, allow_nan=False), flush=True)
        groups[group] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest,
            "training_wall_time_s": elapsed, "schedule": asdict(schedule), **verification,
        }
    if groups["control"]["warm_start"] != groups["curriculum"]["warm_start"]:
        raise ValueError("Both training arms must restore the same model and optimizer state.")
    manifest = {
        "design": "i04-warm-start-staged-300-v1",
        "seed": SEED, "smoke": smoke, "isaaclab_revision": revision, "suite_sha256": suite_sha,
        "reference_checkpoint_sha256": reference_sha,
        "environment_steps_per_group": config["num_envs"] * config["max_iterations"] * steps,
        "candidate_min_held_at_end_targets": TARGET_HELD_COUNTS,
        "groups": groups,
    }
    write_json(run / MANIFEST, manifest)
    print(f"I04 warm-start training completed: {run / MANIFEST}", flush=True)
    return run, manifest


def evaluate_pair(run, manifest, archived, revision, suite_sha):
    reference_sha = archived["checkpoint_sha256"]
    if (
        manifest["smoke"] or manifest["seed"] != SEED or manifest["isaaclab_revision"] != revision
        or manifest["suite_sha256"] != suite_sha or manifest["reference_checkpoint_sha256"] != reference_sha
    ):
        raise ValueError("Expected a complete warm-start run with matching provenance.")
    checkpoints = {group: ROOT / manifest["groups"][group]["checkpoint"] for group in GROUPS}
    digests = {group: manifest["groups"][group]["checkpoint_sha256"] for group in GROUPS}
    if any(sha256(checkpoints[group]) != digests[group] for group in GROUPS):
        raise ValueError("A warm-start checkpoint has changed since training.")

    suite = INDEPENDENT_SUITE
    cases = load_cases(json.loads(suite.read_text()), [])
    case_ids = [case["case_id"] for case in cases]
    if len(case_ids) != 24:
        raise ValueError("Expected 24 fixed targets.")
    baseline_run = (ROOT / archived["comparison_file"]).parent
    output = Path(tempfile.mkdtemp(prefix="comparison-", dir=run))
    print(f"I04 warm-start comparison: {output}", flush=True)
    conditions = {}
    for delay in DELAY_STEPS:
        baseline = ROOT / archived["nominal_source"] if delay == 0 else baseline_run / f"delay-{delay}"
        score, records, baseline_signatures = read_condition(baseline, delay, reference_sha, suite_sha, cases)
        scores, rows = {"original": score}, {"original": records}
        for group in GROUPS:
            folder = output / group / f"delay-{delay}"
            folder.parent.mkdir(exist_ok=True)
            evaluate(checkpoints[group], digests[group], suite, suite_sha, folder, delay_steps=delay)
            scores[group], rows[group], signatures = read_condition(folder, delay, digests[group], suite_sha, cases)
            if signatures != baseline_signatures:
                raise ValueError(f"Rollout settings differ from the I04 reference: {folder}")
        conditions[str(delay)] = {
            "scores": scores,
            "control_vs_original": compare(case_ids, rows["original"], rows["control"]),
            "curriculum_vs_original": compare(case_ids, rows["original"], rows["curriculum"]),
            "curriculum_vs_control": compare(case_ids, rows["control"], rows["curriculum"]),
        }
        print(json.dumps({
            "delay_steps": delay,
            "results": {
                group: {
                    "reached": score["reached"], "held_at_end": score["held_at_end"],
                    "final_1s_mm": score["final_1s_mean_position_error_mm"],
                }
                for group, score in scores.items()
            },
        }), flush=True)
    report = output / "warm-start-comparison.json"
    summary = {
        "seed": SEED, "isaaclab_revision": revision, "suite_sha256": suite_sha,
        "checkpoint_sha256": {"original": reference_sha, **digests},
        "training_manifest": str((run / MANIFEST).relative_to(ROOT)),
        "baseline_source": archived["comparison_file"], "conditions": conditions,
    }
    if "candidate_min_held_at_end_targets" in manifest:
        summary["candidate_targets"] = {
            delay: {
                "target": target,
                "observed": conditions[delay]["scores"]["curriculum"]["held_at_end"],
                "met": conditions[delay]["scores"]["curriculum"]["held_at_end"] >= target,
            }
            for delay, target in manifest["candidate_min_held_at_end_targets"].items()
        }
    write_json(report, summary)
    print(f"I04 warm-start comparison completed: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Test both warm starts with 32 environments and two updates.")
    mode.add_argument("--evaluate-run", type=Path, help="Evaluate a completed training pair without retraining.")
    args = parser.parse_args()
    if not TRAIN.is_file():
        parser.error(f"Isaac Lab training entry missing: {TRAIN}")
    archive = json.loads((EVIDENCE / "delay-three-seed-benchmark.json").read_text())
    suite_sha = sha256(INDEPENDENT_SUITE)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    if archive["suite_sha256"] != suite_sha or archive["isaaclab_revision"] != revision:
        raise ValueError("The current suite or Isaac Lab revision differs from the I04 benchmark.")
    archived = next(row for row in archive["results"] if row["seed"] == SEED)
    if args.evaluate_run:
        run = args.evaluate_run.resolve(strict=True)
        if not run.is_relative_to(EVIDENCE):
            parser.error("Select a warm-start run in evidence/i04.")
        manifest = json.loads((run / MANIFEST).read_text())
    else:
        run, manifest = train_pair(revision, suite_sha, archived, args.smoke)
    if not args.smoke:
        evaluate_pair(run, manifest, archived, revision, suite_sha)


if __name__ == "__main__":
    main()
