"""Compare matched nominal and gradual-delay continuations of the I04 baseline."""

import argparse
import json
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
from train_i04_delay import AUDIT_PREFIX, RAMP_PREFIX, WARM_START_PREFIX, DelaySchedule

SEED = 1002
UPDATES = 200
RAMP_START_UPDATE = 25
RAMP_UPDATES = 100
GROUPS = ("control", "curriculum")
MANIFEST = "warm-start.json"


def verify_training(log, reference_sha, num_envs, schedule):
    records = {prefix: [] for prefix in (WARM_START_PREFIX, AUDIT_PREFIX, RAMP_PREFIX)}
    with log.open() as stream:
        for line in stream:
            for prefix, rows in records.items():
                if line.startswith(prefix):
                    rows.append(json.loads(line.removeprefix(prefix)))
    warm = records[WARM_START_PREFIX]
    startup = records[AUDIT_PREFIX]
    ramp = records[RAMP_PREFIX]
    if warm != [{
        "checkpoint_sha256": reference_sha, "optimizer_restored": False, "start_iteration": 0,
    }] or [row["step"] for row in startup] != [1, 2] or not startup[0]["first_hold_checked"]:
        raise ValueError(f"Warm start or startup verification failed: {log}")
    for row in startup:
        zero, one = row["zero_step_envs"], row["one_step_envs"]
        expected = schedule.probability(row["step"] - 1)
        if (
            row["delay_probability"] != expected or zero + one != num_envs
            or (expected == 0 and one != 0)
            or (0 < expected < 1 and min(zero, one) < 1)
        ):
            raise ValueError(f"Startup delay assignment differs from the configured schedule: {log}")
    if schedule.ramp_steps:
        if (
            len(ramp) != 1 or ramp[0]["probability"] != schedule.max_probability
            or ramp[0]["control_step"] < schedule.ramp_start_step + schedule.ramp_steps
        ):
            raise ValueError(f"No verified episode reset at the end of the delay ramp: {log}")
    elif ramp:
        raise ValueError(f"Unexpected ramp records: {log}")
    return {"warm_start": warm[0], "startup_checks": startup, "first_reset_at_max": ramp[0] if ramp else None}


def train_pair(revision, suite_sha, archived, smoke):
    _, formal = reference_run(SEED)
    parent, initial, reference_sha = parallel_checkpoint(SEED, revision, formal["groups"]["A"]["checkpoint_sha256"])
    if reference_sha != archived["checkpoint_sha256"]:
        raise ValueError("The warm-start checkpoint differs from the I04 reference.")
    config = nominal_config(parent, SEED)
    config.update(num_envs=32 if smoke else config["num_envs"], max_iterations=2 if smoke else UPDATES)
    steps = config["num_steps_per_env"]
    schedules = {
        "control": DelaySchedule(max_probability=0),
        "curriculum": DelaySchedule() if smoke else DelaySchedule(0.5, RAMP_START_UPDATE * steps, RAMP_UPDATES * steps),
    }
    run = Path(tempfile.mkdtemp(prefix=f"delay-warm-start-{'smoke-' if smoke else ''}{SEED}-", dir=EVIDENCE))
    print(f"I04 delay warm-start pair: {run}", flush=True)
    write_json(run / "training-config.json", config)

    groups = {}
    for group, schedule in schedules.items():
        print(f"I04 {group} schedule: {asdict(schedule)}", flush=True)
        training_args = (
            "--i04-warm-start", str(initial), "--i04-reference-sha256", reference_sha,
            "--i04-probability", str(schedule.max_probability),
            "--i04-ramp-start-step", str(schedule.ramp_start_step),
            "--i04-ramp-steps", str(schedule.ramp_steps),
        )
        checkpoint, digest, elapsed = train_group(
            group, config["action_rate_weights"]["A"], config, run / group, ROOT / "outputs" / run.name / group,
            training_entry=TRAINER, training_args=training_args,
        )
        verification = verify_training(run / group / "train.log", reference_sha, config["num_envs"], schedule)
        groups[group] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": digest,
            "training_wall_time_s": elapsed, "schedule": asdict(schedule), **verification,
        }
    manifest = {
        "seed": SEED, "smoke": smoke, "isaaclab_revision": revision, "suite_sha256": suite_sha,
        "reference_checkpoint_sha256": reference_sha,
        "environment_steps_per_group": config["num_envs"] * config["max_iterations"] * steps,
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
    write_json(report, {
        "seed": SEED, "isaaclab_revision": revision, "suite_sha256": suite_sha,
        "checkpoint_sha256": {"original": reference_sha, **digests},
        "training_manifest": str((run / MANIFEST).relative_to(ROOT)),
        "baseline_source": archived["comparison_file"], "conditions": conditions,
    })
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
