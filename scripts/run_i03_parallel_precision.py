"""Train a finer position reward at the fixed 2048-environment I03 budget."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

from evaluate_i03_action_smoothing import INDEPENDENT_SUITE
from evaluate_i03_pair import evaluate as evaluate_policy
from evaluate_i03_parallel import changes, parallel_checkpoint, score, validated_summary
from run_i03_budget_probe import DESIGN, SEEDS
from run_i03_low_x import region_report
from run_i03_pilot import FINE_POSITION_TERM, LAB, ROOT, sha256, train_group, write_json, yaml_node

EVIDENCE = ROOT / "evidence/i03"
FINE_STD_M = 0.03


def evaluate_independent(run, manifest, checkpoint, reference, revision):
    seed = manifest["seed"]
    hashes = reference["checkpoint_sha256"]
    parent, baseline, baseline_sha = parallel_checkpoint(seed, revision, hashes["baseline"])
    if baseline_sha != manifest["reference_sha256"]:
        raise ValueError("The baseline checkpoint does not match the precision run.")
    reward = manifest["fine_position_std_m"]
    baseline_config = json.loads((parent / "training-config.json").read_text())
    candidate_config = json.loads((run / "training-config.json").read_text())
    if reward != {"baseline": 0.1, "precision": FINE_STD_M} or candidate_config != {
        **baseline_config, "fine_position_std_m": FINE_STD_M,
    }:
        raise ValueError("Expected matched training configurations differing only in the fine position scale.")
    for label, folder in (("baseline", parent), ("precision", run)):
        environment = yaml.compose((folder / "A/env.yaml").read_text())
        std = float(yaml_node(environment, "rewards", FINE_POSITION_TERM, "params", "std").value)
        if std != reward[label]:
            raise ValueError(f"Unexpected recorded fine position scale in {folder}.")

    suite = INDEPENDENT_SUITE
    suite_sha = sha256(suite)
    goals = json.loads(suite.read_text())["goals"]
    case_ids = [goal["case_id"] for goal in goals]
    low_x = [goal["case_id"] for goal in goals if 0.4 <= goal["target_pos_base_m"][0] <= 0.48]
    negative_y = [goal["case_id"] for goal in goals if goal["target_pos_base_m"][1] < 0]
    if len(case_ids) != 24 or len(set(case_ids)) != 24 or len(low_x) != 12 or len(negative_y) != 8:
        raise ValueError("Expected 24 independent cases with 12 low-X and eight negative-Y cases.")
    output = Path(tempfile.mkdtemp(prefix="independent-precision-", dir=run))
    print(f"I03 independent precision benchmark: {output}", flush=True)
    inputs = {
        "baseline": (baseline, baseline_sha),
        "precision": (checkpoint, manifest["checkpoint_sha256"]),
    }
    groups = {}
    for label, (policy, checksum) in inputs.items():
        folder = output / label
        evaluate_policy(policy, checksum, suite, suite_sha, folder)
        groups[label] = score(folder, validated_summary(folder, checksum, suite_sha, case_ids))

    before, after = groups["baseline"], groups["precision"]
    regions = {
        "all": region_report(case_ids, before, after),
        "low_x": region_report(low_x, before, after),
        "other_x": region_report([case for case in case_ids if case not in low_x], before, after),
        "negative_y": region_report(negative_y, before, after),
    }
    report = output / "comparison.json"
    write_json(report, {
        "seed": seed,
        "isaaclab_revision": revision,
        "suite_sha256": suite_sha,
        "checkpoint_sha256": {label: pair[1] for label, pair in inputs.items()},
        "fine_position_std_m": reward,
        "action_smoothing_alpha": 1.0,
        "groups": groups,
        "region_count_order": ["baseline", "precision"],
        "regions": regions,
    })
    print(json.dumps(regions, indent=2, allow_nan=False), flush=True)
    print(f"I03 independent precision comparison: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS, help="Train and evaluate one seed.")
    mode.add_argument("--evaluate-run", type=Path, help="Evaluate a completed training run.")
    parser.add_argument("--independent-suite", action="store_true",
                        help="Compare saved checkpoints without smoothing on the 24 fixed independent targets.")
    args = parser.parse_args()
    if args.independent_suite and args.evaluate_run is None:
        parser.error("--independent-suite requires --evaluate-run.")
    run = args.evaluate_run
    if run is not None:
        run = run.resolve(strict=True)
        manifest = json.loads((run / "precision-study.json").read_text())
        seed = manifest["seed"]
    else:
        seed = args.seed

    design = json.loads(DESIGN.read_text())
    suite = ROOT / design["holdout_suite"]
    suite_sha = sha256(suite)
    archived = json.loads((EVIDENCE / "parallel-2048-benchmark.json").read_text())
    if suite_sha != design["holdout_sha256"] or suite_sha != archived["suite_sha256"]:
        raise ValueError("Target suite differs from the frozen I03 benchmark.")
    case_ids = [goal["case_id"] for goal in json.loads(suite.read_text())["goals"]]
    if len(case_ids) != 30 or len(set(case_ids)) != 30:
        raise ValueError("Expected 30 unique benchmark cases.")
    reference = next(result for result in archived["results"] if result["seed"] == seed)
    reference_dir = (ROOT / reference["source_summary"]).parent
    reference_sha = reference["checkpoint_sha256"]["parallel"]
    if not args.independent_suite:
        before = score(reference_dir, validated_summary(reference_dir, reference_sha, suite_sha, case_ids))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()

    if run is None:
        parent, _, actual_sha = parallel_checkpoint(seed, revision, reference["checkpoint_sha256"]["baseline"])
        if actual_sha != reference_sha:
            raise ValueError("Parallel checkpoint differs from the benchmark policy.")
        config = json.loads((parent / "training-config.json").read_text())
        baseline_env = yaml.compose((parent / "A/env.yaml").read_text())
        original_std = float(yaml_node(baseline_env, "rewards", FINE_POSITION_TERM, "params", "std").value)
        if (
            config["seed"] != seed or config["num_envs"] != 2048 or config["max_iterations"] != 600
            or config.get("fine_position_std_m", original_std) != original_std
            or original_std <= FINE_STD_M
        ):
            raise ValueError("The parallel training configuration differs from the precision design.")
        config["fine_position_std_m"] = FINE_STD_M
        run = Path(tempfile.mkdtemp(prefix=f"parallel-precision-seed{seed}-", dir=EVIDENCE))
        print(f"I03 parallel precision run: {run}", flush=True)
        write_json(run / "training-config.json", config)
        checkpoint, checkpoint_sha, elapsed = train_group(
            "A", config["action_rate_weights"]["A"], config, run / "A", ROOT / "outputs" / run.name / "A",
        )
        manifest = {
            "seed": seed,
            "reference_sha256": reference_sha,
            "isaaclab_revision": revision,
            "suite_sha256": suite_sha,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": checkpoint_sha,
            "fine_position_std_m": {"baseline": original_std, "precision": FINE_STD_M},
            "training_wall_time_s": elapsed,
        }
        write_json(run / "precision-study.json", manifest)
    else:
        if (
            manifest["reference_sha256"] != reference_sha or manifest["suite_sha256"] != suite_sha
            or manifest["isaaclab_revision"] != revision
        ):
            raise ValueError("Saved run provenance differs from the benchmark or current Isaac Lab version.")
        checkpoint = ROOT / manifest["checkpoint"]
        checkpoint_sha = manifest["checkpoint_sha256"]
        if sha256(checkpoint) != checkpoint_sha:
            raise ValueError("Checkpoint hash differs from the saved training run.")

    if args.independent_suite:
        evaluate_independent(run, manifest, checkpoint, reference, revision)
        return
    output = Path(tempfile.mkdtemp(prefix="benchmark-", dir=run))
    candidate = output / "precision"
    evaluate_policy(checkpoint, checkpoint_sha, suite, suite_sha, candidate)
    after = score(candidate, validated_summary(candidate, checkpoint_sha, suite_sha, case_ids))
    result = {
        **manifest,
        "groups": {"baseline": before, "precision": after},
        "reached_changes": changes(case_ids, before["reached_cases"], after["reached_cases"]),
        "held_at_end_changes": changes(case_ids, before["held_at_end_cases"], after["held_at_end_cases"]),
    }
    report = output / "comparison.json"
    write_json(report, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print(f"I03 parallel precision comparison: {report}", flush=True)


if __name__ == "__main__":
    main()
