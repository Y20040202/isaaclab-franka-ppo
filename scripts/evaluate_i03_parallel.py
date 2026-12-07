"""Compare the fixed 2048-environment policies with A on the I03 benchmark."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean

from evaluate_i02 import POSITION_LIMIT_M
from evaluate_i03_pair import evaluate as evaluate_policy
from run_i03_budget_probe import DESIGN, SEEDS, reference_run, score_suite
from run_i03_pilot import LAB, ROOT, sha256, write_json

EVIDENCE = ROOT / "evidence/i03"
METRICS = ("final_1s_mean_position_error_mm", "final_1s_mean_orientation_error_deg", "mean_policy_action_delta_l2")


def validated_summary(directory, checkpoint_sha, suite_sha, case_ids):
    summary = json.loads((directory / "summary.json").read_text())
    if (
        summary["checkpoint_sha256"] != checkpoint_sha
        or summary["suite_sha256"] != suite_sha
        or summary["case_ids"] != case_ids
        or summary["full_windows"] != len(case_ids)
    ):
        raise ValueError(f"Benchmark provenance differs or an evaluation is incomplete: {directory}")
    return summary


def parallel_checkpoint(seed, revision, baseline_sha):
    development = json.loads((EVIDENCE / f"parallel-2048-seed-{seed}.json").read_text())
    run = (ROOT / development["comparison_file"]).parent.parent
    manifest = json.loads((run / "budget-study.json").read_text())
    if (
        manifest["seed"] != seed
        or manifest["mode"] != "parallel"
        or manifest["num_envs"] != 2048
        or manifest["max_iterations"] != 600
        or manifest["isaaclab_revision"] != revision
    ):
        raise ValueError(f"Unexpected parallel training manifest: {run}")
    models = {model["label"]: model for model in manifest["checkpoints"]}
    model = models["parallel-2048-599"]
    checkpoint = ROOT / model["path"]
    if models["baseline-599"]["sha256"] != baseline_sha or sha256(checkpoint) != model["sha256"]:
        raise ValueError(f"Checkpoint hash differs for seed {seed}.")
    return run, checkpoint, model["sha256"]


def prepare(seed, revision, suite_sha, case_ids):
    _, formal = reference_run(seed)
    if formal["holdout_sha256"] != suite_sha:
        raise ValueError(f"Archived benchmark hash differs for seed {seed}.")
    baseline_sha = formal["groups"]["A"]["checkpoint_sha256"]
    baseline = EVIDENCE / formal["run"] / "A"
    validated_summary(baseline, baseline_sha, suite_sha, case_ids)
    _, checkpoint, checkpoint_sha = parallel_checkpoint(seed, revision, baseline_sha)
    return seed, baseline, baseline_sha, checkpoint, checkpoint_sha


def score(directory, summary):
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["case_id"] for row in rows] != summary["case_ids"]:
        raise ValueError(f"Unexpected benchmark case list: {directory}")
    reached = [row["case_id"] for row in rows if row["reached"] == "True"]
    metrics = score_suite(directory, summary)
    if len(reached) != metrics["reached"]:
        raise ValueError(f"Inconsistent benchmark reach count: {directory}")
    limit_mm = POSITION_LIMIT_M * 1000
    entered = {row["case_id"] for row in rows if float(row["min_position_error_mm"]) <= limit_mm}
    reached_set = set(reached)
    held = set(metrics["held_at_end_cases"])
    if not held <= reached_set <= entered:
        raise ValueError(f"Inconsistent benchmark threshold results: {directory}")
    case_ids = summary["case_ids"]
    outcomes = {
        "never_entered": [case for case in case_ids if case not in entered],
        "entered_without_reaching": [case for case in case_ids if case in entered - reached_set],
        "reached_without_holding_at_end": [case for case in reached if case not in held],
        "held_at_end": metrics["held_at_end_cases"],
    }
    return {
        **metrics,
        "reached_cases": reached,
        "threshold_outcomes": {name: {"count": len(ids), "cases": ids} for name, ids in outcomes.items()},
    }


def changes(case_ids, baseline, parallel):
    before, after = set(baseline), set(parallel)
    return {
        "retained": [case for case in case_ids if case in before and case in after],
        "new": [case for case in case_ids if case not in before and case in after],
        "lost": [case for case in case_ids if case in before and case not in after],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Evaluate one seed. The default evaluates all three.")
    args = parser.parse_args()
    seeds = SEEDS if args.seed is None else (args.seed,)
    design = json.loads(DESIGN.read_text())
    suite = ROOT / design["holdout_suite"]
    suite_sha = sha256(suite)
    if suite_sha != design["holdout_sha256"]:
        raise ValueError("Benchmark suite differs from the frozen I03 design.")
    case_ids = [goal["case_id"] for goal in json.loads(suite.read_text())["goals"]]
    if len(case_ids) != 30 or len(set(case_ids)) != 30:
        raise ValueError("Expected 30 unique benchmark cases.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    inputs = [prepare(seed, revision, suite_sha, case_ids) for seed in seeds]
    output = Path(tempfile.mkdtemp(prefix="parallel-2048-benchmark-", dir=EVIDENCE))
    print(f"I03 parallel benchmark: {output}", flush=True)
    results = []
    for seed, baseline, baseline_sha, checkpoint, checkpoint_sha in inputs:
        print(f"I03 parallel benchmark seed {seed}: {checkpoint}", flush=True)
        old_summary = validated_summary(baseline, baseline_sha, suite_sha, case_ids)
        before = score(baseline, old_summary)
        candidate = output / f"seed-{seed}"
        evaluate_policy(checkpoint, checkpoint_sha, suite, suite_sha, candidate)
        new_summary = validated_summary(candidate, checkpoint_sha, suite_sha, case_ids)
        after = score(candidate, new_summary)
        result = {
            "seed": seed,
            "checkpoint_sha256": {"baseline": baseline_sha, "parallel": checkpoint_sha},
            "groups": {"baseline": before, "parallel": after},
            "reached_changes": changes(case_ids, before["reached_cases"], after["reached_cases"]),
            "held_at_end_changes": changes(case_ids, before["held_at_end_cases"], after["held_at_end_cases"]),
        }
        write_json(candidate / "comparison.json", result)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)

    totals = {
        group: {
            **{key: sum(result["groups"][group][key] for result in results)
               for key in ("evaluated", "reached", "held_at_end")},
            **{key: fmean(result["groups"][group][key] for result in results) for key in METRICS},
        }
        for group in ("baseline", "parallel")
    }
    report = {"suite_sha256": suite_sha, "seeds": list(seeds), "groups": totals, "results": results}
    write_json(output / "comparison.json", report)
    print(json.dumps(totals, indent=2, allow_nan=False), flush=True)
    print(f"I03 parallel benchmark comparison: {output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
