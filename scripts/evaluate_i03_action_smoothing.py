"""Compare alpha=0.5 against the saved unfiltered I03 low-X suite."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean

from analyze_i03_checkpoints import analyze_case
from evaluate_i03_pair import evaluate
from evaluate_i03_parallel import validated_summary
from run_i03_low_x import BENCHMARK_DESIGN, EVIDENCE, MANIFEST, region_report
from run_i03_pilot import LAB, ROOT, sha256, write_json

ALPHAS = {"control": 1.0, "smoothed": 0.5}
TAIL_FIELDS = (
    "final_1s_mm",
    "final_1s_orientation_deg",
    "final_1s_joint_rms_rad_s",
    "final_1s_applied_action_delta_l2",
)


def compare_suites(control, smoothed, checksum, suite_sha, case_ids, low_x_ids):
    sources = []
    for label, directory in (("control", control), ("smoothed", smoothed)):
        summary = validated_summary(directory, checksum, suite_sha, case_ids)
        if summary.get("action_smoothing_alpha", 1.0) != ALPHAS[label]:
            raise ValueError(f"Unexpected smoothing setting in {directory}")
        sources.append((label, directory, checksum))

    groups = {label: [] for label in ALPHAS}
    cases = {}
    for case_id in case_ids:
        result, _ = analyze_case(smoothed, case_id, [], sources)
        cases[case_id] = {}
        for metrics in result["checkpoints"]:
            label = metrics["model"]
            if metrics["action_smoothing_alpha"] != ALPHAS[label]:
                raise ValueError(f"Unexpected smoothing setting in {label}/{case_id}")
            cases[case_id][label] = {key: metrics[key] for key in (
                "reached", "held_at_end", "first_hold_completed_s", "longest_hold_steps", "threshold_entries",
                *TAIL_FIELDS,
            )}
            groups[label].append(metrics)

    totals = {}
    for label, group in groups.items():
        reached = [case for case, metrics in zip(case_ids, group, strict=True) if metrics["reached"]]
        held = [case for case, metrics in zip(case_ids, group, strict=True) if metrics["held_at_end"]]
        totals[label] = {
            "reached": len(reached),
            "held_at_end": len(held),
            "reached_cases": reached,
            "held_at_end_cases": held,
            "means": {key: fmean(case[key] for case in group) for key in (*TAIL_FIELDS, "threshold_entries")},
        }
    before, after = totals["control"], totals["smoothed"]
    low_x = set(low_x_ids)
    return {
        "checkpoint_sha256": checksum,
        "suite_sha256": suite_sha,
        "action_smoothing_alpha": ALPHAS,
        "suites": {"control": str(control), "smoothed": str(smoothed)},
        "groups": totals,
        "region_count_order": ["control", "smoothed"],
        "regions": {
            "all": region_report(case_ids, before, after),
            "low_x": region_report(low_x_ids, before, after),
            "other_x": region_report([case for case in case_ids if case not in low_x], before, after),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-x-run", type=Path, required=True, help="Completed training run containing low-x-study.json.")
    parser.add_argument("--control-suite", type=Path, required=True, help="Saved evaluation of all 30 goals at alpha=1.0.")
    args = parser.parse_args()
    control = args.control_suite.resolve(strict=True)
    manifest = json.loads((args.low_x_run.resolve(strict=True) / MANIFEST).read_text())
    if manifest["smoke"]:
        raise ValueError("A full-budget low-X checkpoint is required.")
    design = json.loads(BENCHMARK_DESIGN.read_text())
    suite = ROOT / design["holdout_suite"]
    suite_sha = sha256(suite)
    if suite_sha != design["holdout_sha256"] or suite_sha != manifest["suite_sha256"]:
        raise ValueError("Target suite differs from the low-X experiment.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    if revision != manifest["isaaclab_revision"]:
        raise ValueError("Isaac Lab revision differs from the low-X run.")
    checkpoint = (ROOT / manifest["checkpoint"]).resolve(strict=True)
    checksum = sha256(checkpoint)
    if checksum != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the saved training run.")
    goals = json.loads(suite.read_text())["goals"]
    case_ids = [goal["case_id"] for goal in goals]
    low, high = manifest["training"]["extra_x_range_m"]
    low_x_ids = [goal["case_id"] for goal in goals if low <= goal["target_pos_base_m"][0] <= high]
    if len(case_ids) != 30 or len(set(case_ids)) != 30 or len(low_x_ids) != 12:
        raise ValueError("Expected 30 unique benchmark cases with 12 low-X cases.")
    summary = validated_summary(control, checksum, suite_sha, case_ids)
    if summary.get("action_smoothing_alpha", 1.0) != ALPHAS["control"]:
        raise ValueError("The saved control used smoothing.")
    run = Path(tempfile.mkdtemp(prefix="action-smoothing-benchmark-", dir=EVIDENCE))
    print(f"I03 smoothing benchmark: {run}", flush=True)
    smoothed = run / "smoothed"
    evaluate(checkpoint, checksum, suite, suite_sha, smoothed, action_smoothing_alpha=ALPHAS["smoothed"])
    report = compare_suites(control, smoothed, checksum, suite_sha, case_ids, low_x_ids)
    output = run / "comparison.json"
    write_json(output, report)
    print(json.dumps(report["regions"], indent=2, allow_nan=False), flush=True)
    print(f"I03 smoothing comparison: {output}", flush=True)


if __name__ == "__main__":
    main()
