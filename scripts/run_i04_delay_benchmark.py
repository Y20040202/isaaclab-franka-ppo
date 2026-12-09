"""Compare 0, 1 and 2 control-step delays on the fixed 24-target suite."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean

from evaluate_i02 import DELAY_STEPS
from evaluate_i02_suite import load_cases
from evaluate_i03_action_smoothing import INDEPENDENT_SUITE
from evaluate_i03_pair import evaluate
from evaluate_i03_parallel import changes, parallel_checkpoint, score, validated_summary
from run_i03_budget_probe import SEEDS, reference_run
from run_i03_pilot import LAB, ROOT, sha256, write_json
from verify_i04_delay import verify_rollout

EVIDENCE = ROOT / "evidence"


def read_condition(folder, delay, checkpoint_sha, suite_sha, cases, *, action_smoothing_alpha=1.0,
                   encoder_noise_std_rad=0.0, hand_mass_scale=1.0):
    ids = [case["case_id"] for case in cases]
    suite_summary = validated_summary(folder, checkpoint_sha, suite_sha, ids)
    if (
        suite_summary.get("delay_steps", 0) != delay
        or suite_summary.get("action_smoothing_alpha", 1.0) != action_smoothing_alpha
        or suite_summary.get("encoder_noise_std_rad", 0.0) != encoder_noise_std_rad
        or suite_summary.get("hand_mass_scale", 1.0) != hand_mass_scale
    ):
        raise ValueError(f"Unexpected intervention: {folder}")
    groups = score(folder, suite_summary)
    records, signatures = {}, {}
    for case in cases:
        cid = case["case_id"]
        source = folder / "cases" / cid
        summary, result = verify_rollout(
            source, delay, checkpoint_sha, action_smoothing_alpha=action_smoothing_alpha,
            encoder_noise_std_rad=encoder_noise_std_rad, hand_mass_scale=hand_mass_scale,
        )
        case_bytes = (json.dumps(case, indent=2, allow_nan=False) + "\n").encode()
        if summary["case_sha256"] != hashlib.sha256(case_bytes).hexdigest() or summary["case"] != case:
            raise ValueError(f"Unexpected case definition: {source}")
        records[cid] = result
        signatures[cid] = (
            summary["control_dt_s"], summary["planned_steps"], summary["position_limit_mm"],
            summary["hold_steps_required"], summary["initial_joint_pos_rad"],
            summary["initial_joint_vel_rad_s"], summary["observed_target_base_xyz_wxyz"],
        )
    for key in ("reached", "held_at_end"):
        if groups[f"{key}_cases"] != [cid for cid, row in records.items() if row[key]]:
            raise ValueError(f"Outcome differs from the verified trajectories: {folder}")
    return groups, records, signatures


def compare(case_ids, nominal, delayed):
    metrics = {}
    for outcome in ("reached", "held_at_end"):
        before = [cid for cid in case_ids if nominal[cid][outcome]]
        after = [cid for cid in case_ids if delayed[cid][outcome]]
        transitions = changes(case_ids, before, after)
        retained = len(transitions["retained"])
        metrics[f"{outcome}_changes"] = transitions
        metrics[f"{outcome}_nominal_retention"] = {
            "retained": retained, "nominal_successes": len(before),
            "rate": retained / len(before) if before else None,
        }
    both = metrics["reached_changes"]["retained"]
    metrics["both_reached"] = len(both)
    metrics["paired_mean_arrival_delta_s"] = (
        fmean(delayed[cid]["time_to_reach_s"] - nominal[cid]["time_to_reach_s"] for cid in both)
        if both else None
    )
    metrics["paired_mean_final_1s_error_delta_mm"] = fmean(
        delayed[cid]["final_1s_mean_position_error_mm"] - nominal[cid]["final_1s_mean_position_error_mm"]
        for cid in case_ids
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS, help="Training seed of the baseline policy.")
    args = parser.parse_args()

    archive = json.loads((EVIDENCE / "i03/parallel-precision-independent-benchmark.json").read_text())
    suite = INDEPENDENT_SUITE
    suite_sha = sha256(suite)
    if archive["suite_sha256"] != suite_sha or archive["fine_position_std_m"]["baseline"] != 0.1:
        raise ValueError("The I03 baseline scale or independent suite differs from the archived benchmark.")
    cases = load_cases(json.loads(suite.read_text()), [])
    if len(cases) != 24:
        raise ValueError("Expected 24 fixed targets.")
    ids = [case["case_id"] for case in cases]
    selected = next(row for row in archive["results"] if row["seed"] == args.seed)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    if revision != selected["isaaclab_revision"]:
        raise ValueError("Isaac Lab revision differs from the I03 evaluation.")
    _, formal = reference_run(args.seed)
    _, checkpoint, checksum = parallel_checkpoint(args.seed, revision, formal["groups"]["A"]["checkpoint_sha256"])
    if checksum != selected["checkpoint_sha256"]["baseline"]:
        raise ValueError("The resolved checkpoint differs from the archived 0.10 m baseline.")

    baseline = (ROOT / selected["comparison_file"]).parent / "baseline"
    groups, nominal, nominal_signatures = read_condition(baseline, 0, checksum, suite_sha, cases)
    for key in ("reached_cases", "held_at_end_cases"):
        if groups[key] != selected["groups"]["baseline"][key]:
            raise ValueError("Saved zero-delay results differ from the I03 archive.")
    (EVIDENCE / "i04").mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"delay-seed{args.seed}-", dir=EVIDENCE / "i04"))
    print(f"I04 paired delay outputs: {run}", flush=True)
    print(f"Reused 0-step baseline: {baseline}", flush=True)
    conditions = {"0": groups}
    records = {"0": nominal}
    comparisons = {}
    for delay in DELAY_STEPS[1:]:
        output = run / f"delay-{delay}"
        evaluate(checkpoint, checksum, suite, suite_sha, output, delay_steps=delay)
        groups, rows, signatures = read_condition(output, delay, checksum, suite_sha, cases)
        if signatures != nominal_signatures:
            raise ValueError(f"Delay {delay} used a different rollout setup from the nominal condition.")
        conditions[str(delay)] = groups
        records[str(delay)] = rows
        comparisons[str(delay)] = compare(ids, nominal, rows)

    report = {
        "seed": args.seed, "checkpoint_sha256": checksum, "suite_sha256": suite_sha,
        "isaaclab_revision": revision, "fine_position_std_m": 0.1,
        "nominal_source": str(baseline.relative_to(ROOT)),
        "conditions": conditions, "comparisons_to_zero": comparisons, "cases_by_delay": records,
    }
    path = run / "delay-comparison.json"
    write_json(path, report)
    print(json.dumps(comparisons, indent=2, allow_nan=False), flush=True)
    print(f"I04 paired delay comparison: {path}", flush=True)


if __name__ == "__main__":
    main()
