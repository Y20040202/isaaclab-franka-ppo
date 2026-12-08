"""Confirm the selected I04 policy against its source checkpoint on fresh goals."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from analyze_i03_checkpoints import analyze_case
from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from evaluate_i03_parallel import parallel_checkpoint
from run_i03_budget_probe import reference_run
from run_i03_pilot import LAB, ROOT, sha256, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_warm_start import EVIDENCE, SEED, TARGET_HELD_COUNTS

SUITE = ROOT / "configs/i04-delay-confirmation-v1.json"
SUITE_SHA = "e488bb61e3ae7dc2bf4eb68c37fbd78f2390cf562faa15728a32d48fd8e91af4"
PROBE_ALPHA = 0.75
ARCHIVE = EVIDENCE / "delay-warm-start-seed1002-model-200-benchmark.json"


def source_checkpoints(archive):
    selected_path = ROOT / archive["server_report"]
    selected = json.loads(selected_path.read_text())
    pair_path = ROOT / archive["comparison"]
    pair = json.loads(pair_path.read_text())
    manifest = json.loads((ROOT / pair["training_manifest"]).read_text())
    candidate = ROOT / selected["checkpoint"]
    candidate_sha = sha256(candidate)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    reference_sha = pair["checkpoint_sha256"]["original"]
    final = manifest["groups"]["curriculum"]
    if (
        selected["comparison"] != archive["comparison"]
        or selected["completed_updates"] != archive["completed_updates"]
        or selected["checkpoint_sha256"] != candidate_sha
        or selected["final_curriculum_checkpoint_sha256"] != final["checkpoint_sha256"]
        or pair["checkpoint_sha256"]["curriculum"] != final["checkpoint_sha256"]
        or candidate.parent != (ROOT / final["checkpoint"]).parent
        or candidate.name != f"model_{archive['model_index']}.pt"
        or any(d["isaaclab_revision"] != revision for d in (archive, selected, pair, manifest))
        or any(d["suite_sha256"] != archive["suite_sha256"] for d in (selected, pair, manifest))
        or pair["seed"] != SEED or manifest["seed"] != SEED or manifest["smoke"]
        or manifest["reference_checkpoint_sha256"] != reference_sha
        or any(not selected["conditions"][delay]["target_met"] for delay in TARGET_HELD_COUNTS)
    ):
        raise ValueError("The selected model and the archived comparison have different provenance.")
    _, original_run = reference_run(SEED)
    _, original, original_sha = parallel_checkpoint(SEED, revision, original_run["groups"]["A"]["checkpoint_sha256"])
    if reference_sha != original_sha:
        raise ValueError("The original checkpoint does not match the I04 warm-start source.")
    return revision, {"original": (original, original_sha), "model_200": (candidate, candidate_sha)}


def evaluate_confirmation(models, cases, output):
    case_ids = [case["case_id"] for case in cases]
    x_coordinates = sorted({case["target_pos_base_m"][0] for case in cases})
    conditions = {}
    for delay, target in TARGET_HELD_COUNTS.items():
        groups, records = {}, {}
        reference_signatures = None
        for label, (checkpoint, digest) in models.items():
            folder = output / label / f"delay-{delay}"
            evaluate(checkpoint, digest, SUITE, SUITE_SHA, folder, delay_steps=int(delay))
            groups[label], records[label], signatures = read_condition(folder, int(delay), digest, SUITE_SHA, cases)
            if reference_signatures is not None and signatures != reference_signatures:
                raise ValueError(f"The two policies used different rollout settings: {folder}")
            reference_signatures = signatures

        by_x = {}
        for x in x_coordinates:
            subset = [case["case_id"] for case in cases if case["target_pos_base_m"][0] == x]
            by_x[str(x)] = {
                "evaluated": len(subset),
                **{label: sum(rows[cid]["held_at_end"] for cid in subset) for label, rows in records.items()},
            }
        conditions[delay] = {
            "groups": groups,
            "model_200_vs_original": compare(case_ids, records["original"], records["model_200"]),
            "held_at_end_by_x_m": by_x,
            "held_at_end_target": target, "target_met": groups["model_200"]["held_at_end"] >= target,
        }
        print(json.dumps({
            "delay_steps": int(delay), "held_at_end_target": target, "target_met": conditions[delay]["target_met"],
            "groups": {
                label: {key: score[key] for key in ("reached", "held_at_end", "final_1s_mean_position_error_mm")}
                for label, score in groups.items()
            },
            "held_at_end_by_x_m": by_x,
        }), flush=True)
    return conditions


def zero_delay_failure(metrics):
    if not metrics["threshold_windows"]:
        return "never_entered"
    if not metrics["reached"]:
        return "never_held_long_enough"
    if metrics["threshold_windows"][-1]["exit_s"] is None:
        return "ended_inside_with_short_hold"
    return "reached_but_ended_outside"


def diagnose_zero_delay(run, cases):
    report_file = run / "delay-confirmation.json"
    report = json.loads(report_file.read_text())
    if report["seed"] != SEED or report["suite_sha256"] != SUITE_SHA:
        raise ValueError(f"Unexpected confirmation suite or seed: {report_file}")

    suites, recorded, signatures = [], {}, {}
    for label in ("original", "model_200"):
        folder = run / label / "delay-0"
        digest = report["checkpoint_sha256"][label]
        score, recorded[label], signatures[label] = read_condition(folder, 0, digest, SUITE_SHA, cases)
        if score != report["conditions"]["0"]["groups"][label]:
            raise ValueError(f"Verified zero-delay scores differ from the confirmation report: {folder}")
        suites.append((label, folder, digest))
    if signatures["original"] != signatures["model_200"]:
        raise ValueError("Zero-delay confirmation settings differ between policies.")

    summaries = []
    for case in cases:
        case_id = case["case_id"]
        if recorded["model_200"][case_id]["held_at_end"]:
            continue
        analysis, _ = analyze_case(run, case_id, (), suites=suites)
        original, candidate = analysis["checkpoints"]
        metrics = {
            "case_id": case_id, "target_pos_base_m": case["target_pos_base_m"],
            "original_held_at_end": original["held_at_end"],
            "failure": zero_delay_failure(candidate),
            "longest_hold_steps": candidate["longest_hold_steps"],
            "final_1s_inside_fraction": candidate["final_1s_inside_fraction"],
            "final_1s_mm": candidate["final_1s_mm"],
            "last_xyz_error_mm": candidate["last_xyz_error_mm"],
            "last_exit_s": candidate["last_exit_s"],
        }
        print(json.dumps(metrics, allow_nan=False), flush=True)
        summaries.append({**metrics, "paired_trace_metrics": analysis["checkpoints"]})

    output = Path(tempfile.mkdtemp(prefix="zero-delay-diagnostics-", dir=run))
    output_file = output / "zero-delay-diagnostics.json"
    write_json(output_file, {
        "source": str(report_file.relative_to(ROOT)), "suite_sha256": SUITE_SHA, "delay_steps": 0,
        "checkpoint_sha256": report["checkpoint_sha256"], "failed_cases": summaries,
    })
    print(f"I04 zero-delay diagnostics completed: {output_file}", flush=True)


def smoothing_probe(run, cases):
    baseline_report = json.loads((run / "delay-confirmation.json").read_text())
    archive = json.loads(ARCHIVE.read_text())
    revision, models = source_checkpoints(archive)
    checkpoint, digest = models["model_200"]
    if (
        baseline_report["seed"] != SEED or baseline_report["suite_sha256"] != SUITE_SHA
        or baseline_report["isaaclab_revision"] != revision
        or baseline_report["checkpoint_sha256"]["model_200"] != digest
        or baseline_report["selection_source"] != archive["server_report"]
    ):
        raise ValueError(f"The previous confirmation and the selected model do not match: {run}")
    case_ids = [case["case_id"] for case in cases]
    output = Path(tempfile.mkdtemp(prefix="smoothing-probe-", dir=run))
    print(f"I04 smoothing development probe: {output}", flush=True)
    conditions = {}
    for delay, threshold in TARGET_HELD_COUNTS.items():
        steps = int(delay)
        reference = run / "model_200" / f"delay-{delay}"
        before, before_rows, reference_signatures = read_condition(reference, steps, digest, SUITE_SHA, cases)
        if before != baseline_report["conditions"][delay]["groups"]["model_200"]:
            raise ValueError(f"Control rollouts differ from the saved confirmation: {reference}")
        folder = output / f"delay-{delay}"
        evaluate(checkpoint, digest, SUITE, SUITE_SHA, folder,
                 delay_steps=steps, action_smoothing_alpha=PROBE_ALPHA)
        after, after_rows, signatures = read_condition(
            folder, steps, digest, SUITE_SHA, cases, action_smoothing_alpha=PROBE_ALPHA,
        )
        if signatures != reference_signatures:
            raise ValueError(f"Rollout conditions differ from the paired control: {folder}")
        conditions[delay] = {
            "unfiltered": before, "smoothed": after,
            "smoothed_vs_unfiltered": compare(case_ids, before_rows, after_rows),
            "held_at_end_target": threshold, "target_met": after["held_at_end"] >= threshold,
        }
        print(json.dumps({
            "delay_steps": steps, "held_at_end": [before["held_at_end"], after["held_at_end"]],
            "held_at_end_target": threshold, "final_1s_mm": after["final_1s_mean_position_error_mm"],
            "target_met": conditions[delay]["target_met"],
        }), flush=True)
    report = output / "smoothing-probe.json"
    write_json(report, {
        "purpose": "post-hoc development probe prompted by confirmation trajectory diagnostics",
        "paired_control": str((run / "delay-confirmation.json").relative_to(ROOT)),
        "suite_sha256": SUITE_SHA, "isaaclab_revision": revision, "checkpoint_sha256": digest,
        "action_smoothing_alpha": PROBE_ALPHA, "conditions": conditions,
    })
    print(f"I04 smoothing development probe completed: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose-zero", type=Path, metavar="RUN",
                        help="Analyze saved zero-delay failures in a completed confirmation run.")
    mode.add_argument("--smoothing-probe", type=Path, metavar="RUN",
                      help="Compare fixed EMA with cached 0- and 1-step confirmation runs.")
    args = parser.parse_args()
    if sha256(SUITE) != SUITE_SHA:
        raise ValueError("The frozen confirmation goal suite has changed.")
    cases = load_cases(json.loads(SUITE.read_text()), [])
    if len(cases) != 24:
        raise ValueError("Expected 24 confirmation targets.")
    saved_run = args.diagnose_zero or args.smoothing_probe
    if saved_run is not None:
        run = saved_run.resolve(strict=True)
        if not run.is_relative_to(EVIDENCE):
            parser.error("Expected a confirmation run under evidence/i04.")
        if args.smoothing_probe is not None:
            smoothing_probe(run, cases)
        else:
            diagnose_zero_delay(run, cases)
        return
    archive = json.loads(ARCHIVE.read_text())
    revision, models = source_checkpoints(archive)
    output = Path(tempfile.mkdtemp(prefix="delay-confirmation-v1-", dir=EVIDENCE))
    print(f"I04 delay confirmation: {output}", flush=True)
    conditions = evaluate_confirmation(models, cases, output)
    report = output / "delay-confirmation.json"
    write_json(report, {
        "seed": SEED, "suite_sha256": SUITE_SHA, "isaaclab_revision": revision,
        "selection_source": archive["server_report"],
        "checkpoint_sha256": {label: entry[1] for label, entry in models.items()},
        "conditions": conditions, "both_targets_met": all(row["target_met"] for row in conditions.values()),
    })
    print(f"I04 delay confirmation completed: {report}", flush=True)


if __name__ == "__main__":
    main()
