"""Locate the first observed losses on the six high-X I04 targets."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from evaluate_i02 import POSITION_LIMIT_M
from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from run_i03_pilot import LAB, ROOT, sha256, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_warm_start import EVIDENCE, GROUPS, INDEPENDENT_SUITE, SEED, TARGET_HELD_COUNTS

ARCHIVE = EVIDENCE / "delay-warm-start-seed1002-benchmark.json"
CASE_IDS = [f"ind-{number:03d}" for number in range(19, 25)]


def checkpoints(manifest, comparison, last_index):
    models = {}
    for group in GROUPS:
        record = manifest["groups"][group]
        final = ROOT / record["checkpoint"]
        if (
            final.name != f"model_{last_index}.pt"
            or sha256(final) != record["checkpoint_sha256"]
            or record["checkpoint_sha256"] != comparison["checkpoint_sha256"][group]
        ):
            raise ValueError(f"Final checkpoint differs from the completed comparison: {final}")
        models[group] = {}
        for path in final.parent.glob("model_*.pt"):
            match = re.fullmatch(r"model_(\d+)\.pt", path.name)
            if match and path.is_file() and path.stat().st_size:
                index = int(match[1])
                if index <= last_index:
                    models[group][index] = path
    return models


def timeline_row(folder, digest, suite_sha, cases, reference_signatures=None):
    _, results, signatures = read_condition(folder, 0, digest, suite_sha, cases)
    rows = {}
    for case_id in CASE_IDS:
        if reference_signatures is not None and signatures[case_id] != reference_signatures[case_id]:
            raise ValueError(f"Rollout settings changed for {case_id}: {folder}")
        result = results[case_id]
        summary = json.loads((folder / "cases" / case_id / "summary.json").read_text())
        rows[case_id] = {
            "entered_20mm": summary["min_position_error_mm"] <= POSITION_LIMIT_M * 1000,
            "reached": result["reached"],
            "held_at_end": result["held_at_end"],
            "longest_hold_steps": summary["longest_hold_steps"],
            "min_position_error_mm": summary["min_position_error_mm"],
            "final_1s_mean_position_error_mm": result["final_1s_mean_position_error_mm"],
        }
    return rows, signatures


def first_observed_loss(timeline, case_id):
    for before, after in zip(timeline, timeline[1:]):
        if before["cases"][case_id]["held_at_end"] and not after["cases"][case_id]["held_at_end"]:
            return {
                "last_consecutive_saved_success_after_updates": before["completed_updates"],
                "first_saved_failure_after_updates": after["completed_updates"],
                "first_saved_failure": after["cases"][case_id],
            }
    return None


def evaluate_curriculum_model(model, index, comparison_path, comparison, suite_sha, cases):
    digest = sha256(model)
    suite = INDEPENDENT_SUITE
    ids = [case["case_id"] for case in cases]
    if len(ids) != 24:
        raise ValueError("Expected the 24 frozen benchmark cases.")
    output = Path(tempfile.mkdtemp(prefix=f"curriculum-model-{index}-", dir=comparison_path.parent))
    print(f"I04 intermediate curriculum benchmark: {output}", flush=True)
    conditions = {}
    final_digest = comparison["checkpoint_sha256"]["curriculum"]
    for delay, target in TARGET_HELD_COUNTS.items():
        steps = int(delay)
        reference = comparison_path.parent / "curriculum" / f"delay-{delay}"
        before, before_rows, reference_signatures = read_condition(reference, steps, final_digest, suite_sha, cases)
        folder = output / f"delay-{delay}"
        evaluate(model, digest, suite, suite_sha, folder, delay_steps=steps)
        after, after_rows, signatures = read_condition(folder, steps, digest, suite_sha, cases)
        if signatures != reference_signatures:
            raise ValueError(f"Rollout settings differ from the final curriculum checkpoint: {folder}")
        conditions[delay] = {
            "final_curriculum": before, "intermediate_curriculum": after,
            "intermediate_vs_final": compare(ids, before_rows, after_rows),
            "held_at_end_target": target, "target_met": after["held_at_end"] >= target,
        }
        print(json.dumps({
            "delay_steps": steps, "held_at_end": after["held_at_end"],
            "evaluated": after["evaluated"], "target": target, "target_met": after["held_at_end"] >= target,
            "final_1s_mm": after["final_1s_mean_position_error_mm"],
        }), flush=True)

    report = output / "intermediate-curriculum-comparison.json"
    write_json(report, {
        "purpose": "retrospective intermediate checkpoint assessment on existing I04 targets",
        "comparison": str(comparison_path.relative_to(ROOT)), "completed_updates": index + 1,
        "checkpoint": str(model.relative_to(ROOT)), "checkpoint_sha256": digest,
        "final_curriculum_checkpoint_sha256": final_digest, "suite_sha256": suite_sha,
        "isaaclab_revision": comparison["isaaclab_revision"], "conditions": conditions,
    })
    print(f"I04 intermediate curriculum benchmark completed: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, help="Completed comparison JSON. Defaults to the archived run.")
    parser.add_argument("--evaluate-model", type=int, metavar="INDEX",
                        help="Evaluate one saved curriculum model on all 24 targets at 0 and 1 steps.")
    args = parser.parse_args()

    archive = json.loads(ARCHIVE.read_text())
    path = (args.comparison or ROOT / archive["formal"]["comparison"]).resolve(strict=True)
    suite = INDEPENDENT_SUITE
    suite_sha = sha256(suite)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=LAB, text=True).strip()
    comparison = json.loads(path.read_text())
    manifest_path = (ROOT / comparison["training_manifest"]).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    if (
        path.parent.parent != manifest_path.parent
        or manifest["smoke"] or manifest["seed"] != SEED or comparison["seed"] != SEED
        or manifest["isaaclab_revision"] != revision or comparison["isaaclab_revision"] != revision
        or manifest["suite_sha256"] != suite_sha or comparison["suite_sha256"] != suite_sha
        or manifest["reference_checkpoint_sha256"] != comparison["checkpoint_sha256"]["original"]
    ):
        raise ValueError("Expected a completed I04 warm-start comparison using the current simulator and frozen suite.")

    suite_content = json.loads(suite.read_text())
    cases = load_cases(suite_content, [])
    config = json.loads((manifest_path.parent / "training-config.json").read_text())
    last_index = config["max_iterations"] - 1
    models = checkpoints(manifest, comparison, last_index)
    if args.evaluate_model is not None:
        model = models["curriculum"].get(args.evaluate_model)
        if model is None or args.evaluate_model >= last_index:
            parser.error("--evaluate-model requires a saved intermediate curriculum checkpoint index.")
        evaluate_curriculum_model(model, args.evaluate_model, path, comparison, suite_sha, cases)
        return
    selected = load_cases(suite_content, CASE_IDS)
    original_record = json.loads((ROOT / comparison["baseline_source"]).read_text())
    original_folder = ROOT / original_record["nominal_source"]
    original_digest = comparison["checkpoint_sha256"]["original"]
    if original_record["checkpoint_sha256"] != original_digest:
        raise ValueError("The nominal policy does not match the original I04 comparison.")
    original_rows, signatures = timeline_row(original_folder, original_digest, suite_sha, cases)
    common = sorted(set(models["control"]) & set(models["curriculum"]))
    if len(common) < 2 or common[-1] != last_index:
        raise ValueError("Both groups need at least one matching intermediate checkpoint and their final model.")

    final_rows = {}
    for group in GROUPS:
        final_rows[group], _ = timeline_row(
            path.parent / group / "delay-0", comparison["checkpoint_sha256"][group], suite_sha, cases, signatures,
        )

    output = Path(tempfile.mkdtemp(prefix="checkpoint-diagnostics-", dir=path.parent))
    print(f"I04 checkpoint diagnostics: {output}", flush=True)
    print(json.dumps({
        "matched_saved_indices": common, "new_rollouts": (len(common) - 1) * len(GROUPS) * len(CASE_IDS),
    }), flush=True)
    baseline = {"checkpoint_sha256": original_digest, "completed_updates": 0, "cases": original_rows}
    timelines = {group: [baseline] for group in GROUPS}
    for index in common:
        for group in GROUPS:
            model = models[group][index]
            digest = sha256(model)
            if index == last_index:
                rows = final_rows[group]
            else:
                folder = output / group / f"model-{index}"
                evaluate(model, digest, suite, suite_sha, folder, case_ids=CASE_IDS)
                rows, _ = timeline_row(folder, digest, suite_sha, selected, signatures)
            record = {"checkpoint_sha256": digest, "completed_updates": index + 1, "cases": rows}
            timelines[group].append(record)
            print(json.dumps({
                "group": group,
                "completed_updates": index + 1,
                "held_at_end_cases": [case for case, row in rows.items() if row["held_at_end"]],
                "never_entered_cases": [case for case, row in rows.items() if not row["entered_20mm"]],
            }), flush=True)

    first_losses = {
        group: {case: first_observed_loss(timeline, case) for case in CASE_IDS}
        for group, timeline in timelines.items()
    }
    report = output / "checkpoint-diagnostics.json"
    write_json(report, {
        "comparison": str(path.relative_to(ROOT)), "case_ids": CASE_IDS,
        "delay_steps": 0, "suite_sha256": suite_sha, "isaaclab_revision": revision,
        "matched_saved_indices": common,
        "unpaired_saved_indices": {group: sorted(set(models[group]) - set(common)) for group in GROUPS},
        "timelines": timelines, "first_observed_losses": first_losses,
    })
    print(json.dumps({"first_observed_losses": first_losses}), flush=True)
    print(f"I04 checkpoint diagnostics completed: {report}", flush=True)


if __name__ == "__main__":
    main()
