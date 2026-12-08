"""Confirm the frozen I04 EMA policy on new goals and measure two-step stress."""

import argparse
import json
import tempfile
from pathlib import Path

from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from run_i03_pilot import ROOT, sha256, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_confirmation import ARCHIVE, EVIDENCE, PROBE_ALPHA, SEED, SUITE_SHA, source_checkpoints
from run_i04_delay_warm_start import TARGET_HELD_COUNTS

SUITE = ROOT / "configs/i04-ema-confirmation-v1.json"
CONFIRMATION_SHA = "b7831c53d02d3f3dc8fdb6a61113d62d9b01ac44eb7eff6b5f21a149977d29ce"
DEVELOPMENT = EVIDENCE / "delay-confirmation-v1-smoothing-probe.json"


def frozen_checkpoint(development):
    report = json.loads((ROOT / development["server_report"]).read_text())
    revision, models = source_checkpoints(json.loads(ARCHIVE.read_text()))
    checkpoint, digest = models["model_200"]
    if (
        development["action_smoothing_alpha"] != PROBE_ALPHA
        or development["isaaclab_revision"] != revision or report["isaaclab_revision"] != revision
        or development["suite_sha256"] != SUITE_SHA or report["suite_sha256"] != SUITE_SHA
        or report["action_smoothing_alpha"] != PROBE_ALPHA or report["checkpoint_sha256"] != digest
        or report["paired_control"] != development["unfiltered_server_report"]
        or any(
            not report["conditions"][delay]["target_met"]
            or report["conditions"][delay]["smoothed"]["held_at_end"]
            != development["conditions"][delay]["smoothed"]["held_at_end"]
            for delay in TARGET_HELD_COUNTS
        )
    ):
        raise ValueError("The development evidence does not match the frozen checkpoint and smoothing configuration.")
    return revision, checkpoint, digest


def evaluate_matrix(checkpoint, digest, cases, output):
    ids = [case["case_id"] for case in cases]
    x_coordinates = sorted({case["target_pos_base_m"][0] for case in cases})
    conditions = {}
    for delay in (0, 1, 2):
        groups, records, signatures = {}, {}, {}
        for label, alpha in (("unfiltered", 1.0), ("smoothed", PROBE_ALPHA)):
            folder = output / label / f"delay-{delay}"
            evaluate(checkpoint, digest, SUITE, CONFIRMATION_SHA, folder,
                     delay_steps=delay, action_smoothing_alpha=alpha)
            groups[label], records[label], signatures[label] = read_condition(
                folder, delay, digest, CONFIRMATION_SHA, cases, action_smoothing_alpha=alpha,
            )
        if signatures["unfiltered"] != signatures["smoothed"]:
            raise ValueError(f"Paired rollout settings differ at delay {delay}.")

        by_x = {}
        for x in x_coordinates:
            subset = [case["case_id"] for case in cases if case["target_pos_base_m"][0] == x]
            by_x[str(x)] = {
                "evaluated": len(subset),
                **{label: sum(rows[cid]["held_at_end"] for cid in subset) for label, rows in records.items()},
            }
        row = {
            "groups": groups, "smoothed_vs_unfiltered": compare(ids, records["unfiltered"], records["smoothed"]),
            "held_at_end_by_x_m": by_x,
        }
        threshold = TARGET_HELD_COUNTS.get(str(delay))
        if threshold is not None:
            row.update(held_at_end_target=threshold, target_met=groups["smoothed"]["held_at_end"] >= threshold)
        conditions[str(delay)] = row
        print(json.dumps({
            "delay_steps": delay,
            "groups": {
                label: {key: score[key] for key in ("reached", "held_at_end", "final_1s_mean_position_error_mm")}
                for label, score in groups.items()
            },
            "held_at_end_by_x_m": by_x,
            **{key: row[key] for key in ("held_at_end_target", "target_met") if key in row},
        }), flush=True)
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if sha256(SUITE) != CONFIRMATION_SHA:
        raise ValueError("The frozen EMA confirmation suite has changed.")
    cases = load_cases(json.loads(SUITE.read_text()), [])
    if len(cases) != 24:
        raise ValueError("Expected 24 frozen EMA confirmation targets.")
    development = json.loads(DEVELOPMENT.read_text())
    revision, checkpoint, digest = frozen_checkpoint(development)
    output = Path(tempfile.mkdtemp(prefix="ema-confirmation-v1-", dir=EVIDENCE))
    print(f"I04 EMA confirmation: {output}", flush=True)
    conditions = evaluate_matrix(checkpoint, digest, cases, output)
    report = output / "ema-confirmation.json"
    write_json(report, {
        "seed": SEED, "development_report": development["server_report"], "isaaclab_revision": revision,
        "suite_sha256": CONFIRMATION_SHA, "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": digest, "action_smoothing_alpha": PROBE_ALPHA, "conditions": conditions,
        "both_targets_met": all(conditions[delay]["target_met"] for delay in TARGET_HELD_COUNTS),
    })
    print(f"I04 EMA confirmation completed: {report}", flush=True)


if __name__ == "__main__":
    main()
