"""Exercise the simulation guard on the frozen I04 policy."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from i04_mass_perturbation import HAND_BODY
from i04_sim_guard import GUARD_MODES, INJECTION_EXCESS_RAD, INJECTION_JOINT, WORKSPACE_MAX_M, WORKSPACE_MIN_M
from run_i03_pilot import ROOT, sha256, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_confirmation import EVIDENCE, PROBE_ALPHA, SEED
from run_i04_delay_warm_start import TARGET_HELD_COUNTS
from run_i04_encoder_noise import CONFIRMED, SMOKE_CASE
from run_i04_smoothing_confirmation import CONFIRMATION_SHA, DEVELOPMENT, SUITE, frozen_checkpoint

COUNT_FIELDS = (
    "control_steps", "request_outside_control_steps", "request_outside_joint_values",
    "intervened_control_steps", "intervened_joint_values", "physics_samples",
    "commanded_joint_outside_physics_samples", "measured_joint_outside_physics_samples",
    "measured_workspace_outside_physics_samples",
)
MARGIN_FIELDS = (
    "min_commanded_joint_margin_rad", "min_measured_joint_margin_rad", "min_measured_workspace_margin_m",
)


def read_guard(folder, cid, mode):
    summary = json.loads((folder / "cases" / cid / "summary.json").read_text())
    guard = summary["sim_guard"]
    if (
        guard["mode"] != mode
        or guard["control_steps"] != summary["planned_steps"]
        or guard["physics_samples"] != guard["control_steps"] * guard["decimation"]
        or not math.isclose(guard["physics_dt_s"] * guard["decimation"], summary["control_dt_s"], abs_tol=1e-9)
        or guard["request_outside_control_steps"] != guard["intervened_control_steps"]
        or guard["request_outside_joint_values"] != guard["intervened_joint_values"]
        or guard["commanded_joint_outside_physics_samples"]
    ):
        raise ValueError(f"Unexpected guard intervention or physics coverage for {cid}: {folder}")
    event = guard["injection"]
    if mode == "inject":
        index = guard["joint_names_in_action_order"].index(INJECTION_JOINT)
        lower = guard["soft_joint_lower_rad"][index]
        upper = guard["soft_joint_upper_rad"][index]
        if (
            event is None or event["control_step"] != 1 or event["joint"] != INJECTION_JOINT
            or not math.isclose(event["requested_rad"] - upper, INJECTION_EXCESS_RAD, abs_tol=1e-6)
            or event["guarded_rad"] != min(upper, max(lower, event["measured_before_rad"]))
            or guard["first_intervention_control_step"] != 1
        ):
            raise ValueError(f"The deliberate out-of-range request did not trigger the expected hold: {folder}")
    elif event is not None:
        raise ValueError(f"Unexpected injected request in the normal condition: {folder}")
    return guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Inject one out-of-range target on the fixed smoke case.")
    args = parser.parse_args()
    if sha256(SUITE) != CONFIRMATION_SHA:
        raise ValueError("The frozen EMA confirmation suite has changed.")
    cases = load_cases(json.loads(SUITE.read_text()), [])
    if len(cases) != 24:
        raise ValueError("Expected 24 frozen confirmation targets.")
    archive = json.loads(CONFIRMED.read_text())
    revision, checkpoint, digest = frozen_checkpoint(json.loads(DEVELOPMENT.read_text()))
    origin = ROOT / archive["server_report"]
    saved = json.loads(origin.read_text())
    if (
        saved["seed"] != SEED or saved["suite_sha256"] != CONFIRMATION_SHA
        or saved["isaaclab_revision"] != revision or saved["checkpoint_sha256"] != digest
        or saved["action_smoothing_alpha"] != PROBE_ALPHA or not saved["both_targets_met"]
    ):
        raise ValueError("Expected the verified EMA confirmation of the frozen checkpoint.")

    mode = GUARD_MODES[1] if args.smoke else GUARD_MODES[0]
    selected = [case for case in cases if case["case_id"] == SMOKE_CASE] if args.smoke else cases
    ids = [case["case_id"] for case in selected]
    output = Path(tempfile.mkdtemp(prefix="sim-guard-smoke-" if args.smoke else "sim-guard-v1-", dir=EVIDENCE))
    print(f"I04 simulation guard: {output}", flush=True)
    conditions = {}
    for delay in ((0,) if args.smoke else (0, 1)):
        base, base_rows, base_signatures = read_condition(
            origin.parent / "smoothed" / f"delay-{delay}", delay, digest, CONFIRMATION_SHA, cases,
            action_smoothing_alpha=PROBE_ALPHA,
        )
        if base != saved["conditions"][str(delay)]["groups"]["smoothed"]:
            raise ValueError(f"The unguarded control differs from the saved EMA confirmation at delay {delay}.")
        folder = output / f"delay-{delay}"
        evaluate(checkpoint, digest, SUITE, CONFIRMATION_SHA, folder, case_ids=ids,
                 delay_steps=delay, action_smoothing_alpha=PROBE_ALPHA, guard_mode=mode)
        score, rows, signatures = read_condition(
            folder, delay, digest, CONFIRMATION_SHA, selected, action_smoothing_alpha=PROBE_ALPHA,
        )
        if signatures != {cid: base_signatures[cid] for cid in ids}:
            raise ValueError(f"Paired rollout settings differ from the unguarded control: {folder}")
        records = {cid: read_guard(folder, cid, mode) for cid in ids}
        totals = {key: sum(record[key] for record in records.values()) for key in COUNT_FIELDS}
        min_margins = {key: min(record[key] for record in records.values()) for key in MARGIN_FIELDS}
        measured_outside_cases = [
            cid for cid, record in records.items() if record["measured_joint_outside_physics_samples"]
            or record["measured_workspace_outside_physics_samples"]
        ]
        threshold = TARGET_HELD_COUNTS[str(delay)] if not args.smoke else None
        result = {
            "delay_steps": delay, "evaluated": len(ids), "reached": score["reached"],
            "held_at_end": score["held_at_end"], "held_at_end_target": threshold,
            "hold_target_met": score["held_at_end"] >= threshold if threshold is not None else None,
            "final_1s_mean_position_error_mm": score["final_1s_mean_position_error_mm"],
            "measured_outside_cases": measured_outside_cases, **totals, **min_margins,
        }
        if args.smoke:
            result["injection"] = records[SMOKE_CASE]["injection"]
        conditions[str(delay)] = {
            **result, "guarded_vs_unguarded": compare(ids, base_rows, rows), "cases": records,
        }
        print(json.dumps(result, allow_nan=False), flush=True)

    report = output / "sim-guard.json"
    write_json(report, {
        "mode": mode, "seed": SEED, "suite_sha256": CONFIRMATION_SHA, "checkpoint_sha256": digest,
        "isaaclab_revision": revision, "action_smoothing_alpha": PROBE_ALPHA,
        "unguarded_control_report": str(origin.relative_to(ROOT)),
        "workspace": {"frame": "robot_base", "body": HAND_BODY, "min_m": WORKSPACE_MIN_M, "max_m": WORKSPACE_MAX_M},
        "conditions": conditions,
    })
    print(f"I04 simulation guard completed: {report}", flush=True)


if __name__ == "__main__":
    main()
