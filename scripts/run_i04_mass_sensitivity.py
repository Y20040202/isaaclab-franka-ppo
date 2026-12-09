"""Measure frozen-policy sensitivity to fixed Panda hand mass and inertia changes."""

import argparse
import json
import tempfile
from pathlib import Path

from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from i04_mass_perturbation import HAND_BODY
from run_i03_pilot import ROOT, sha256, write_json
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_confirmation import EVIDENCE, PROBE_ALPHA, SEED
from run_i04_encoder_noise import CONFIRMED, SMOKE_CASE
from run_i04_smoothing_confirmation import CONFIRMATION_SHA, DEVELOPMENT, SUITE, frozen_checkpoint

LEVELS = {"mass-075": 0.75, "mass-125": 1.25}


def evaluate_mass_levels(checkpoint, digest, baseline_dir, baseline, cases, output, *, smoke=False):
    clean, clean_rows, signatures = read_condition(
        baseline_dir, 0, digest, CONFIRMATION_SHA, cases, action_smoothing_alpha=PROBE_ALPHA,
    )
    if clean != baseline["conditions"]["0"]["groups"]["smoothed"]:
        raise ValueError("The cached nominal-mass control differs from the saved EMA confirmation.")
    selected = [case for case in cases if case["case_id"] == SMOKE_CASE] if smoke else cases
    ids = [case["case_id"] for case in selected]
    if not ids:
        raise ValueError("No cases selected for the mass sensitivity evaluation.")

    reference_signatures = {case_id: signatures[case_id] for case_id in ids}
    conditions = {}
    for name, scale in LEVELS.items():
        folder = output / name
        evaluate(checkpoint, digest, SUITE, CONFIRMATION_SHA, folder,
                 action_smoothing_alpha=PROBE_ALPHA, case_ids=ids, hand_mass_scale=scale)
        score, rows, observed = read_condition(
            folder, 0, digest, CONFIRMATION_SHA, selected,
            action_smoothing_alpha=PROBE_ALPHA, hand_mass_scale=scale,
        )
        if observed != reference_signatures:
            raise ValueError(f"Rollout settings differ from the nominal control: {folder}")
        mass_records = [
            json.loads((folder / "cases" / case_id / "summary.json").read_text())["hand_mass_properties"]
            for case_id in ids
        ]
        properties = mass_records[0]
        if any(record != properties for record in mass_records):
            raise ValueError(f"Hand mass and inertia differ across cases at scale {scale}.")
        paired = compare(ids, clean_rows, rows)
        conditions[name] = {
            "scale": scale, "hand_mass_properties": properties, "score": score, "mass_vs_nominal": paired,
        }
        print(json.dumps({
            "hand_mass_scale": scale, "nominal_mass_kg": properties["nominal_mass_kg"],
            "actual_mass_kg": properties["actual_mass_kg"], "reached": score["reached"],
            "held_at_end": score["held_at_end"], "evaluated": score["evaluated"],
            "final_1s_mean_position_error_mm": score["final_1s_mean_position_error_mm"],
            "held_at_end_retained": paired["held_at_end_nominal_retention"],
        }), flush=True)
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help=f"Run both mass factors on {SMOKE_CASE}.")
    args = parser.parse_args()
    if sha256(SUITE) != CONFIRMATION_SHA:
        raise ValueError("The frozen EMA confirmation suite has changed.")
    cases = load_cases(json.loads(SUITE.read_text()), [])
    if len(cases) != 24:
        raise ValueError("Expected 24 frozen confirmation targets.")
    archived = json.loads(CONFIRMED.read_text())
    revision, checkpoint, digest = frozen_checkpoint(json.loads(DEVELOPMENT.read_text()))
    origin = ROOT / archived["server_report"]
    saved = json.loads(origin.read_text())
    if (
        saved["seed"] != SEED or saved["suite_sha256"] != CONFIRMATION_SHA
        or saved["isaaclab_revision"] != revision or saved["checkpoint_sha256"] != digest
        or saved["action_smoothing_alpha"] != PROBE_ALPHA or not saved["both_targets_met"]
    ):
        raise ValueError("Expected the verified nominal-mass EMA confirmation of the frozen checkpoint.")

    output = Path(tempfile.mkdtemp(prefix="mass-sensitivity-smoke-" if args.smoke else "mass-sensitivity-v1-",
                                   dir=EVIDENCE))
    print(f"I04 hand mass sensitivity: {output}", flush=True)
    conditions = evaluate_mass_levels(
        checkpoint, digest, origin.parent / "smoothed/delay-0", saved, cases, output, smoke=args.smoke,
    )
    report = output / "mass-sensitivity.json"
    write_json(report, {
        "purpose": "fixed hand mass and inertia sensitivity at zero action delay",
        "smoke": args.smoke, "seed": SEED, "suite_sha256": CONFIRMATION_SHA,
        "checkpoint_sha256": digest, "isaaclab_revision": revision, "action_smoothing_alpha": PROBE_ALPHA,
        "delay_steps": 0, "encoder_noise_std_rad": 0.0, "body": HAND_BODY,
        "inertia_update": "scale the hand inertia tensor by the same factor as the hand mass",
        "nominal_control_report": str(origin.relative_to(ROOT)), "conditions": conditions,
    })
    print(f"I04 hand mass sensitivity completed: {report}", flush=True)


if __name__ == "__main__":
    main()
