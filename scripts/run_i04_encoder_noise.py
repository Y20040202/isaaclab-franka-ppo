"""Evaluate the frozen I04 policy under paired arm encoder position noise."""

import argparse
import json
import tempfile
from pathlib import Path

import yaml

from evaluate_i02_suite import load_cases
from evaluate_i03_pair import evaluate
from i04_encoder_noise import ENCODER_NOISE_SEQUENCE
from run_i03_pilot import ROOT, sha256, write_json, yaml_node
from run_i04_delay_benchmark import compare, read_condition
from run_i04_delay_confirmation import ARCHIVE, EVIDENCE, PROBE_ALPHA, SEED
from run_i04_smoothing_confirmation import CONFIRMATION_SHA, DEVELOPMENT, SUITE, frozen_checkpoint

CONFIRMED = EVIDENCE / "ema-confirmation-v1-benchmark.json"
LEVELS = {"sigma-005": 0.005, "sigma-010": 0.010}
SMOKE_CASE = "ema-020"


def training_encoder_config():
    selection = json.loads(ARCHIVE.read_text())
    pair = json.loads((ROOT / selection["comparison"]).read_text())
    config = (ROOT / pair["training_manifest"]).parent / "curriculum/env.yaml"
    policy = yaml_node(yaml.compose(config.read_text()), "observations", "policy")
    joint_pos_noise = yaml_node(policy, "joint_pos", "noise")
    return {
        "config": str(config.relative_to(ROOT)), "config_sha256": sha256(config),
        "corruption_enabled": yaml_node(policy, "enable_corruption").value.lower() == "true",
        "noise_function": yaml_node(joint_pos_noise, "func").value,
        "min_rad": float(yaml_node(joint_pos_noise, "n_min").value),
        "max_rad": float(yaml_node(joint_pos_noise, "n_max").value),
    }


def evaluate_noise_levels(checkpoint, digest, baseline_dir, baseline, cases, output, *, smoke=False):
    clean, clean_rows, signatures = read_condition(
        baseline_dir, 0, digest, CONFIRMATION_SHA, cases, action_smoothing_alpha=PROBE_ALPHA,
    )
    if clean != baseline["conditions"]["0"]["groups"]["smoothed"]:
        raise ValueError("The cached zero-delay control differs from the saved EMA confirmation.")
    selected = [case for case in cases if case["case_id"] == SMOKE_CASE] if smoke else cases
    ids = [case["case_id"] for case in selected]
    if not ids:
        raise ValueError("No cases selected for encoder noise evaluation.")
    reference_signatures = {case_id: signatures[case_id] for case_id in ids}
    conditions = {}
    for name, std in LEVELS.items():
        folder = output / name
        evaluate(checkpoint, digest, SUITE, CONFIRMATION_SHA, folder,
                 action_smoothing_alpha=PROBE_ALPHA, case_ids=ids, encoder_noise_std_rad=std)
        score, rows, observed = read_condition(
            folder, 0, digest, CONFIRMATION_SHA, selected,
            action_smoothing_alpha=PROBE_ALPHA, encoder_noise_std_rad=std,
        )
        if observed != reference_signatures:
            raise ValueError(f"Rollout settings differ from the paired control: {folder}")
        paired = compare(ids, clean_rows, rows)
        conditions[name] = {"std_rad": std, "score": score, "noise_vs_clean": paired}
        print(json.dumps({
            "encoder_noise_std_rad": std, "reached": score["reached"],
            "held_at_end": score["held_at_end"], "evaluated": score["evaluated"],
            "final_1s_mean_position_error_mm": score["final_1s_mean_position_error_mm"],
            "held_at_end_retained": paired["held_at_end_nominal_retention"],
        }), flush=True)
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help=f"Run both noise levels on {SMOKE_CASE}.")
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
        raise ValueError("Expected a verified EMA confirmation of the frozen checkpoint.")

    training_config = training_encoder_config()
    output = Path(tempfile.mkdtemp(prefix="encoder-noise-smoke-" if args.smoke else "encoder-noise-v1-", dir=EVIDENCE))
    print(f"I04 encoder noise sensitivity: {output}", flush=True)
    conditions = evaluate_noise_levels(
        checkpoint, digest, origin.parent / "smoothed/delay-0", saved, cases, output, smoke=args.smoke,
    )
    report = output / "encoder-noise.json"
    write_json(report, {
        "purpose": "encoder position sensitivity at zero action delay", "smoke": args.smoke, "seed": SEED,
        "suite_sha256": CONFIRMATION_SHA, "checkpoint_sha256": digest, "isaaclab_revision": revision,
        "action_smoothing_alpha": PROBE_ALPHA, "delay_steps": 0, "encoder_noise_sequence": ENCODER_NOISE_SEQUENCE,
        "training_joint_position_noise": training_config, "clean_control_report": str(origin.relative_to(ROOT)),
        "conditions": conditions,
    })
    print(f"I04 encoder noise completed: {report}", flush=True)


if __name__ == "__main__":
    main()
