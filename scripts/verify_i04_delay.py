"""Verify actuator command alignment for one I04 rollout."""

import csv
import json
import math

if __package__:
    from . import i04_encoder_noise as encoder
    from . import i04_mass_perturbation as mass
else:
    import i04_encoder_noise as encoder
    import i04_mass_perturbation as mass


def verify_rollout(folder, delay, checkpoint_sha, *, action_smoothing_alpha=1.0, encoder_noise_std_rad=0.0,
                   hand_mass_scale=1.0):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError(f"Unexpected checkpoint hash: {folder}")
    if (
        summary["delay_steps"] != delay
        or summary.get("action_smoothing_alpha", 1.0) != action_smoothing_alpha
        or not 0 < action_smoothing_alpha <= 1
    ):
        raise ValueError(f"Unexpected action intervention: {folder}")
    if summary.get("encoder_noise_std_rad", 0.0) != encoder_noise_std_rad or (
        encoder_noise_std_rad and summary.get("encoder_noise_sequence") != encoder.ENCODER_NOISE_SEQUENCE
    ):
        raise ValueError(f"Unexpected encoder noise settings: {folder}")
    if summary.get("hand_mass_scale", 1.0) != hand_mass_scale:
        raise ValueError(f"Unexpected hand mass scale: {folder}")
    if hand_mass_scale != 1.0:
        mass.check_hand_mass_record(summary["hand_mass_properties"], hand_mass_scale)
    dt = summary["control_dt_s"]
    if not math.isclose(summary["delay_ms"], 1000 * delay * dt, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Delay duration does not match the control period: {folder}")
    with (folder / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    hold_steps = summary["hold_steps_required"]
    if not (len(rows) > delay and len(rows) >= hold_steps
            and len(rows) == summary["planned_steps"] == summary["recorded_steps"]):
        raise ValueError(f"Incomplete evaluation: {folder}")

    if encoder_noise_std_rad:
        expected_noise = encoder.standard_encoder_noise(summary["case"]["case_id"], len(rows))
        for row, sample in zip(rows, expected_noise, strict=True):
            if float(row["encoder_noise_std_rad"]) != encoder_noise_std_rad or any(
                not math.isclose(float(row[key]), std_draw * encoder_noise_std_rad, abs_tol=1e-6, rel_tol=0)
                for key, std_draw in zip(encoder.ENCODER_NOISE_FIELDS, sample, strict=True)
            ):
                raise ValueError(f"Injected encoder noise differs from the fixed sequence: {folder}")
    clip = summary["action_clip"]
    filtered = None
    for i, row in enumerate(rows):
        if (
            int(row["step"]) != i + 1 or int(row["delay_steps"]) != delay
            or float(row.get("action_smoothing_alpha", 1.0)) != action_smoothing_alpha
            or not math.isclose(float(row["sim_time_s"]), (i + 1) * dt, rel_tol=0, abs_tol=1e-9)
        ):
            raise ValueError(f"Unexpected step or intervention: {folder} step {i + 1}")
        if i < delay:
            target = [float(row[f"joint_target_rad_{j}"]) for j in range(1, 8)]
            if not math.isclose(math.dist(target, summary["initial_joint_pos_rad"]), 0, abs_tol=1e-6):
                raise ValueError(f"Initial hold target mismatch: {folder} step {i + 1}")
            continue
        source = rows[i - delay]
        raw = [float(source[f"policy_action_{joint}"]) for joint in range(1, 8)]
        if filtered is None or action_smoothing_alpha == 1.0:
            filtered = raw
        else:
            filtered = [
                previous + action_smoothing_alpha * (current - previous)
                for previous, current in zip(filtered, raw, strict=True)
            ]
        for joint, expected in enumerate(filtered, 1):
            if clip is not None:
                expected = min(clip, max(-clip, expected))
            applied = float(row[f"applied_action_{joint}"])
            if not math.isclose(expected, applied, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Action mismatch: {folder} step {i + 1}, joint {joint}")

    limit_m = summary["position_limit_mm"] / 1000
    return summary, {
        "delay_steps": delay,
        "delay_ms": summary["delay_ms"],
        "verified_action_steps": len(rows) - delay,
        "reached": summary["reached"],
        "held_at_end": all(float(row["position_error_m"]) <= limit_m for row in rows[-hold_steps:]),
        "time_to_reach_s": summary["time_to_reach_s"],
        "final_1s_mean_position_error_mm": summary["final_1s_mean_position_error_mm"],
    }
