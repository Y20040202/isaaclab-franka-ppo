"""Run fixed Franka Reach cases with one verified checkpoint and a fresh app per case."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from evaluate_i02 import DELAY_STEPS, GUARD_MODES

ROOT = Path(__file__).resolve().parents[1]
METRIC_FIELDS = (
    "recorded_steps", "planned_steps", "reached", "time_to_reach_s",
    "longest_hold_steps", "min_position_error_mm", "final_1s_mean_position_error_mm",
    "mean_policy_action_delta_l2", "mean_joint_target_delta_l2_rad", "joint_velocity_rms_rad_s",
)
EPISODE_FIELDS = ("case_id", "target_x_m", "target_y_m", "target_z_m", *METRIC_FIELDS, "summary_path")


def load_cases(suite, selected_ids):
    cases = [{**suite["common"], **goal} for goal in suite["goals"]]
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)) or not all(re.fullmatch("[a-zA-Z0-9_-]+", name) for name in ids):
        raise ValueError("The suite must have unique case IDs using letters, digits, '-' or '_'.")
    missing = set(selected_ids) - set(ids)
    if missing:
        raise ValueError(f"Unknown case IDs: {', '.join(sorted(missing))}")
    return [case for case in cases if not selected_ids or case["case_id"] in selected_ids]


def evaluate_case(case, checkpoint, checksum, run, action_smoothing_alpha=1.0, *,
                  delay_steps=0, encoder_noise_std_rad=0.0, hand_mass_scale=1.0, guard_mode=None,
                  policy_capture=None):
    cid = case["case_id"]
    config = run / "inputs" / f"{cid}.json"
    config_bytes = (json.dumps(case, indent=2, allow_nan=False) + "\n").encode("utf-8")
    config.write_bytes(config_bytes)
    output = run / "cases" / cid
    log_path = run / "logs" / f"{cid}.log"
    command = [
        sys.executable, "-u", str(ROOT / "scripts/evaluate_i02.py"),
        "--checkpoint", str(checkpoint), "--case", str(config), "--output-dir", str(output),
    ]
    if action_smoothing_alpha != 1.0:
        command.extend(("--action-smoothing-alpha", str(action_smoothing_alpha)))
    if delay_steps:
        command.extend(("--delay-steps", str(delay_steps)))
    if encoder_noise_std_rad:
        command.extend(("--encoder-noise-std-rad", str(encoder_noise_std_rad)))
    if hand_mass_scale != 1.0:
        command.extend(("--hand-mass-scale", str(hand_mass_scale)))
    if guard_mode:
        command.extend(("--guard-mode", guard_mode))
    if policy_capture:
        command.extend(("--policy-capture", policy_capture))
    with log_path.open("wb") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    result_path = output / "summary.json"
    if process.returncode or not result_path.is_file():
        raise RuntimeError(f"Case {cid} did not complete (exit {process.returncode}). See {log_path}")
    result = json.loads(result_path.read_text())
    if result["case_sha256"] != hashlib.sha256(config_bytes).hexdigest() or result["checkpoint_sha256"] != checksum:
        raise RuntimeError(f"Case or checkpoint changed during evaluation. See {result_path}")
    if result.get("action_smoothing_alpha", 1.0) != action_smoothing_alpha:
        raise RuntimeError(f"Unexpected action smoothing setting. See {result_path}")
    if result.get("delay_steps", 0) != delay_steps:
        raise RuntimeError(f"Unexpected delay setting. See {result_path}")
    if result.get("encoder_noise_std_rad", 0.0) != encoder_noise_std_rad:
        raise RuntimeError(f"Unexpected encoder noise setting. See {result_path}")
    if result.get("hand_mass_scale", 1.0) != hand_mass_scale:
        raise RuntimeError(f"Unexpected hand mass scale. See {result_path}")
    if result.get("sim_guard", {}).get("mode") != guard_mode:
        raise RuntimeError(f"Unexpected simulation guard settings. See {result_path}")
    x, y, z = case["target_pos_base_m"]
    return {
        "case_id": cid, "target_x_m": x, "target_y_m": y, "target_z_m": z,
        **{key: result[key] for key in METRIC_FIELDS},
        "summary_path": str(result_path.relative_to(run)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=ROOT / "configs/i02-holdout-v1.json")
    parser.add_argument("--case-id", nargs="+", default=[], help="Run a listed subset for a batch check.")
    parser.add_argument("--output-dir", type=Path, help="Write the suite to a new directory.")
    parser.add_argument("--action-smoothing-alpha", type=float, default=1.0,
                              help="Weight of the current policy action in the EMA (default: 1.0).")
    parser.add_argument("--delay-steps", type=int, choices=DELAY_STEPS, default=0,
                              help="Delay arm commands by this many control steps.")
    parser.add_argument("--encoder-noise-std-rad", type=float, default=0.0)
    parser.add_argument("--hand-mass-scale", type=float, default=1.0)
    parser.add_argument("--guard-mode", choices=GUARD_MODES)
    args = parser.parse_args()
    if not math.isfinite(args.hand_mass_scale) or args.hand_mass_scale <= 0:
        parser.error("--hand-mass-scale must be finite and positive.")
    if not math.isfinite(args.encoder_noise_std_rad) or args.encoder_noise_std_rad < 0:
        parser.error("--encoder-noise-std-rad must be finite and nonnegative.")
    if not 0 < args.action_smoothing_alpha <= 1:
        parser.error("--action-smoothing-alpha must be in (0, 1].")

    checkpoint = args.checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as model:
        checksum = hashlib.file_digest(model, "sha256").hexdigest()
    suite_bytes = args.suite.read_bytes()
    suite = json.loads(suite_bytes)
    cases = load_cases(suite, args.case_id)
    if not cases:
        parser.error("At least one evaluation case is required.")
    if args.output_dir is not None:
        run = args.output_dir.resolve()
        run.mkdir(parents=True)
    else:
        evidence = ROOT / "evidence/i02"
        evidence.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = Path(tempfile.mkdtemp(prefix=f"suite-{stamp}-", dir=evidence))
    for folder in ("inputs", "cases", "logs"):
        (run / folder).mkdir()
    (run / "suite.json").write_bytes(suite_bytes)
    print(f"I02 suite: {run}", flush=True)

    rows = []
    with (run / "episodes.csv").open("w", newline="") as output:
        table = csv.DictWriter(output, fieldnames=EPISODE_FIELDS)
        table.writeheader()
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case['case_id']} target={case['target_pos_base_m']}", flush=True)
            row = evaluate_case(case, checkpoint, checksum, run, args.action_smoothing_alpha,
                                delay_steps=args.delay_steps, encoder_noise_std_rad=args.encoder_noise_std_rad,
                                hand_mass_scale=args.hand_mass_scale, guard_mode=args.guard_mode)
            rows.append(row)
            table.writerow(row)
            output.flush()
            print(f"  reached={row['reached']}, min_error_mm={row['min_position_error_mm']}", flush=True)

    successes = sum(row["reached"] for row in rows)
    complete = [row for row in rows if row["recorded_steps"] == row["planned_steps"]]
    means = {}
    for key in ("final_1s_mean_position_error_mm", "mean_policy_action_delta_l2", "joint_velocity_rms_rad_s"):
        values = [row[key] for row in complete if row[key] is not None]
        means[key] = fmean(values) if values else None
    summary = {
        "suite_id": suite["suite_id"],
        "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(),
        "checkpoint_sha256": checksum,
        "action_smoothing_alpha": args.action_smoothing_alpha,
        "delay_steps": args.delay_steps,
        "encoder_noise_std_rad": args.encoder_noise_std_rad,
        "hand_mass_scale": args.hand_mass_scale,
        **({"guard_mode": args.guard_mode} if args.guard_mode else {}),
        "case_ids": [row["case_id"] for row in rows],
        "evaluated": len(rows),
        "full_windows": len(complete),
        "full_window_means": means,
        "reached": successes,
        "position_success_rate": successes / len(rows),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"full_windows": len(complete), "full_window_means": means}))
    print(f"I02 suite completed: {successes}/{len(rows)} reached. {run / 'summary.json'}")


if __name__ == "__main__":
    main()
