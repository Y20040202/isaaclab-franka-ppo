"""Compare native and PhysX-gain MuJoCo responses against the recorded PhysX step."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from statistics import fmean

from run_i05_joint_step import (
    DEFAULT_MODEL, PRE_STEPS, ROOT, describe, measure_mujoco, read_trace, write_worker_result,
)

ARCHIVE = ROOT / "evidence/i05/joint-step-v1-benchmark.json"
INPUT_KEYS = ("time_s", *(f"target_rad_{i}" for i in range(1, 8)))
OUTPUT_KEYS = tuple(f"q_rad_{i}" for i in range(1, 8))


def compare(physx, mujoco):
    paired = list(zip(physx, mujoco, strict=True))
    if any(any(a[key] != b[key] for key in INPUT_KEYS) for a, b in paired):
        raise ValueError("Recorded targets or timestamps differ across engines.")
    deltas = [[a[key] - b[key] for a, b in paired[PRE_STEPS:]] for key in OUTPUT_KEYS]
    return {
        "q1_rmse_rad": math.sqrt(fmean(delta ** 2 for delta in deltas[0])),
        "q1_max_abs_error_rad": max(map(abs, deltas[0])),
        "other_joints_rmse_rad": math.sqrt(fmean(delta ** 2 for series in deltas[1:] for delta in series)),
        "other_joints_max_abs_error_rad": max(abs(delta) for series in deltas[1:] for delta in series),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, help="Directory containing the verified native step report and CSVs.")
    parser.add_argument("--mujoco-model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    archived = json.loads(ARCHIVE.read_text())
    run = args.reference_run if args.reference_run else (ROOT / archived["server_report"]).parent
    run = run.resolve(strict=True)
    reference = json.loads((run / "step-report.json").read_text())
    expected_report = {key: value for key, value in archived.items() if key not in ("source", "server_report")}
    if reference != expected_report:
        raise ValueError("Unexpected native step report; use the archived I05 run.")
    model = args.mujoco_model.resolve(strict=True)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != reference["mjcf_sha256"]:
        raise ValueError("MuJoCo model differs from the archived benchmark.")
    physx = read_trace(run / "physx.csv")
    native = read_trace(run / "mujoco.csv")
    initial = reference["initial_arm_q_rad"]
    recorded = reference["responses"]
    for engine, rows in (("physx", physx), ("mujoco", native)):
        if any(value != recorded[engine][key] for key, value in describe(rows, initial).items()):
            raise ValueError(f"The {engine} trace does not reproduce the archived step metrics.")

    physx_settings = recorded["physx"]["settings"]
    native_settings = recorded["mujoco"]["settings"]
    new_rows, new_settings = measure_mujoco(
        initial, model, drive_profile=(physx_settings["drive_stiffness"], physx_settings["drive_damping"]),
    )
    expected = {**native_settings,
                "drive_stiffness": physx_settings["drive_stiffness"], "drive_damping": physx_settings["drive_damping"]}
    if new_settings != expected:
        raise ValueError("MuJoCo settings differ beyond the expected stiffness and damping change.")
    baseline_error = compare(physx, native)
    new_error = compare(physx, new_rows)
    output = Path(tempfile.mkdtemp(prefix="matched-drive-", dir=run))
    write_worker_result(output, "mujoco_matched_pd", new_rows, new_settings)
    report = {
        "changed": {"drive_stiffness": new_settings["drive_stiffness"], "drive_damping": new_settings["drive_damping"]},
        "native_step_report": str(run / "step-report.json"),
        "mjcf_sha256": digest,
        "control_dt_s": reference["control_dt_s"],
        "post_step_samples": len(physx) - PRE_STEPS,
        "native_mujoco_vs_physx": baseline_error,
        "matched_pd_mujoco_vs_physx": new_error,
        "matched_pd_minus_native_rad": {key: new_error[key] - value for key, value in baseline_error.items()},
        "responses": {
            **recorded,
            "mujoco_matched_pd": {"settings": new_settings, **describe(new_rows, initial)},
        },
    }
    path = output / "drive-match-report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "post_step_samples": report["post_step_samples"],
        "native_mujoco_vs_physx": baseline_error,
        "matched_pd_mujoco_vs_physx": new_error,
        "matched_pd_minus_native_rad": report["matched_pd_minus_native_rad"],
    }, indent=2, allow_nan=False), flush=True)
    print(f"I05 drive match report: {path}", flush=True)


if __name__ == "__main__":
    main()
