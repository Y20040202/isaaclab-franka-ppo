"""Replay recorded PhysX joint targets in the matched MuJoCo plant."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from evaluate_i02 import ARM_JOINTS, HOLD_STEPS, POSITION_LIMIT_M, summarize
from run_i05_joint_step import CONTROL_DT, DEFAULT_MODEL, write_trace
from run_i05_mujoco_closed_loop import EVIDENCE, Panda, initial_arm_state, load_case, simulator_state
from run_i05_mujoco_fk import ROOT, angle_deg, file_sha


def position_score(rows):
    return {**summarize(rows, len(rows), CONTROL_DT),
            "held_at_end": all(row["position_error_m"] <= POSITION_LIMIT_M for row in rows[-HOLD_STEPS:])}


def comparison(reference, observed):
    if [row["sim_time_s"] for row in reference] != [row["sim_time_s"] for row in observed]:
        raise ValueError("Trajectory sample times differ.")
    pos = ["ee_x_base_m", "ee_y_base_m", "ee_z_base_m"]
    joint = [f"joint_pos_rad_{i}" for i in range(1, 8)]

    def differences(keys):
        return np.asarray([[b[key] - a[key] for key in keys] for a, b in zip(reference, observed, strict=True)])

    position_diff_mm = np.linalg.norm(differences(pos), axis=1) * 1000
    joint_diff = differences(joint)
    rms_by_joint = np.sqrt(np.mean(joint_diff ** 2, axis=0))
    first_over_20 = next((row["sim_time_s"] for row, gap in zip(reference, position_diff_mm, strict=True)
                          if gap > 20.0), None)
    return {
        "joint_rmse_rad": float(np.sqrt(np.mean(joint_diff ** 2))),
        "joint_rmse_by_name_rad": dict(zip(ARM_JOINTS, rms_by_joint.tolist(), strict=True)),
        "hand_gap_rmse_mm": float(np.sqrt(np.mean(position_diff_mm ** 2))),
        "hand_gap_max_mm": float(position_diff_mm.max()),
        "first_hand_gap_above_20_mm_s": first_over_20,
    }


def replay_targets(plant, initial, target, reference):
    plant.reset(*initial)
    rows = []
    clipped_steps = 0
    for index, source in enumerate(reference, start=1):
        requested = np.asarray([source[f"joint_target_rad_{i + 1}"] for i in plant.actions])
        if not np.isfinite(requested).all():
            raise ValueError(f"Non-finite reference target at step {index}.")
        command = plant.advance(requested, index)
        clipped_steps += int(np.any(command != requested))
        hand, quat = plant.hand_pose()
        fields = {
            "step": index, "sim_time_s": CONTROL_DT * index,
            "position_error_m": math.dist(hand, target[:3]),
            "orientation_error_deg": angle_deg(target[3:], quat),
            **{f"target_{axis}_base_m": float(x) for axis, x in zip("xyz", target[:3], strict=True)},
            **{f"ee_{axis}_base_m": float(x) for axis, x in zip("xyz", hand, strict=True)},
            **{f"ee_q{axis}_base": float(x) for axis, x in zip("wxyz", quat, strict=True)},
            **{f"{key}_{i}": float(x) for key, values in (
                ("joint_pos_rad", plant.data.qpos[plant.qpos][plant.arm_obs]),
                ("joint_vel_rad_s", plant.data.qvel[plant.qvel][plant.arm_obs]),
                ("joint_target_rad", command[plant.arm_action]),
            ) for i, x in enumerate(values, 1)},
        }
        if not all(math.isfinite(value) for value in fields.values()):
            raise RuntimeError(f"Non-finite MuJoCo state at control step {index}.")
        rows.append(fields)
    return rows, clipped_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mujoco-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--onnx-run", type=Path, help="Use a local copy of verified PhysX traces and ONNX bundle.")
    parser.add_argument("--closed-loop-run", type=Path, help="Use a local copy of the archived MuJoCo closed-loop run.")
    args = parser.parse_args()
    onnx = json.loads((EVIDENCE / "onnx-v1-benchmark.json").read_text())
    fk = json.loads((EVIDENCE / "mujoco-fk-v1-benchmark.json").read_text())
    archived = json.loads((EVIDENCE / "mujoco-closed-loop-v1-benchmark.json").read_text())
    run = args.onnx_run if args.onnx_run else (ROOT / onnx["server_report"]).parent.parent
    closed_run = args.closed_loop_run if args.closed_loop_run else (ROOT / archived["server_report"]).parent
    bundle = run / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    closed_report = json.loads((closed_run / "closed-loop-report.json").read_text())
    if (
        manifest["smoke"] or manifest["episodes"] != onnx["episodes"]
        or manifest["checkpoint_sha256"] != onnx["checkpoint_sha256"]
        or file_sha(bundle / "samples.npz") != manifest["sha256"]["samples.npz"]
        or file_sha(args.mujoco_model) != fk["mjcf_sha256"] or closed_report["smoke"]
        or any(closed_report[key] != archived[key] for key in ("model_sha256", "checkpoint_sha256", "aggregate"))
    ):
        raise ValueError("Expected the verified PhysX traces and archived MuJoCo closed-loop result.")
    profile = archived["matched_drive"]
    if closed_report["matched_drive"] != profile or closed_report["mjcf_sha256"] != fk["mjcf_sha256"]:
        raise ValueError("The recorded closed-loop model or controller differs from the diagnostic profile.")
    plant = Panda(args.mujoco_model, manifest, (profile["stiffness"], profile["damping"]))
    closed_cases = {pair["case_id"]: pair["results"]["mujoco_matched_pd"] for pair in closed_report["cases"]}
    output = Path(tempfile.mkdtemp(prefix="mujoco-open-loop-", dir=EVIDENCE))
    print(f"I05 MuJoCo open loop: {output}", flush=True)
    pairs = []
    with np.load(bundle / "samples.npz", allow_pickle=False) as dataset:
        for episode in manifest["episodes"]:
            if episode["delay_steps"] != 0:
                continue
            cid = episode["case_id"]
            summary, raw, observations, _ = load_case(run, episode, fk["trace_sha256"][cid], dataset)
            reference = [{key: float(value) for key, value in row.items()} for row in raw]
            closed_csv = closed_run / "mujoco_matched_pd" / cid / "trajectory.csv"
            with closed_csv.open(newline="") as stream:
                closed = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
            closed_score = position_score(closed)
            if any(value != closed_cases[cid][key] for key, value in closed_score.items()):
                raise ValueError(f"Closed-loop trajectory differs from its report: {cid}")
            target = np.asarray(summary["observed_target_base_xyz_wxyz"], dtype=np.float32)
            initial = simulator_state(plant, observations[0], initial_arm_state(summary))
            rows, clipped = replay_targets(plant, initial, target, reference)
            score = position_score(rows)
            folder = output / cid
            folder.mkdir()
            write_trace(folder / "trajectory.csv", rows)
            replay_summary = {key: summary[key] for key in (
                "case", "joint_names", "delay_steps", "initial_joint_pos_rad", "observed_target_base_xyz_wxyz",
            )}
            (folder / "summary.json").write_text(json.dumps({**replay_summary, **score}, indent=2) + "\n")
            pair = {
                "case_id": cid, "open_loop": score, "original_closed_loop": closed_score,
                "open_loop_clipped_control_steps": clipped,
                "open_loop_vs_physx": comparison(reference, rows),
                "closed_loop_vs_physx": comparison(reference, closed),
            }
            pairs.append(pair)
            print(json.dumps({
                "case_id": cid, "open_loop_mm": score["final_1s_mean_position_error_mm"],
                "closed_loop_mm": closed_score["final_1s_mean_position_error_mm"], "clipped_steps": clipped,
                "hand_gap_rmse_mm": pair["open_loop_vs_physx"]["hand_gap_rmse_mm"],
                "worst_joint": max(pair["open_loop_vs_physx"]["joint_rmse_by_name_rad"].items(),
                                   key=lambda item: item[1]),
            }, allow_nan=False), flush=True)
    path = output / "open-loop-report.json"
    path.write_text(json.dumps({
        "input": "Recorded PhysX arm joint targets",
        "control_dt_s": CONTROL_DT, "matched_drive": profile, "mjcf_sha256": fk["mjcf_sha256"],
        "onnx_run": str(run), "closed_loop_run": str(closed_run), "cases": pairs,
    }, indent=2, allow_nan=False) + "\n")
    print(f"I05 MuJoCo open-loop report: {path}", flush=True)


if __name__ == "__main__":
    main()
