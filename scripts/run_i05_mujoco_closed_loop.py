"""Run the verified ONNX actor in a paired MuJoCo closed-loop benchmark."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from statistics import fmean

import mujoco
import numpy as np

from evaluate_i02 import ARM_JOINTS, HOLD_STEPS, POSITION_LIMIT_M, ROOT, summarize, summarize_motion
from run_i05_joint_step import CONTROL_DT, DEFAULT_MODEL, mujoco_arm_drives, write_trace
from run_i05_mujoco_fk import angle_deg, file_sha
from verify_i05_onnx import CommandPipeline, TOLERANCE, make_session

EVIDENCE = ROOT / "evidence/i05"
OBS_TOLERANCE = 1e-6


class Panda:
    def __init__(self, model_file, manifest, gains):
        self.model = mujoco.MjModel.from_xml_path(str(model_file))
        self.data = mujoco.MjData(self.model)
        joints, drives = mujoco_arm_drives(self.model, gains)
        joint_names = [*ARM_JOINTS, "panda_finger_joint1", "panda_finger_joint2"]
        joints += [self.model.joint(f"finger_joint{i}") for i in (1, 2)]
        obs_order = manifest["observation_joint_order"]
        action_order = manifest["action_joint_order"]
        if sorted(obs_order) != sorted(joint_names) or sorted(action_order) != sorted(ARM_JOINTS):
            raise ValueError("Unexpected observation or action joint names in the I05 manifest.")
        indices = [joint_names.index(name) for name in obs_order]
        self.arm_obs = [obs_order.index(name) for name in ARM_JOINTS]
        self.arm_action = [action_order.index(name) for name in ARM_JOINTS]
        self.actions = [ARM_JOINTS.index(name) for name in action_order]
        self.qpos = [joints[i].qposadr.item() for i in indices]
        self.qvel = [joints[i].dofadr.item() for i in indices]
        self.drives = [drives[i] for i in self.actions]
        self.default_q = np.asarray(manifest["observation_default_joint_pos_rad"], dtype=np.float32)
        self.default_qd = np.asarray(manifest["observation_default_joint_vel_rad_s"], dtype=np.float32)
        self.obs_terms = {term["name"]: slice(*term["columns"]) for term in manifest["observation_terms"]}
        expected_terms = {"joint_pos": slice(0, 9), "joint_vel": slice(9, 18),
                          "pose_command": slice(18, 25), "actions": slice(25, 32)}
        pose = manifest["pose_command"]
        if (
            self.obs_terms != expected_terms or manifest["input"]["shape"] != [1, 32]
            or pose != {"frame": "robot_base", "fields": ["x", "y", "z", "qw", "qx", "qy", "qz"]}
            or manifest["control_dt_s"] != CONTROL_DT
        ):
            raise ValueError("Unexpected Franka Reach observation layout or control period.")
        self.finger = self.model.actuator("actuator8").id
        self.base = self.model.body("link0").id
        self.hand = self.model.body("hand").id
        self.substeps = math.ceil(CONTROL_DT / self.model.opt.timestep)
        self.model.opt.timestep = CONTROL_DT / self.substeps
        bound = np.where(self.model.actuator_ctrllimited[self.drives, None],
                         self.model.actuator_ctrlrange[self.drives], [-np.inf, np.inf])
        self.lower, self.upper = bound.T

    def set_state(self, q, qd):
        self.data.qpos[self.qpos] = q
        self.data.qvel[self.qvel] = qd

    def reset(self, q, qd):
        mujoco.mj_resetData(self.model, self.data)
        self.set_state(q, qd)
        self.data.ctrl[self.finger] = self.model.actuator_ctrlrange[self.finger, 1]
        self.data.ctrl[self.drives] = q[self.arm_obs][self.actions]
        mujoco.mj_forward(self.model, self.data)

    def advance(self, requested, index):
        command = np.clip(requested, self.lower, self.upper)
        self.data.ctrl[self.drives] = command
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        if not math.isclose(self.data.time, CONTROL_DT * index, rel_tol=0, abs_tol=1e-10):
            raise RuntimeError(f"MuJoCo advanced to an unexpected time at control step {index}.")
        return command

    def observe(self, target, previous):
        q = self.data.qpos[self.qpos].astype(np.float32) - self.default_q
        qd = self.data.qvel[self.qvel].astype(np.float32) - self.default_qd
        return np.concatenate((q, qd, target, previous))[None, :]

    def hand_pose(self):
        mujoco.mj_kinematics(self.model, self.data)
        base_rotation = self.data.xmat[self.base].reshape(3, 3).T
        hand_position = base_rotation @ (self.data.xpos[self.hand] - self.data.xpos[self.base])
        hand_quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(hand_quat, (base_rotation @ self.data.xmat[self.hand].reshape(3, 3)).ravel())
        return hand_position, hand_quat


def load_case(run, episode, trace_sha, dataset):
    cid = episode["case_id"]
    first, stop = episode["start"], episode["stop"]
    folder = run / "cases" / cid
    summary = json.loads((folder / "summary.json").read_text())
    trace = folder / "trajectory.csv"
    if file_sha(trace) != trace_sha:
        raise ValueError(f"PhysX trajectory differs from the recorded FK input: {cid}")
    with trace.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        summary["joint_names"] != ARM_JOINTS or summary["delay_steps"] != episode["delay_steps"]
        or len(rows) != stop - first or summary["recorded_steps"] != len(rows)
        or summary["reached"] != episode["reached"]
        or [int(row["step"]) for row in rows] != list(range(1, len(rows) + 1))
    ):
        raise ValueError(f"Inconsistent PhysX episode: {cid}")
    observations = dataset["obs"][first:stop]
    actions = dataset["actions"][first:stop]
    if observations.shape != (len(rows), 32) or actions.shape != (len(rows), 7):
        raise ValueError(f"Incomplete actor capture: {cid}")
    return summary, rows, observations, actions


def initial_arm_state(summary):
    return {
        **{f"joint_pos_rad_{i}": value for i, value in enumerate(summary["initial_joint_pos_rad"], 1)},
        **{f"joint_vel_rad_s_{i}": value for i, value in enumerate(summary["initial_joint_vel_rad_s"], 1)},
    }


def simulator_state(plant, reference, arm_state):
    # The arm uses independent CSV state. Finger state is recovered from the captured input.
    q = reference[plant.obs_terms["joint_pos"]].astype(np.float64) + plant.default_q
    qd = reference[plant.obs_terms["joint_vel"]].astype(np.float64) + plant.default_qd
    q[plant.arm_obs] = [float(arm_state[f"joint_pos_rad_{i}"]) for i in range(1, 8)]
    qd[plant.arm_obs] = [float(arm_state[f"joint_vel_rad_s_{i}"]) for i in range(1, 8)]
    return q, qd


def preflight(plant, infer, case):
    summary, rows, observations, actions = case
    target = np.asarray(summary["observed_target_base_xyz_wxyz"], dtype=np.float32)
    last = np.zeros(7, dtype=np.float32)
    previous_state = initial_arm_state(summary)
    obs_error = action_error = 0.0
    initial = None
    for index, (row, reference, raw_reference) in enumerate(zip(rows, observations, actions, strict=True)):
        q, qd = simulator_state(plant, reference, previous_state)
        if index == 0:
            initial = (q.copy(), qd.copy(), target)
        plant.set_state(q, qd)
        obs = plant.observe(target, last)
        raw = infer(obs)
        if not np.isfinite(obs).all() or not np.isfinite(raw).all():
            raise ValueError("Non-finite output in MuJoCo observation preflight.")
        obs_error = max(obs_error, float(np.max(np.abs(obs[0] - reference))))
        action_error = max(action_error, float(np.max(np.abs(raw - raw_reference))))
        last = np.asarray([float(row[f"applied_action_{i + 1}"]) for i in plant.actions], dtype=np.float32)
        previous_state = row
    return initial, {"samples": len(rows), "max_obs_error": obs_error, "max_raw_action_error": action_error}


def result(rows, steps):
    score = summarize(rows, steps, CONTROL_DT)
    score["held_at_end"] = all(row["position_error_m"] <= POSITION_LIMIT_M for row in rows[-HOLD_STEPS:])
    return {**score, **summarize_motion(rows)}


def replay_policy(plant, infer, manifest, initial, steps):
    q, qd, target = initial
    plant.reset(q, qd)
    last = np.zeros(7, dtype=np.float32)
    pipeline = CommandPipeline(manifest, 0, last)
    rows = []
    clipped_steps = 0
    target_fields = {f"target_{axis}_base_m": float(x) for axis, x in zip("xyz", target[:3], strict=True)}
    for index in range(1, steps + 1):
        raw = infer(plant.observe(target, last))
        _, last, requested = pipeline.step(raw)
        command = plant.advance(requested, index)
        clipped_steps += int(np.any(command != requested))
        hand, quat = plant.hand_pose()
        fields = {
            "step": index, "sim_time_s": CONTROL_DT * index, **target_fields,
            "position_error_m": math.dist(hand, target[:3]), "orientation_error_deg": angle_deg(target[3:], quat),
            **{f"ee_{axis}_base_m": float(x) for axis, x in zip("xyz", hand, strict=True)},
            **{f"ee_q{axis}_base": float(x) for axis, x in zip("wxyz", quat, strict=True)},
            **{f"{key}_{i}": float(x) for key, values in (
                ("joint_pos_rad", plant.data.qpos[plant.qpos][plant.arm_obs]),
                ("joint_vel_rad_s", plant.data.qvel[plant.qvel][plant.arm_obs]),
                ("policy_action", raw[plant.arm_action]), ("applied_action", last[plant.arm_action]),
                ("joint_target_rad", command[plant.arm_action]),
            ) for i, x in enumerate(values, 1)},
        }
        if not all(math.isfinite(value) for value in fields.values()):
            raise RuntimeError(f"Non-finite state at MuJoCo control step {index}.")
        rows.append(fields)
    return rows, {**result(rows, steps), "clipped_control_steps": clipped_steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-run", type=Path, help="I05 formal ONNX run with bundle/ and cases/.")
    parser.add_argument("--mujoco-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--smoke", action="store_true", help="Run just the first nominal target with both drives.")
    args = parser.parse_args()
    fk = json.loads((EVIDENCE / "mujoco-fk-v1-benchmark.json").read_text())
    onnx = json.loads((EVIDENCE / "onnx-v1-benchmark.json").read_text())
    step = json.loads((EVIDENCE / "joint-step-v1-benchmark.json").read_text())
    drive_match = json.loads((EVIDENCE / "joint-step-matched-pd-v1-benchmark.json").read_text())
    run = args.onnx_run if args.onnx_run else (ROOT / onnx["server_report"]).parent.parent
    bundle = run / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        manifest["smoke"] or not fk["passed"] or manifest["checkpoint_sha256"] != onnx["checkpoint_sha256"]
        or manifest["episodes"] != onnx["episodes"] or file_sha(bundle / "policy.onnx") != onnx["model_sha256"]
        or file_sha(bundle / "samples.npz") != manifest["sha256"]["samples.npz"]
        or file_sha(args.mujoco_model) != fk["mjcf_sha256"]
    ):
        raise ValueError("Closed-loop inputs differ from the verified ONNX run or Panda model.")
    gains = step["responses"]["physx"]["settings"]
    if any(delta >= 0 for delta in drive_match["matched_pd_minus_native_rad"].values()):
        raise ValueError("The matched drive benchmark did not reduce all paired errors.")
    modes = {
        "mujoco_native": Panda(args.mujoco_model, manifest, None),
        "mujoco_matched_pd": Panda(args.mujoco_model, manifest, (gains["drive_stiffness"], gains["drive_damping"])),
    }
    session = make_session(bundle / "policy.onnx", manifest)

    def infer(obs):
        return session.run([manifest["output"]["name"]], {manifest["input"]["name"]: obs})[0][0]

    episodes = [episode for episode in manifest["episodes"] if episode["delay_steps"] == 0]
    if args.smoke:
        episodes = episodes[:1]
    output = Path(tempfile.mkdtemp(prefix="mujoco-closed-loop-", dir=EVIDENCE))
    print(f"I05 MuJoCo closed loop: {output}", flush=True)
    pairs = []
    with np.load(bundle / "samples.npz", allow_pickle=False) as dataset:
        for episode in episodes:
            cid = episode["case_id"]
            case = load_case(run, episode, fk["trace_sha256"][cid], dataset)
            baseline, ref_rows, _, _ = case
            initial, parity = preflight(modes["mujoco_native"], infer, case)
            print(json.dumps({"case_id": cid, "preflight": parity}), flush=True)
            if parity["max_obs_error"] > OBS_TOLERANCE or parity["max_raw_action_error"] > TOLERANCE:
                raise ValueError(f"{cid}: observation or action preflight exceeded its tolerance.")
            ref_rows = [{key: float(value) for key, value in row.items()} for row in ref_rows]
            results = {"physx": result(ref_rows, len(ref_rows))}
            for name, plant in modes.items():
                rows, score = replay_policy(plant, infer, manifest, initial, len(ref_rows))
                folder = output / name / cid
                folder.mkdir(parents=True)
                write_trace(folder / "trajectory.csv", rows)
                replay = {
                    **score, "case": baseline["case"], "engine": name, "delay_steps": 0,
                    "model_sha256": onnx["model_sha256"], "joint_names": ARM_JOINTS,
                    "initial_joint_pos_rad": baseline["initial_joint_pos_rad"],
                    "initial_joint_vel_rad_s": baseline["initial_joint_vel_rad_s"],
                    "observed_target_base_xyz_wxyz": baseline["observed_target_base_xyz_wxyz"],
                }
                (folder / "summary.json").write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n")
                results[name] = score
            pairs.append({"case_id": cid, "preflight": parity, "results": results})
            print(json.dumps({"case_id": cid, "reached": {key: v["reached"] for key, v in results.items()},
                              "final_1s_mm": {key: v["final_1s_mean_position_error_mm"] for key, v in results.items()}}),
                  flush=True)
    aggregate = {}
    for name in ("physx", *modes):
        scores = [pair["results"][name] for pair in pairs]
        aggregate[name] = {
            "episodes": len(scores), "reached": sum(item["reached"] for item in scores),
            "held_at_end": sum(item["held_at_end"] for item in scores),
            "final_1s_mean_position_error_mm": fmean(item["final_1s_mean_position_error_mm"] for item in scores),
        }
    report = {
        "smoke": args.smoke, "control_dt_s": CONTROL_DT, "delay_steps": 0,
        "model_sha256": onnx["model_sha256"], "checkpoint_sha256": onnx["checkpoint_sha256"],
        "mjcf_sha256": fk["mjcf_sha256"], "matched_drive": {
            "stiffness": gains["drive_stiffness"], "damping": gains["drive_damping"],
        },
        "cases": pairs, "aggregate": aggregate,
    }
    path = output / "closed-loop-report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(aggregate, indent=2, allow_nan=False), flush=True)
    print(f"I05 closed-loop report: {path}", flush=True)


if __name__ == "__main__":
    main()
