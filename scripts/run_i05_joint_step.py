"""Run the same open-loop joint target step in PhysX and MuJoCo."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

from evaluate_i02 import ARM_JOINTS, ROOT, TASK, reset_case_joints

FK_REPORT = ROOT / "evidence/i05/mujoco-fk-v1-benchmark.json"
CASE = ROOT / "configs/i04-ema-confirmation-v1.json"
DEFAULT_MODEL = ROOT / "external/mujoco_menagerie/franka_emika_panda/panda.xml"
CONTROL_DT = 1 / 30
PRE_STEPS = 15
POST_STEPS = 45
STEP_RAD = 0.10
FINGER_OPEN_M = 0.04
ENGINES = ("mujoco", "physx")


def commands(initial):
    stepped = [initial[0] + STEP_RAD, *initial[1:]]
    return [initial] * PRE_STEPS + [stepped] * POST_STEPS


def sample(tick, targets, pos, vel):
    fields = {
        "tick": tick,
        "time_s": tick * CONTROL_DT,
        **{f"{key}_{i}": value for key, values in (("target_rad", targets), ("q_rad", pos), ("qd_rad_s", vel))
           for i, value in enumerate(values, 1)},
    }
    if not all(math.isfinite(float(value)) for value in fields.values()):
        raise ValueError(f"Non-finite step sample at tick {tick}.")
    return fields


def run_physx(initial, seed, output):
    from isaaclab.app import AppLauncher

    os.environ.update(ENABLE_CAMERAS="0", LIVESTREAM="0")
    app = AppLauncher(headless=True, experience="isaaclab.python.headless.kit").app
    with ExitStack() as shutdown:
        shutdown.callback(app.close)
        try:
            measure_physx(initial, seed, output, shutdown)
        except Exception:
            # Kit shutdown can exit before Python prints an unhandled exception.
            traceback.print_exc()
            raise


def measure_physx(initial, seed, output, shutdown):
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.seed = seed
    cfg.log_dir = str(output)
    cfg.observations.policy.enable_corruption = False
    cfg.events.reset_robot_joints.func = reset_case_joints
    cfg.events.reset_robot_joints.params = {"arm_positions_rad": initial}
    cfg.commands.ee_pose.debug_vis = False
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    env = gym.make(TASK, cfg=cfg)
    shutdown.callback(env.close)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    lab = wrapped.unwrapped
    if not math.isclose(lab.step_dt, CONTROL_DT, abs_tol=1e-12):
        raise ValueError("PhysX control period differs from the step design.")
    robot = lab.scene["robot"]
    ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
    finger_ids, _ = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"], preserve_order=True)
    actuator = lab.action_manager.get_term("arm_action")
    io = actuator.IO_descriptor
    order = [ARM_JOINTS.index(name) for name in io.joint_names]
    device = robot.data.joint_pos.device
    scale = torch.as_tensor(io.scale, device=device, dtype=torch.float32)
    offset = torch.as_tensor(io.offset, device=device, dtype=torch.float32)
    if not torch.allclose(robot.data.joint_pos[0, ids], offset.new_tensor(initial), atol=1e-6, rtol=0):
        raise ValueError("PhysX initial arm positions differ.")
    if len(finger_ids) != 2 or not torch.allclose(
        robot.data.joint_pos[0, finger_ids], offset.new_full((2,), FINGER_OPEN_M), atol=1e-6, rtol=0,
    ):
        raise ValueError("PhysX initial finger positions differ.")
    if not torch.allclose(robot.data.joint_vel[0, ids + finger_ids],
                          offset.new_zeros(9), atol=1e-6, rtol=0):
        raise ValueError("PhysX must start at rest.")
    robot.set_joint_position_target(offset.new_full((1, 2), FINGER_OPEN_M), joint_ids=finger_ids)
    rows = [sample(0, initial, robot.data.joint_pos[0, ids].tolist(), robot.data.joint_vel[0, ids].tolist())]
    for tick, targets in enumerate(commands(initial), start=1):
        desired = offset.new_tensor(targets)
        action = (desired[order][None, :] - offset) / scale
        _, _, done, _ = wrapped.step(action)
        if done[0].item() or not torch.allclose(
            robot.data.joint_pos_target[0, ids], desired, atol=1e-6, rtol=0,
        ):
            raise RuntimeError(f"PhysX reset or applied an unexpected target at tick {tick}.")
        rows.append(sample(tick, targets, robot.data.joint_pos[0, ids].tolist(), robot.data.joint_vel[0, ids].tolist()))
    view = robot.root_physx_view
    config = {
        "physics_dt_s": lab.physics_dt, "substeps": lab.cfg.decimation, "gravity_m_s2": list(lab.cfg.sim.gravity),
        "drive_stiffness": view.get_dof_stiffnesses()[0, ids].tolist(),
        "drive_damping": view.get_dof_dampings()[0, ids].tolist(),
        "dof_max_force_nm": view.get_dof_max_forces()[0, ids].tolist(),
        "armature": view.get_dof_armatures()[0, ids].tolist(),
    }
    write_worker_result(output, "physx", rows, config)


def mujoco_arm_drives(model, drive_profile):
    import mujoco

    joints = [model.joint(f"joint{i}") for i in range(1, 8)]
    drives = [model.actuator(f"actuator{i}").id for i in range(1, 8)]
    if [int(model.actuator_trnid[drive, 0]) for drive in drives] != [joint.id for joint in joints]:
        raise ValueError("Unexpected MuJoCo actuator to joint mapping.")
    if drive_profile is not None:
        stiffness, damping = drive_profile
        if len(stiffness) != len(drives) or len(damping) != len(drives):
            raise ValueError("Drive profile must specify all seven arm joints.")
        for drive, kp, kd in zip(drives, stiffness, damping, strict=True):
            if not (
                math.isfinite(kp) and math.isfinite(kd) and kp > 0 and kd >= 0
                and model.actuator_trntype[drive] == mujoco.mjtTrn.mjTRN_JOINT
                and model.actuator_dyntype[drive] == mujoco.mjtDyn.mjDYN_NONE
                and model.actuator_gaintype[drive] == mujoco.mjtGain.mjGAIN_FIXED
                and model.actuator_biastype[drive] == mujoco.mjtBias.mjBIAS_AFFINE
                and model.actuator_gear[drive, 0] == 1
                and model.actuator_biasprm[drive, 0] == 0
            ):
                raise ValueError(f"Invalid gains or unexpected actuator fields for drive {drive}.")
            # Force = kp * target + (0 - kp * position - kd * velocity).
            model.actuator_gainprm[drive, 0] = kp
            model.actuator_biasprm[drive, 1:3] = [-kp, -kd]
    return joints, drives


def measure_mujoco(initial, model_file, *, drive_profile=None):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_file))
    data = mujoco.MjData(model)
    joints, drives = mujoco_arm_drives(model, drive_profile)
    qpos = [joint.qposadr.item() for joint in joints]
    qvel = [joint.dofadr.item() for joint in joints]
    finger_qpos = [model.joint(f"finger_joint{i}").qposadr.item() for i in (1, 2)]
    data.qpos[qpos] = initial
    data.qpos[finger_qpos] = FINGER_OPEN_M
    data.ctrl[drives] = initial
    finger = model.actuator("actuator8").id
    data.ctrl[finger] = model.actuator_ctrlrange[finger, 1]
    native_dt = float(model.opt.timestep)
    substeps = math.ceil(CONTROL_DT / native_dt)
    model.opt.timestep = CONTROL_DT / substeps
    mujoco.mj_forward(model, data)
    rows = [sample(0, initial, data.qpos[qpos].tolist(), data.qvel[qvel].tolist())]
    for tick, targets in enumerate(commands(initial), start=1):
        if any(model.actuator_ctrllimited[drive] and not low <= target <= high
               for drive, target, (low, high) in zip(drives, targets, model.actuator_ctrlrange[drives], strict=True)):
            raise ValueError(f"Step target falls beyond the native MuJoCo control range at tick {tick}.")
        data.ctrl[drives] = targets
        mujoco.mj_step(model, data, nstep=substeps)
        if not math.isclose(data.time, tick * CONTROL_DT, abs_tol=1e-10):
            raise RuntimeError(f"MuJoCo simulation time differs at tick {tick}.")
        rows.append(sample(tick, targets, data.qpos[qpos].tolist(), data.qvel[qvel].tolist()))
    config = {
        "mujoco_version": mujoco.__version__, "native_physics_dt_s": native_dt, "physics_dt_s": model.opt.timestep,
        "substeps": substeps, "gravity_m_s2": model.opt.gravity.tolist(),
        "drive_stiffness": model.actuator_gainprm[drives, 0].tolist(),
        "drive_damping": (-model.actuator_biasprm[drives, 2]).tolist(),
        "force_limits_nm": [model.actuator_forcerange[i].tolist() if model.actuator_forcelimited[i] else None
                            for i in drives],
        "armature": model.dof_armature[qvel].tolist(),
    }
    return rows, config


def describe(rows, initial):
    post = rows[PRE_STEPS:]
    q = [row["q_rad_1"] for row in post]
    target = initial[0] + STEP_RAD

    def crossing(level):
        threshold = initial[0] + level * STEP_RAD
        if q[0] >= threshold:
            return 0.0
        for index, (before, after) in enumerate(zip(q, q[1:])):
            if before < threshold <= after:
                return (index + (threshold - before) / (after - before)) * CONTROL_DT
        return None

    t10, t90 = crossing(0.1), crossing(0.9)
    last_outside = max((i for i, position in enumerate(q) if abs(position - target) > 0.02 * STEP_RAD), default=-1)
    final = q[-9:]
    return {
        "pre_step_q1_rad": q[0], "t10_s": t10, "t90_s": t90,
        "rise_10_90_s": t90 - t10 if t10 is not None and t90 is not None else None,
        "overshoot_rad": max(0.0, max(q) - target),
        "settling_2_pct_s": (last_outside + 1) * CONTROL_DT if len(q) - last_outside - 1 >= 9 else None,
        "last_0_3s_mean_abs_q1_error_rad": fmean(abs(position - target) for position in final),
        "max_other_joint_excursion_rad": max(
            abs(row[f"q_rad_{i}"] - initial[i - 1]) for row in post for i in range(2, 8)
        ),
    }


def write_trace(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_worker_result(output, engine, rows, settings):
    write_trace(output / f"{engine}.csv", rows)
    (output / f"{engine}.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
    print(f"I05 {engine} step saved {len(rows)} samples.", flush=True)


def read_trace(path):
    with path.open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if [row["tick"] for row in rows] != list(range(PRE_STEPS + POST_STEPS + 1)):
        raise ValueError(f"Incomplete step response in {path}.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mujoco-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mujoco-python", type=Path, default=Path.home() / ".venvs/franka-i05/bin/python")
    parser.add_argument("--engine", choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    case = json.loads(CASE.read_text())["common"]
    initial = case["initial_arm_joint_pos_rad"]
    if args.engine:
        if args.output is None:
            parser.error("Missing worker output directory.")
        if args.engine == "physx":
            run_physx(initial, case["seed"], args.output)
        else:
            rows, settings = measure_mujoco(initial, args.mujoco_model)
            write_worker_result(args.output, args.engine, rows, settings)
        return

    fk = json.loads(FK_REPORT.read_text())
    if not fk["passed"]:
        raise ValueError("Expected a passing cross-engine FK reference.")
    revision = subprocess.check_output(["git", "-C", str(ROOT / "external/IsaacLab"), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != fk["isaaclab_revision"]:
        raise ValueError("Isaac Lab revision differs from the FK reference.")
    model = args.mujoco_model.resolve(strict=True)
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    if model_sha != fk["mjcf_sha256"]:
        raise ValueError("Unexpected MuJoCo model. Use the pinned Menagerie checkout.")
    output = Path(tempfile.mkdtemp(prefix="joint-step-", dir=FK_REPORT.parent))
    print(f"I05 joint step: {output}", flush=True)
    measured = {}
    for engine, python in zip(ENGINES, (args.mujoco_python, sys.executable), strict=True):
        log = output / f"{engine}.log"
        command = [str(python), "-u", str(Path(__file__).resolve()), "--engine", engine, "--output", str(output),
                   "--mujoco-model", str(model)]
        with log.open("wb") as stream:
            finished = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if finished.returncode:
            raise RuntimeError(f"{engine} step failed with exit code {finished.returncode}. See {log}")
        settings_path = output / f"{engine}.json"
        trace_path = output / f"{engine}.csv"
        if not settings_path.is_file() or not trace_path.is_file():
            raise RuntimeError(f"{engine} exited before saving the step results. See {log}")
        measured[engine] = {
            "settings": json.loads(settings_path.read_text()),
            "rows": read_trace(trace_path),
        }
    physx, mujoco = (measured[engine]["rows"] for engine in ("physx", "mujoco"))
    target_keys = [f"target_rad_{i}" for i in range(1, 8)]
    if any(a["time_s"] != b["time_s"] or any(a[key] != b[key] for key in target_keys)
           for a, b in zip(physx, mujoco, strict=True)):
        raise ValueError("The two engines received different step commands.")
    report = {
        "description": "Open-loop input, native engine actuators, step in panda_joint1 only.",
        "control_dt_s": CONTROL_DT, "step_time_s": PRE_STEPS * CONTROL_DT, "duration_s": (PRE_STEPS + POST_STEPS) * CONTROL_DT,
        "step_amplitude_rad": STEP_RAD, "initial_arm_q_rad": initial, "initial_finger_pos_m": FINGER_OPEN_M,
        "isaaclab_revision": revision, "menagerie_revision": fk["menagerie_revision"], "mjcf_sha256": model_sha,
        "responses": {engine: {"settings": run["settings"], **describe(run["rows"], initial)}
                      for engine, run in measured.items()},
        "max_abs_between_engine_q1_rad": max(abs(a["q_rad_1"] - b["q_rad_1"])
                                              for a, b in zip(physx, mujoco, strict=True)),
    }
    path = output / "step-report.json"
    result = json.dumps(report, indent=2, allow_nan=False)
    path.write_text(result + "\n")
    print(result, flush=True)
    print(f"I05 joint step report: {path}", flush=True)


if __name__ == "__main__":
    main()
