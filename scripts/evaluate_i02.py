"""Evaluate a Franka Reach checkpoint at a fixed start and target."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

if __package__:
    from . import i04_encoder_noise as encoder
    from . import i04_mass_perturbation as mass
    from .i04_sim_guard import GUARD_MODES, guard_rollout
else:
    import i04_encoder_noise as encoder
    import i04_mass_perturbation as mass
    from i04_sim_guard import GUARD_MODES, guard_rollout

ROOT = Path(__file__).resolve().parents[1]
TASK = "Isaac-Reach-Franka-Play-v0"
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
HORIZON_S = 5.0
POSITION_LIMIT_M = 0.020
HOLD_STEPS = 10
DELAY_STEPS = (0, 1, 2)


class ActionDelay:
    """Hold the start command until the history contains a policy action."""

    def __init__(self, steps, hold_action=None):
        self.pending = deque([hold_action] * steps)

    def submit(self, current):
        if not self.pending:
            return current
        self.pending.append(current.clone())
        return self.pending.popleft()


class ActionSmoother:
    """Blend each policy action with the previous filtered command."""

    def __init__(self, alpha):
        if not 0 < alpha <= 1:
            raise ValueError("Action smoothing alpha must be in (0, 1].")
        self.alpha = alpha
        self.previous = None

    def submit(self, current):
        if self.alpha == 1:
            return current
        filtered = current if self.previous is None else self.previous.lerp(current, self.alpha)
        self.previous = filtered.clone()
        return filtered


def summarize(rows, planned_steps, control_dt):
    """Score sampled positions after each control step."""
    first_reach = None
    streak = max_streak = 0
    for row in rows:
        if row["position_error_m"] <= POSITION_LIMIT_M:
            streak += 1
            max_streak = max(max_streak, streak)
            if streak == HOLD_STEPS and first_reach is None:
                first_reach = row["sim_time_s"]
        else:
            streak = 0

    full_window = len(rows) == planned_steps
    reached = full_window and first_reach is not None
    final_errors = [row["position_error_m"] for row in rows[-math.ceil(1.0 / control_dt):]]
    return {
        "planned_steps": planned_steps,
        "recorded_steps": len(rows),
        "control_dt_s": control_dt,
        "position_limit_mm": 1000 * POSITION_LIMIT_M,
        "hold_steps_required": HOLD_STEPS,
        "longest_hold_steps": max_streak,
        "reached": reached,
        "time_to_reach_s": first_reach if reached else None,
        "min_position_error_mm": 1000 * min(row["position_error_m"] for row in rows) if rows else None,
        "final_1s_mean_position_error_mm": 1000 * fmean(final_errors) if full_window else None,
    }


def summarize_motion(rows):
    """Measure changes between adjacent commands and RMS measured joint speed."""
    fields = ("policy_action", "joint_target_rad")
    actions, targets = (
        [[row[f"{field}_{i}"] for i in range(1, 8)] for row in rows] for field in fields
    )
    return {
        "mean_policy_action_delta_l2": fmean(math.dist(a, b) for a, b in zip(actions, actions[1:]))
        if len(actions) > 1 else None,
        "mean_joint_target_delta_l2_rad": fmean(math.dist(a, b) for a, b in zip(targets, targets[1:]))
        if len(targets) > 1 else None,
        "joint_velocity_rms_rad_s": math.sqrt(fmean(
            row[f"joint_vel_rad_s_{i}"] ** 2 for row in rows for i in range(1, 8)
        )) if rows else None,
    }


def recover_result(run_dir, case):
    """Rebuild position metrics from a complete fixed-target trajectory."""
    trace = run_dir / "trajectory.csv"
    rows = []
    saved_target = None
    delay_steps = 0
    action_smoothing_alpha = 1.0
    encoder_noise_std_rad = 0.0
    with trace.open(newline="") as stream:
        for step, row in enumerate(csv.DictReader(stream), start=1):
            if row.get("guard_mode"):
                raise ValueError("Guard monitoring requires the original physics-step summary.")
            time_s = float(row["sim_time_s"])
            target = [float(row[f"target_{key}_base_m"]) for key in "xyz"]
            target += [float(row[f"target_{key}_base"]) for key in ("qw", "qx", "qy", "qz")]
            position = [float(row[f"ee_{key}_base_m"]) for key in "xyz"]
            error = math.dist(position, target[:3])
            logged_error = float(row["position_error_m"])
            recorded_delay = int(row.get("delay_steps", 0))
            recorded_alpha = float(row.get("action_smoothing_alpha", 1.0))
            recorded_noise = float(row.get("encoder_noise_std_rad", 0.0))
            if float(row.get("hand_mass_scale", 1.0)) != 1.0:
                raise ValueError("The hand-mass intervention requires the original physics summary.")
            if step == 1:
                control_dt = time_s
                saved_target = target
                delay_steps = recorded_delay
                action_smoothing_alpha = recorded_alpha
                encoder_noise_std_rad = recorded_noise
                if math.dist(target[:3], case["target_pos_base_m"]) > 1e-6:
                    raise ValueError("Recorded target does not match the selected case.")
            if not (
                all(map(math.isfinite, [time_s, error, *target]))
                and time_s > 0
                and int(row["step"]) == step
                and math.isclose(time_s, step * control_dt, abs_tol=1e-9)
                and target == saved_target
                and recorded_delay == delay_steps
                and delay_steps in DELAY_STEPS
                and recorded_alpha == action_smoothing_alpha
                and 0 < action_smoothing_alpha <= 1
                and math.isfinite(recorded_noise) and recorded_noise == encoder_noise_std_rad >= 0
                and math.isclose(error, logged_error, abs_tol=1e-9)
            ):
                raise ValueError(f"Inconsistent trajectory at step {step}.")
            rows.append({"sim_time_s": time_s, "position_error_m": error})

    if not rows:
        raise ValueError(f"No control steps recorded in {trace}.")
    planned_steps = math.ceil(HORIZON_S / control_dt)
    if len(rows) != planned_steps:
        raise ValueError(f"Trajectory is incomplete: expected {planned_steps} steps, found {len(rows)}.")

    return {
        **summarize(rows, planned_steps, control_dt),
        "delay_steps": delay_steps,
        "delay_ms": 1000 * delay_steps * control_dt,
        "action_smoothing_alpha": action_smoothing_alpha,
        "encoder_noise_std_rad": encoder_noise_std_rad,
        **({"encoder_noise_sequence": encoder.ENCODER_NOISE_SEQUENCE} if encoder_noise_std_rad else {}),
        "result_source": "trajectory_recovery",
        "trajectory_file": trace.name,
        "terminated_early_at_step": None,
        "joint_names": ARM_JOINTS,
        "observed_target_base_xyz_wxyz": saved_target,
    }


def write_summary(run_dir, result):
    """Publish the result before the simulator can terminate the process."""
    path = run_dir / "summary.json"
    with tempfile.TemporaryDirectory(prefix=".summary-", dir=run_dir) as staging:
        temporary = Path(staging) / "summary.json"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.link(temporary, path)
    print(json.dumps({key: result[key] for key in (
        "delay_steps", "delay_ms", "recorded_steps", "reached", "longest_hold_steps", "time_to_reach_s",
        "min_position_error_mm", "final_1s_mean_position_error_mm",
    )}, indent=2), flush=True)
    print(f"I02 case completed: {path}", flush=True)


def reset_case_joints(env, env_ids, arm_positions_rad):
    robot = env.scene["robot"]
    arm_ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
    positions = robot.data.default_joint_pos[env_ids].clone()
    positions[:, arm_ids] = positions.new_tensor(arm_positions_rad)
    robot.write_joint_state_to_sim(positions, positions.new_zeros(positions.shape), env_ids=env_ids)


def evaluate(case, checkpoint, run_dir, provenance, delay_steps=0, action_smoothing_alpha=1.0, *,
             encoder_noise_std_rad=0.0, hand_mass_scale=1.0, guard_mode=None, policy_capture=None):
    # Initialize Omniverse before importing extensions that need a running app.
    from isaaclab.app import AppLauncher

    os.environ.update(ENABLE_CAMERAS="0", LIVESTREAM="0")
    app = AppLauncher(headless=True, experience="isaaclab.python.headless.kit").app
    try:
        rollout(case, checkpoint, run_dir, provenance, delay_steps, action_smoothing_alpha,
                encoder_noise_std_rad=encoder_noise_std_rad, hand_mass_scale=hand_mass_scale, guard_mode=guard_mode,
                policy_capture=policy_capture)
    finally:
        app.close()


def rollout(case, checkpoint, run_dir, provenance, delay_steps, action_smoothing_alpha=1.0, *,
            encoder_noise_std_rad=0.0, hand_mass_scale=1.0, guard_mode=None, policy_capture=None):
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    import isaaclab_tasks  # noqa: F401
    from isaaclab.envs.mdp.observations import joint_pos_rel
    from isaaclab.utils.math import quat_error_magnitude, quat_from_euler_xyz, subtract_frame_transforms
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

    env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    env_cfg.seed = case["seed"]
    env_cfg.log_dir = str(run_dir)
    env_cfg.observations.policy.enable_corruption = False
    # Keep the trained policy's nominal joint references when changing the reset state.
    reset = env_cfg.events.reset_robot_joints
    reset.func = reset_case_joints
    reset.params = {"arm_positions_rad": case["initial_arm_joint_pos_rad"]}
    command = env_cfg.commands.ee_pose
    command.debug_vis = False
    command.resampling_time_range = (HORIZON_S + 1.0,) * 2
    for field, value in zip(("pos_x", "pos_y", "pos_z"), case["target_pos_base_m"], strict=True):
        setattr(command.ranges, field, (value, value))
    for field, value in zip(("roll", "pitch", "yaw"), case["target_rpy_base_rad"], strict=True):
        setattr(command.ranges, field, (value, value))
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg.seed = case["seed"]

    env = gym.make(TASK, cfg=env_cfg)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        sim = wrapped.unwrapped
        robot = sim.scene["robot"]
        (hand,), _ = robot.find_bodies(mass.HAND_BODY)
        hand_properties = None
        if hand_mass_scale != 1.0:
            nominal_mass_properties = mass.scale_hand_mass(robot, hand, hand_mass_scale)
            hand_properties = mass.verify_hand_mass(robot, hand, hand_mass_scale, nominal_mass_properties)
        arm_ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
        arm_action = sim.action_manager.get_term("arm_action")
        action_io = arm_action.IO_descriptor
        action_joint_names = action_io.joint_names
        action_order = [action_joint_names.index(name) for name in ARM_JOINTS]
        dt = sim.step_dt
        planned_steps = math.ceil(HORIZON_S / dt)
        if planned_steps >= sim.max_episode_length:
            raise RuntimeError("Episode timeout must exceed the full evaluation window.")
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=sim.device)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=sim.device)

        start_pos = robot.data.joint_pos[0, arm_ids].tolist()
        start_vel = robot.data.joint_vel[0, arm_ids].tolist()
        if any(abs(a - b) > 1e-6 for a, b in zip(start_pos, case["initial_arm_joint_pos_rad"], strict=True)):
            raise RuntimeError(f"Initial joint positions differ from the case: {start_pos}")
        if any(abs(v) > 1e-6 for v in start_vel):
            raise RuntimeError(f"Initial joint velocities differ from zero: {start_vel}")
        hold_action = None
        if delay_steps:
            if sim.action_manager.total_action_dim != len(ARM_JOINTS):
                raise RuntimeError("The delay setup expects a seven-joint arm command.")
            joint_ids = [arm_ids[ARM_JOINTS.index(name)] for name in action_joint_names]
            initial_target = robot.data.joint_pos[:, joint_ids]
            scale = torch.as_tensor(action_io.scale, dtype=initial_target.dtype, device=sim.device)
            offset = torch.as_tensor(action_io.offset, dtype=initial_target.dtype, device=sim.device)
            hold_action = (initial_target - offset) / scale
            if not torch.isfinite(hold_action).all().item():
                raise RuntimeError("The action mapping did not produce a finite hold command.")
        action_delay = ActionDelay(delay_steps, hold_action)
        action_smoother = ActionSmoother(action_smoothing_alpha)
        target = sim.command_manager.get_command("ee_pose").clone()
        if math.dist(target[0, :3].tolist(), case["target_pos_base_m"]) > 1e-6:
            raise RuntimeError(f"Configured and observed target positions differ: {target}")
        angles = target.new_tensor([case["target_rpy_base_rad"]])
        desired_quat = quat_from_euler_xyz(*angles.unbind(dim=1))
        if quat_error_magnitude(target[:, 3:7], desired_quat).item() > 1e-5:
            raise RuntimeError(f"Configured and observed target orientations differ: {target}")
        print(f"Loaded checkpoint: {checkpoint}", flush=True)
        print(f"Case {case['case_id']}: start {start_pos}, target {target[0].tolist()}", flush=True)

        fields = [
            "step", "sim_time_s", "position_error_m", "orientation_error_rad", "delay_steps", "action_smoothing_alpha",
            *(f"{name}_{axis}_base_m" for name in ("ee", "target") for axis in "xyz"),
            *(f"{name}_{axis}_base" for name in ("ee", "target") for axis in "qw qx qy qz".split()),
            *(f"{name}_{i}" for name in (
                "joint_pos_rad", "joint_vel_rad_s", "policy_action", "applied_action", "joint_target_rad",
            ) for i in range(1, 8)),
        ]
        if hand_properties is not None:
            fields.append("hand_mass_scale")
        if encoder_noise_std_rad:
            term = getattr(env_cfg.observations.policy, encoder.JOINT_POSITION_TERM)
            if (
                term.func is not joint_pos_rel or term.params or term.scale is not None
                or term.clip is not None or term.modifiers or term.history_length
            ):
                raise RuntimeError("Encoder noise expects an unscaled, unmodified relative joint position term.")
            manager = sim.observation_manager
            columns = encoder.encoder_observation_columns(
                manager.active_terms["policy"], manager.group_obs_term_dim["policy"], robot.joint_names,
            )
            fields.extend(("encoder_noise_std_rad", *encoder.ENCODER_NOISE_FIELDS))
        rows = []
        terminated_step = None
        guard_context = nullcontext()
        if guard_mode:
            fields.append("guard_mode")
            guard_context = guard_rollout(
                sim, arm_action, robot, action_joint_names, hand, target[0, :3], guard_mode, subtract_frame_transforms,
            )
        with torch.inference_mode(), guard_context as guard:
            obs = wrapped.get_observations()
            capture = None
            if policy_capture:
                if __package__:
                    from .i05_policy_capture import PolicyCapture
                else:
                    from i05_policy_capture import PolicyCapture

                capture = PolicyCapture(sim, robot, arm_action, runner, obs["policy"],
                                        agent_cfg.clip_actions, action_smoothing_alpha)
            if encoder_noise_std_rad:
                clean_position = robot.data.joint_pos[:, arm_ids] - robot.data.default_joint_pos[:, arm_ids]
                if not torch.allclose(obs["policy"][:, columns], clean_position, atol=1e-6, rtol=0):
                    raise RuntimeError("Policy joint position columns differ from the simulator's relative joint positions.")
                encoder_noise = obs["policy"].new_tensor(encoder.standard_encoder_noise(case["case_id"], planned_steps))
                encoder_noise *= encoder_noise_std_rad
            for step in range(1, planned_steps + 1):
                policy_obs = obs
                if encoder_noise_std_rad:
                    policy_obs = encoder.perturb_encoder_observation(obs, columns, encoder_noise[step - 1])
                    observed_noise = (policy_obs["policy"][:, columns] - obs["policy"][:, columns])[0].tolist()
                if capture is not None:
                    captured_obs = policy_obs["policy"].clone()
                actions = policy(policy_obs)
                filtered = action_smoother.submit(actions)
                submitted = action_delay.submit(filtered)
                obs, _, dones, _ = wrapped.step(submitted)
                if dones[0].item():
                    # Isaac Lab auto-resets on done. Exclude that step's reset state.
                    terminated_step = step
                    break
                if not torch.equal(target, sim.command_manager.get_command("ee_pose")):
                    raise RuntimeError(f"Target changed during evaluation at step {step}.")
                joint_targets = arm_action.processed_actions[0, action_order].tolist()
                if capture is not None:
                    capture.record(captured_obs, actions, filtered, arm_action.raw_actions, arm_action.processed_actions)
                if action_smoothing_alpha < 1:
                    expected = submitted if agent_cfg.clip_actions is None else submitted.clamp(
                        -agent_cfg.clip_actions, agent_cfg.clip_actions,
                    )
                    if not torch.allclose(expected, arm_action.raw_actions, rtol=0, atol=1e-6):
                        raise RuntimeError(f"Arm actions differ from filtered commands at step {step}.")
                if step <= delay_steps and math.dist(joint_targets, start_pos) > 1e-6:
                    raise RuntimeError(f"Hold command did not preserve initial joint targets at step {step}.")
                position, quaternion = subtract_frame_transforms(
                    robot.data.root_pos_w, robot.data.root_quat_w,
                    robot.data.body_pos_w[:, hand], robot.data.body_quat_w[:, hand],
                )
                ee_pos, goal_pos = position[0].tolist(), target[0, :3].tolist()
                values = [
                    step, step * dt, math.dist(ee_pos, goal_pos),
                    quat_error_magnitude(quaternion, target[:, 3:7]).item(), delay_steps, action_smoothing_alpha,
                    *ee_pos, *goal_pos, *quaternion[0].tolist(), *target[0, 3:7].tolist(),
                    *robot.data.joint_pos[0, arm_ids].tolist(), *robot.data.joint_vel[0, arm_ids].tolist(),
                    *actions[0, action_order].tolist(), *arm_action.raw_actions[0, action_order].tolist(),
                    *joint_targets,
                ]
                if hand_properties is not None:
                    values.append(hand_mass_scale)
                if encoder_noise_std_rad:
                    values.extend((encoder_noise_std_rad, *observed_noise))
                if not all(map(math.isfinite, values)):
                    raise RuntimeError(f"Non-finite state or command at step {step}.")
                if guard_mode:
                    values.append(guard_mode)
                rows.append(dict(zip(fields, values, strict=True)))

        if capture is not None:
            if len(rows) != planned_steps:
                raise RuntimeError("Policy capture requires a complete rollout.")
            capture.save(run_dir)
            if policy_capture == "export":
                capture.export(run_dir)
        if hand_properties is not None:
            mass.verify_hand_mass(robot, hand, hand_mass_scale, nominal_mass_properties)
        with (run_dir / "trajectory.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        write_summary(run_dir, {
            **provenance,
            **summarize(rows, planned_steps, dt),
            **summarize_motion(rows),
            "delay_steps": delay_steps,
            "delay_ms": 1000 * delay_steps * dt,
            "action_smoothing_alpha": action_smoothing_alpha,
            "action_clip": agent_cfg.clip_actions,
            "hand_mass_scale": hand_mass_scale,
            **({"hand_mass_properties": hand_properties} if hand_properties is not None else {}),
            **({"sim_guard": guard} if guard is not None else {}),
            "encoder_noise_std_rad": encoder_noise_std_rad,
            **({"encoder_noise_sequence": encoder.ENCODER_NOISE_SEQUENCE} if encoder_noise_std_rad else {}),
            "terminated_early_at_step": terminated_step,
            "initial_joint_pos_rad": start_pos,
            "initial_joint_vel_rad_s": start_vel,
            "joint_names": ARM_JOINTS,
            "observed_target_base_xyz_wxyz": target[0].tolist(),
        })
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case", type=Path, default=ROOT / "configs/i02-dev-001.json")
    parser.add_argument("--delay-steps", type=int, choices=DELAY_STEPS,
                              help="Delay arm commands by this many control steps (default: 0).")
    parser.add_argument("--action-smoothing-alpha", type=float,
                              help="Weight of the current policy action in the EMA (default: 1.0).")
    parser.add_argument("--encoder-noise-std-rad", type=float, default=0.0,
                        help="Gaussian noise standard deviation in the observed arm joint positions.")
    parser.add_argument("--hand-mass-scale", type=float, default=1.0,
                        help="Scale panda_hand mass and inertia by this positive factor.")
    parser.add_argument("--guard-mode", choices=GUARD_MODES, help="Enable the simulation joint and workspace guard.")
    parser.add_argument("--policy-capture", choices=("record", "export"),
                        help="Record real actor I/O, optionally exporting a batch-1 ONNX graph.")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--recover-run", type=Path, help="Rebuild a missing summary from a complete trajectory.")
    outputs.add_argument("--output-dir", type=Path, help="Write a new evaluation to this directory.")
    args = parser.parse_args()
    if not math.isfinite(args.encoder_noise_std_rad) or args.encoder_noise_std_rad < 0:
        parser.error("--encoder-noise-std-rad must be finite and nonnegative.")
    if not math.isfinite(args.hand_mass_scale) or args.hand_mass_scale <= 0:
        parser.error("--hand-mass-scale must be finite and positive.")
    if args.recover_run is not None and (
        args.delay_steps is not None or args.action_smoothing_alpha is not None
        or args.encoder_noise_std_rad or args.hand_mass_scale != 1.0 or args.guard_mode or args.policy_capture
    ):
        parser.error("--recover-run reads the intervention settings from the trajectory.")
    if args.policy_capture and args.guard_mode:
        parser.error("The I05 capture uses the unguarded action mapping.")
    alpha = 1.0 if args.action_smoothing_alpha is None else args.action_smoothing_alpha
    if not 0 < alpha <= 1:
        parser.error("--action-smoothing-alpha must be in (0, 1].")
    checkpoint = args.checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    case_bytes = args.case.read_bytes()
    case = json.loads(case_bytes)

    provenance = {
        "case": case,
        "case_sha256": hashlib.sha256(case_bytes).hexdigest(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checksum,
        "task": TASK,
    }
    if args.recover_run is not None:
        run = args.recover_run.resolve(strict=True)
        if (run / "summary.json").exists():
            parser.error(f"Summary already exists: {run / 'summary.json'}")
        write_summary(run, {**provenance, **recover_result(run, case)})
        return

    if args.output_dir is not None:
        run = args.output_dir.resolve()
        run.mkdir(parents=True)
    else:
        evidence = ROOT / "evidence/i02"
        evidence.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = Path(tempfile.mkdtemp(prefix=f"fixed-{stamp}-", dir=evidence))
    print(f"I02 run: {run}", flush=True)
    evaluate(case, checkpoint, run, provenance, args.delay_steps or 0, alpha,
             encoder_noise_std_rad=args.encoder_noise_std_rad, hand_mass_scale=args.hand_mass_scale,
             guard_mode=args.guard_mode, policy_capture=args.policy_capture)


if __name__ == "__main__":
    main()
