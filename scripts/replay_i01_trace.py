"""Reload a Franka Reach PPO checkpoint and record a bounded physics rollout."""

import argparse
import csv
import math
from pathlib import Path

from isaaclab.app import AppLauncher

TASK = "Isaac-Reach-Franka-Play-v0"
STEPS = 60
SEED = 1000


def record_rollout(checkpoint: Path, trace: Path):
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    import isaaclab_tasks  # noqa: F401
    from isaaclab.utils.math import combine_frame_transforms
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

    env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    env_cfg.seed = SEED
    env_cfg.log_dir = str(trace.parent)
    env_cfg.commands.ee_pose.debug_vis = False
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg.seed = SEED

    env = gym.make(TASK, cfg=env_cfg)
    try:
        vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        sim_env = vec_env.unwrapped
        runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=sim_env.device)
        runner.load(str(checkpoint), load_optimizer=False)
        print(f"Loaded checkpoint: {checkpoint}", flush=True)
        policy = runner.get_inference_policy(device=sim_env.device)
        robot = sim_env.scene["robot"]
        # Some Franka USD versions merge fixed links into the next body.
        chain = [f"panda_link{i}" for i in range(9) if f"panda_link{i}" in robot.body_names]
        body_ids, names = robot.find_bodies([*chain, "panda_hand"], preserve_order=True)
        fields = [
            "step", "sim_time_s", "position_error_m",
            *(f"{name}_{axis}_w_m" for name in ["target", *names] for axis in "xyz"),
            *(f"raw_action_{i}" for i in range(vec_env.num_actions)),
        ]
        temp_trace = trace.with_suffix(".tmp")
        with temp_trace.open("w", newline="") as stream, torch.inference_mode():
            writer = csv.writer(stream)
            writer.writerow(fields)
            obs = vec_env.get_observations()
            for step in range(1, STEPS + 1):
                actions = policy(obs)
                obs, _, dones, _ = vec_env.step(actions)
                if dones[0].item():
                    raise RuntimeError(f"Franka replay ended early at step {step}")

                goal_b = sim_env.command_manager.get_command("ee_pose")[:, :3]
                goal_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, goal_b)
                body_pos = robot.data.body_pos_w[0, body_ids]
                error = torch.linalg.vector_norm(body_pos[-1] - goal_w[0]).item()
                row = [step, step * sim_env.step_dt, error, *goal_w[0].tolist(),
                       *body_pos.flatten().tolist(), *actions[0].tolist()]
                if not all(map(math.isfinite, row)):
                    raise RuntimeError(f"Franka replay produced non-finite values at step {step}")
                writer.writerow(row)
        temp_trace.replace(trace)
        print(f"Recorded {STEPS} physics steps: {trace}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()

    app = AppLauncher(headless=True, experience="isaaclab.python.headless.kit").app
    try:
        record_rollout(args.checkpoint, args.trace)
    finally:
        app.close()
