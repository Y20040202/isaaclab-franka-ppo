"""Apply a zero- or one-control-step delay before the action manager."""

import json
import math

import torch
from isaaclab.envs import ManagerBasedRLEnv

from evaluate_i02 import ARM_JOINTS

from train_i04_delay import AUDIT_PREFIX, PHASE_PREFIX, DelaySchedule


class EpisodeActionDelay:
    """Maintain one command of history and a delay assignment per environment."""

    def __init__(self, env_count, action_dim, seed, device):
        self.previous = torch.zeros((env_count, action_dim), device=device)
        self.delayed = torch.zeros((env_count, 1), dtype=torch.bool, device=device)
        self.random = torch.Generator(device=device).manual_seed(seed)

    def reset(self, env_ids, hold_action, probability):
        self.previous[env_ids] = hold_action
        self.delayed[env_ids] = torch.rand(
            (len(env_ids), 1), device=self.previous.device, generator=self.random,
        ) < probability

    def submit(self, current):
        applied = torch.where(self.delayed, self.previous, current)
        self.previous.copy_(current)
        return applied


class DelayTrainingEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, *, delay_schedule=DelaySchedule(), **kwargs):
        self.action_delay = None
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self.robot = self.scene["robot"]
        action = self.action_manager.get_term("arm_action")
        mapping = action.IO_descriptor
        if (
            self.action_manager.total_action_dim != len(ARM_JOINTS)
            or set(mapping.joint_names) != set(ARM_JOINTS)
            or mapping.clip is not None
            or not math.isclose(self.step_dt, 1 / 30, rel_tol=0, abs_tol=1e-9)
        ):
            raise ValueError("Unexpected Franka action mapping or control period for I04.")
        self.joint_ids, _ = self.robot.find_joints(mapping.joint_names, preserve_order=True)
        self.scale = torch.as_tensor(mapping.scale, device=self.device)
        self.offset = torch.as_tensor(mapping.offset, device=self.device)
        if not (torch.isfinite(self.scale).all() and (self.scale != 0).all() and torch.isfinite(self.offset).all()):
            raise ValueError("The Franka action scale or offset is invalid.")
        self.action_delay = EpisodeActionDelay(self.num_envs, len(ARM_JOINTS), cfg.seed, self.device)
        self.audit_step = 0
        self.delay_schedule = delay_schedule
        self.second_phase = None
        if delay_schedule.switch_step is not None:
            self.second_phase = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.action_delay is not None:
            joints = self.robot.data.joint_pos[env_ids][:, self.joint_ids]
            step = self.common_step_counter
            probability = self.delay_schedule.probability(step)
            self.action_delay.reset(env_ids, (joints - self.offset) / self.scale, probability)
            if self.second_phase is not None:
                self.second_phase[env_ids] = step >= self.delay_schedule.switch_step

    def step(self, action):
        control_step = self.common_step_counter
        switch_step = self.delay_schedule.switch_step
        if switch_step is not None and control_step in (switch_step, switch_step + self.max_episode_length):
            stage = "switch" if control_step == switch_step else "after_episode_window"
            counts = int(self.action_delay.delayed.sum().item())
            switched = int(self.second_phase.sum().item())
            print(PHASE_PREFIX + json.dumps({
                "stage": stage,
                "control_step": control_step,
                "max_episode_control_steps": self.max_episode_length,
                "delay_probability": self.delay_schedule.probability(control_step),
                "zero_step_envs": self.num_envs - counts,
                "one_step_envs": counts,
                "environments_reset_under_second_probability": switched,
            }), flush=True)
        action = action.to(self.device)
        audit = self.audit_step < 2
        if audit:
            previous = self.action_delay.previous.clone()
            delayed = self.action_delay.delayed[:, 0]
        applied = self.action_delay.submit(action)
        if audit:
            if not torch.equal(applied[delayed], previous[delayed]) or not torch.equal(
                applied[~delayed], action[~delayed],
            ):
                raise RuntimeError("I04 action history does not match the selected delay.")
            if self.audit_step == 0:
                initial = self.robot.data.joint_pos[:, self.joint_ids]
                if not torch.allclose(
                    applied[delayed] * self.scale + self.offset, initial[delayed], atol=1e-6, rtol=0,
                ):
                    raise RuntimeError("I04 first delayed arm command does not match the reset position.")
            self.audit_step += 1
            count = int(delayed.sum().item())
            print(AUDIT_PREFIX + json.dumps({
                "step": self.audit_step,
                "control_dt_s": self.step_dt,
                "delay_probability": self.delay_schedule.probability(self.common_step_counter),
                "zero_step_envs": self.num_envs - count,
                "one_step_envs": count,
                "first_hold_checked": self.audit_step == 1,
            }), flush=True)
        return super().step(applied)
