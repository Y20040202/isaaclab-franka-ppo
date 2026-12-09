"""Capture the evaluated RSL-RL actor's true input and command chain."""

import json
from copy import deepcopy
from importlib.metadata import version

import torch

OBS_TERMS = ("joint_pos", "joint_vel", "pose_command", "actions")
ARRAY_KEYS = ("obs", "actions", "ema_actions", "applied_actions", "joint_targets_rad")


class PolicyCapture:
    def __init__(self, sim, robot, arm_action, runner, sample, clip, alpha):
        self.rows = []
        self.policy = runner.alg.policy
        self.normalizer = self.policy.actor_obs_normalizer
        manager = sim.observation_manager
        names = manager.active_terms["policy"]
        shapes = manager.group_obs_term_dim["policy"]
        if (
            list(names) != list(OBS_TERMS) or self.policy.obs_groups["policy"] != ["policy"]
            or self.policy.is_recurrent or self.policy.state_dependent_std
            or any(len(shape) != 1 for shape in shapes)
        ):
            raise ValueError("Unexpected Franka Reach actor observation or network contract.")
        for name in names:
            term = getattr(sim.cfg.observations.policy, name)
            if term.clip is not None or term.scale is not None or term.modifiers or term.history_length:
                raise ValueError(f"Unexpected preprocessing for observation term {name}.")
        obs_joints = list(robot.joint_names)
        terms = []
        start = 0
        for name, (width,) in zip(names, shapes, strict=True):
            terms.append({"name": name, "columns": [start, start + width]})
            start += width
        io = arm_action.IO_descriptor
        action_joints = list(io.joint_names)
        size = len(action_joints)
        if (
            [shape[0] for shape in shapes] != [len(obs_joints), len(obs_joints), 7, size]
            or sample.shape != (1, start) or sample.dtype != torch.float32 or size != 7
        ):
            raise ValueError("Unexpected observation dimensions, action count, or dtype.")
        if io.clip is not None:
            raise ValueError("I05 expects the frozen task's unclipped joint position mapping.")
        indices, _ = robot.find_joints(action_joints, preserve_order=True)
        scale = torch.as_tensor(io.scale, device=sample.device, dtype=sample.dtype).reshape(-1).expand(size)
        offset = torch.as_tensor(io.offset, device=sample.device, dtype=sample.dtype).reshape(-1).expand(size)
        self.scale = scale[None, :]
        self.offset = offset[None, :]
        self.initial = robot.data.joint_pos[:, indices].clone()
        if not torch.isfinite(scale).all() or (scale == 0).any() or not torch.isfinite(offset).all():
            raise ValueError("Non-finite or zero-scale action transform.")
        self.contract = {
            "schema_version": 1,
            "input": {"name": "obs", "shape": [1, start], "dtype": "float32"},
            "output": {"name": "actions", "shape": [1, size], "dtype": "float32"},
            "observation_terms": terms,
            "observation_joint_order": obs_joints,
            "observation_default_joint_pos_rad": robot.data.default_joint_pos[0].tolist(),
            "observation_default_joint_vel_rad_s": robot.data.default_joint_vel[0].tolist(),
            "pose_command": {"frame": "robot_base", "fields": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
            "observation_units": {"joint_pos": "relative rad", "joint_vel": "relative rad/s",
                                  "pose_command": "m and unit quaternion", "actions": "unitless"},
            "last_action_observation": "previous action received by the Isaac Lab action manager",
            "normalization": {"module": type(self.normalizer).__name__, "in_onnx_graph": True,
                              "enabled": not isinstance(self.normalizer, torch.nn.Identity)},
            "action_joint_order": action_joints,
            "action_scale": scale.tolist(), "action_offset_rad": offset.tolist(), "wrapper_clip": clip,
            "action_ema_alpha": alpha, "control_dt_s": sim.step_dt,
            "pipeline": ["raw_actor", "ema", "delay_fifo", "wrapper_clip", "joint_position_mapping"],
            "export_versions": {name: version(name) for name in ("torch", "isaaclab", "rsl-rl-lib")},
        }
        self.initial_hold = ((self.initial - self.offset) / self.scale)[0].tolist()

    def export(self, folder):
        actor = torch.nn.Sequential(deepcopy(self.normalizer), deepcopy(self.policy.actor)).cpu().eval()
        sample = self.rows[0][:, :self.contract["input"]["shape"][1]]
        with torch.no_grad():
            torch.onnx.export(actor, (sample,), str(folder / "policy.onnx"), opset_version=18,
                              input_names=["obs"], output_names=["actions"], dynamo=False, external_data=False)

    def record(self, obs, actions, filtered, raw, target):
        self.rows.append(torch.cat((obs, actions, filtered, raw, target), dim=1).cpu())

    def save(self, directory):
        import numpy as np

        size = self.contract["output"]["shape"][1]
        width = self.contract["input"]["shape"][1]
        columns = torch.cat(self.rows).split([width, size, size, size, size], dim=1)
        np.savez_compressed(
            directory / "policy-io.npz", initial_hold_action=np.asarray(self.initial_hold, dtype=np.float32),
            **{key: col.numpy() for key, col in zip(ARRAY_KEYS, columns, strict=True)},
        )
        (directory / "policy-contract.json").write_text(json.dumps(self.contract, indent=2, allow_nan=False) + "\n")
