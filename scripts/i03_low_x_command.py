"""Mix in extra low-X targets using the existing uniform X draw."""

import json
from pathlib import Path

import torch
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand

DESIGN = Path(__file__).resolve().parents[1] / "configs/i03-low-x-v1.json"
SAMPLE_PREFIX = "I03 low-X sample: "


def mix_x(x, original_range, extra_range, probability):
    original_low, original_high = original_range
    extra_low, extra_high = extra_range
    uniform = (x - original_low) / (original_high - original_low)
    extra = uniform < probability
    extra_x = extra_low + (extra_high - extra_low) * (uniform / probability)
    original_x = original_low + (original_high - original_low) * ((uniform - probability) / (1.0 - probability))
    return torch.where(extra, extra_x, original_x), extra


class MixedXUniformPoseCommand(UniformPoseCommand):
    def __init__(self, cfg, env):
        design = json.loads(DESIGN.read_text())
        self.original_range = tuple(cfg.ranges.pos_x)
        self.extra_range = tuple(design["extra_x_range_m"])
        self.extra_probability = design["extra_x_probability"]
        if not (
            self.original_range == tuple(design["original_x_range_m"])
            and self.original_range[0] <= self.extra_range[0] < self.extra_range[1] <= self.original_range[1]
            and 0.0 < self.extra_probability < 1.0
        ):
            raise ValueError("X ranges or mixture probability differ from the low-X design.")
        self.reported_sample = False
        super().__init__(cfg, env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        x, extra = mix_x(
            self.pose_command_b[env_ids, 0], self.original_range, self.extra_range, self.extra_probability,
        )
        self.pose_command_b[env_ids, 0] = x
        if not self.reported_sample and x.numel():
            low, high = self.extra_range
            sample = {
                "commands": x.numel(),
                "extra_branch": extra.count_nonzero().item(),
                "in_extra_range": ((x >= low) & (x <= high)).count_nonzero().item(),
                "min_x_m": x.min().item(),
                "max_x_m": x.max().item(),
            }
            print(SAMPLE_PREFIX + json.dumps(sample, allow_nan=False), flush=True)
            self.reported_sample = True
