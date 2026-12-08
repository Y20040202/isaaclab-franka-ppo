"""Launch the pinned Isaac Lab trainer with the I04 delay environment."""

import argparse
import json
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path

from run_i03_pilot import TRAIN, sha256

DELAY_PROBABILITY = 0.5
AUDIT_PREFIX = "I04 training delay: "
RAMP_PREFIX = "I04 training ramp: "
WARM_START_PREFIX = "I04 model warm start: "
TASK = "Isaac-Reach-Franka-v0"


@dataclass(frozen=True)
class DelaySchedule:
    max_probability: float = DELAY_PROBABILITY
    ramp_start_step: int = 0
    ramp_steps: int = 0

    def probability(self, control_step):
        if not self.ramp_steps:
            return self.max_probability
        fraction = (control_step - self.ramp_start_step) / self.ramp_steps
        return self.max_probability * min(1.0, max(0.0, fraction))


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--i04-warm-start", type=Path)
    parser.add_argument("--i04-reference-sha256")
    parser.add_argument("--i04-probability", type=float, default=DELAY_PROBABILITY)
    parser.add_argument("--i04-ramp-start-step", type=int, default=0)
    parser.add_argument("--i04-ramp-steps", type=int, default=0)
    options, upstream_args = parser.parse_known_args()
    schedule = DelaySchedule(options.i04_probability, options.i04_ramp_start_step, options.i04_ramp_steps)
    if (
        not 0 <= schedule.max_probability <= 1
        or min(schedule.ramp_start_step, schedule.ramp_steps) < 0
        or (schedule.ramp_start_step and not schedule.ramp_steps)
    ):
        parser.error("Invalid I04 delay schedule.")
    source = options.i04_warm_start
    reference = options.i04_reference_sha256
    if (source is None) != (reference is None):
        parser.error("The warm start requires a checkpoint and its reference SHA-256.")
    if source is not None:
        source = source.resolve(strict=True)
        if sha256(source) != reference:
            parser.error("The warm-start checkpoint differs from the verified reference.")

    sys.argv[1:] = upstream_args
    sys.path.insert(0, str(TRAIN.parent))
    upstream = runpy.run_path(str(TRAIN), run_name="i04_isaaclab_train")
    try:
        import gymnasium as gym
        from i04_delay_training import DelayTrainingEnv

        args = upstream["args_cli"]
        if args.task != TASK or args.distributed:
            raise ValueError("I04 delay training expects the single-GPU Franka Reach task.")
        task = gym.spec(TASK)
        task.entry_point = DelayTrainingEnv
        task.kwargs["delay_schedule"] = schedule
        main = upstream["main"]
        if source is not None:
            train_globals = main.__wrapped__.__globals__

            class WarmStartRunner(train_globals["OnPolicyRunner"]):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.load(str(source), load_optimizer=False, map_location=str(self.device))
                    self.current_learning_iteration = 0
                    print(WARM_START_PREFIX + json.dumps({
                        "checkpoint_sha256": reference,
                        "optimizer_restored": False,
                        "start_iteration": self.current_learning_iteration,
                    }), flush=True)

            train_globals["OnPolicyRunner"] = WarmStartRunner
        main()
    finally:
        upstream["simulation_app"].close()


if __name__ == "__main__":
    main()
