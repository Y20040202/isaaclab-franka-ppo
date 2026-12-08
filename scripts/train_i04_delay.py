"""Launch the pinned Isaac Lab trainer with the I04 delay environment."""

import argparse
import json
import math
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path

from run_i03_pilot import TRAIN, sha256

DELAY_PROBABILITY = 0.5
AUDIT_PREFIX = "I04 training delay: "
PHASE_PREFIX = "I04 training phase: "
WARM_START_PREFIX = "I04 model warm start: "
TASK = "Isaac-Reach-Franka-v0"


@dataclass(frozen=True)
class DelaySchedule:
    initial_probability: float = DELAY_PROBABILITY
    switch_step: int | None = None
    second_probability: float | None = None

    def probability(self, control_step):
        if self.switch_step is not None and control_step >= self.switch_step:
            return self.second_probability
        return self.initial_probability


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--i04-warm-start", type=Path)
    parser.add_argument("--i04-reference-sha256")
    parser.add_argument("--i04-probability", type=float, default=DELAY_PROBABILITY)
    parser.add_argument("--i04-switch-step", type=int)
    parser.add_argument("--i04-second-probability", type=float)
    options, upstream_args = parser.parse_known_args()
    schedule = DelaySchedule(options.i04_probability, options.i04_switch_step, options.i04_second_probability)
    if (
        not 0 <= schedule.initial_probability <= 1
        or (schedule.switch_step is None) != (schedule.second_probability is None)
        or (schedule.switch_step is not None and (
            schedule.switch_step < 1 or not 0 <= schedule.second_probability <= 1
        ))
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
                    self.load(str(source), load_optimizer=True, map_location=str(self.device))
                    source_iteration = self.current_learning_iteration
                    optimizer = self.alg.optimizer
                    rates = {float(group["lr"]) for group in optimizer.param_groups}
                    if (
                        source_iteration != 599 or not optimizer.state or len(rates) != 1
                        or self.alg.schedule != "adaptive"
                    ):
                        raise ValueError("Expected the iteration-599 PPO model and its adaptive Adam state.")
                    rate = rates.pop()
                    if not math.isfinite(rate) or rate <= 0:
                        raise ValueError("The restored optimizer learning rate is invalid.")
                    # PPO updates this scalar before copying its adaptive rate to Adam.
                    self.alg.learning_rate = rate
                    std = getattr(self.alg.policy, "std", None)
                    if std is None:
                        std = self.alg.policy.log_std.exp()
                    if not bool(std.isfinite().all() & (std > 0).all()):
                        raise ValueError("The restored policy exploration standard deviation is invalid.")
                    self.current_learning_iteration = 0
                    print(WARM_START_PREFIX + json.dumps({
                        "checkpoint_sha256": reference,
                        "optimizer_restored": True,
                        "optimizer_parameter_states": len(optimizer.state),
                        "source_iteration": source_iteration,
                        "start_iteration": self.current_learning_iteration,
                        "learning_rate": self.alg.learning_rate,
                        "learning_rate_schedule": self.alg.schedule,
                        "exploration_std": std.detach().cpu().tolist(),
                    }, allow_nan=False), flush=True)

            train_globals["OnPolicyRunner"] = WarmStartRunner
        main()
    finally:
        upstream["simulation_app"].close()


if __name__ == "__main__":
    main()
