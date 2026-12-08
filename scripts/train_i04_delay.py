"""Launch the pinned Isaac Lab trainer with the I04 delay environment."""

import runpy
import sys
from pathlib import Path

from run_i03_pilot import TRAIN

DELAY_PROBABILITY = 0.5
AUDIT_PREFIX = "I04 training delay: "
TASK = "Isaac-Reach-Franka-v0"


def main():
    sys.path.insert(0, str(Path(TRAIN).parent))
    upstream = runpy.run_path(str(TRAIN), run_name="i04_isaaclab_train")
    try:
        import gymnasium as gym
        from i04_delay_training import DelayTrainingEnv

        args = upstream["args_cli"]
        if args.task != TASK or args.distributed:
            raise ValueError("I04 delay training expects the single-GPU Franka Reach task.")
        gym.spec(TASK).entry_point = DelayTrainingEnv
        upstream["main"]()
    finally:
        upstream["simulation_app"].close()


if __name__ == "__main__":
    main()
