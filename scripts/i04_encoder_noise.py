"""Reproducible Gaussian perturbations for the observed arm joint positions."""

import hashlib
import random

JOINT_POSITION_TERM = "joint_pos"
ENCODER_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))
ENCODER_NOISE_FIELDS = tuple(f"encoder_noise_rad_{index}" for index in range(1, 8))
ENCODER_NOISE_SEQUENCE = "i04-encoder-v1"


def standard_encoder_noise(case_id, steps):
    """Use one standard-normal stream per case, shared by both noise levels."""
    digest = hashlib.sha256(f"{ENCODER_NOISE_SEQUENCE}:{case_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    return [[rng.gauss(0, 1) for _ in ENCODER_JOINTS] for _ in range(steps)]


def encoder_observation_columns(term_names, term_dims, robot_joint_names):
    """Resolve the arm columns from the ordered, concatenated policy layout."""
    if JOINT_POSITION_TERM not in term_names or any(len(shape) != 1 for shape in term_dims):
        raise ValueError("Expected flat policy terms containing a joint position term.")
    widths = dict(zip(term_names, (shape[0] for shape in term_dims), strict=True))
    if widths[JOINT_POSITION_TERM] != len(robot_joint_names):
        raise ValueError("The joint position term does not contain the robot joints in asset order.")
    offset = sum(widths[name] for name in term_names[:term_names.index(JOINT_POSITION_TERM)])
    return [offset + robot_joint_names.index(joint) for joint in ENCODER_JOINTS]


def perturb_encoder_observation(obs, columns, noise):
    # VecEnv buffers are owned by the simulator. Clone only the policy group.
    modified = obs.clone(recurse=False)
    policy = obs["policy"].clone()
    policy[:, columns] += noise
    modified["policy"] = policy
    return modified
