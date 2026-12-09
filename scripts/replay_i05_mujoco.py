"""Display a recorded Franka Reach episode in the MuJoCo viewer."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from run_i05_mujoco_fk import ISAAC_JOINTS, MODEL_SHA256, MUJOCO_JOINTS, ROOT, file_sha

DEFAULT_MENAGERIE = ROOT / "external/mujoco_menagerie"


def read_episode(folder):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if summary["joint_names"] != list(ISAAC_JOINTS) or len(rows) != summary["recorded_steps"] or not rows:
        raise ValueError(f"Unexpected joint order or trajectory length in {folder}")
    angles = np.array([[float(row[f"joint_pos_rad_{i}"]) for i in range(1, 8)] for row in rows])
    poses = np.vstack((summary["initial_joint_pos_rad"], angles))
    seconds = np.array([0.0, *(float(row["sim_time_s"]) for row in rows)])
    target = np.asarray(summary["observed_target_base_xyz_wxyz"][:3])
    if not all(np.isfinite(arr).all() for arr in (poses, seconds, target)) or np.any(np.diff(seconds) <= 0):
        raise ValueError(f"Invalid joint angles, timestamps, or target in {folder}")
    return summary, poses, seconds, target


def play(model, data, poses, seconds, target, *, speed, once):
    qpos_addresses = [model.joint(joint).qposadr.item() for joint in MUJOCO_JOINTS]
    base = model.body("link0").id
    data.qpos[qpos_addresses] = poses[0]
    mujoco.mj_forward(model, data)
    target_world = data.xpos[base] + data.xmat[base].reshape(3, 3) @ target
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.35, 0.0, 0.40]
            viewer.cam.distance = 1.7
            viewer.cam.azimuth = 120.0
            viewer.cam.elevation = -25.0
            scene = viewer.user_scn
            mujoco.mjv_initGeom(scene.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.015),
                               target_world, np.eye(3).ravel(), np.array([0.20, 0.94, 0.35, 0.88], dtype=np.float32))
            scene.ngeom = 1
        start = time.perf_counter()
        last_frame = None
        duration = seconds[-1]
        while viewer.is_running():
            elapsed = (time.perf_counter() - start) * speed
            # Leave the final pose visible between loops, or until the window is closed with --once.
            playback_s = min(elapsed if once else elapsed % (duration + 0.7), duration)
            frame = int(np.searchsorted(seconds, playback_s, side="right") - 1)
            if frame != last_frame:
                with viewer.lock():
                    data.qpos[qpos_addresses] = poses[frame]
                    data.time = seconds[frame]
                    mujoco.mj_forward(model, data)
                last_frame = frame
            viewer.sync()
            time.sleep(0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="An I05 cases/ema-* directory with a saved trajectory.")
    parser.add_argument("--menagerie", type=Path, default=DEFAULT_MENAGERIE, help="Path to the Menagerie checkout.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback rate relative to the recorded simulation.")
    parser.add_argument("--once", action="store_true", help="Hold the last frame instead of looping.")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0.0:
        parser.error("--speed must be positive and finite.")

    summary, poses, seconds, target = read_episode(args.case)
    scene_dir = args.menagerie / "franka_emika_panda"
    panda = scene_dir / "panda.xml"
    if not panda.is_file() or file_sha(panda) != MODEL_SHA256:
        parser.error("Expected the pinned Menagerie Panda checkout documented in the implementation plan.")
    model = mujoco.MjModel.from_xml_path(str(scene_dir / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    print(
        f"MuJoCo replay {args.case.name}: {summary['delay_steps']} delay steps, "
        f"{len(poses) - 1} control samples, {args.speed:g}x speed. The green sphere is the goal.",
        flush=True,
    )
    try:
        play(model, data, poses, seconds, target, speed=args.speed, once=args.once)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
