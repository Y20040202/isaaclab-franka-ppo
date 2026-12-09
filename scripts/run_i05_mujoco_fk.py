"""Compare PhysX and MuJoCo Panda hand frames at identical recorded joint angles."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/i05/onnx-v1-benchmark.json"
MENAGERIE_REVISION = "526cc497b73413ecd990200b926be9357c6e6b26"
MODEL_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    f"{MENAGERIE_REVISION}/franka_emika_panda/panda.xml"
)
MODEL_SHA256 = "c047a49f3c770ff2393e2a74f7e0fbd9d99080a305407254f8ff53ac053cde3b"
ISAAC_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
MUJOCO_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
POSITION_LIMIT_MM = 1.0
ORIENTATION_LIMIT_DEG = 1.0


class PandaFK:
    def __init__(self, xml):
        if hashlib.sha256(xml).hexdigest() != MODEL_SHA256:
            raise ValueError("Panda MJCF does not match the pinned Menagerie source.")
        root = ElementTree.fromstring(xml)
        # Strip mesh-dependent geometry. FK uses the original body poses and joint axes.
        root.remove(root.find("asset"))
        for parent in list(root.iter()):
            for geom in parent.findall("geom"):
                parent.remove(geom)
        self.model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("link0").id
        self.hand = self.model.body("hand").id
        self.addresses = [self.model.joint(name).qposadr.item() for name in MUJOCO_JOINTS]

    def pose(self, angles):
        self.data.qpos[self.addresses] = angles
        mujoco.mj_kinematics(self.model, self.data)
        rotation = self.data.xmat[self.base].reshape(3, 3).T
        position = rotation @ (self.data.xpos[self.hand] - self.data.xpos[self.base])
        quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quaternion, (rotation @ self.data.xmat[self.hand].reshape(3, 3)).ravel())
        return position, quaternion


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def angle_deg(isaac, mujoco_quat):
    isaac = isaac / np.linalg.norm(isaac)
    mujoco_quat = mujoco_quat / np.linalg.norm(mujoco_quat)
    if isaac @ mujoco_quat < 0:
        mujoco_quat = -mujoco_quat
    return float(np.degrees(4 * np.arctan2(np.linalg.norm(isaac - mujoco_quat),
                                          np.linalg.norm(isaac + mujoco_quat))))


def read_trace(run, item, manifest, absolute_q):
    cid, first, last = item["case_id"], item["start"], item["stop"]
    if re.fullmatch(r"ema-\d{3}", cid) is None or not 0 <= first < last <= len(absolute_q):
        raise ValueError(f"Invalid episode in the ONNX manifest: {item}")
    case = run / "cases" / cid
    summary = json.loads((case / "summary.json").read_text())
    expected = {
        "checkpoint_sha256": manifest["checkpoint_sha256"], "joint_names": list(ISAAC_JOINTS),
        "delay_steps": item["delay_steps"], "control_dt_s": manifest["control_dt_s"],
        "recorded_steps": last - first, "planned_steps": last - first,
    }
    if any(summary[key] != value for key, value in expected.items()) or summary["case"]["case_id"] != cid:
        raise ValueError(f"Sim trajectory provenance differs from the bundle: {case}")
    trace = case / "trajectory.csv"
    with trace.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != last - first or [int(row["step"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Trajectory steps are incomplete or out of order: {trace}")
    joint_pos = np.asarray([[float(row[f"joint_pos_rad_{i}"]) for i in range(1, 8)] for row in rows])
    poses = np.asarray([[float(row[f"ee_{axis}_base_m"]) for axis in "xyz"]
                        + [float(row[f"ee_q{axis}_base"]) for axis in "wxyz"] for row in rows])
    # Row t is logged after the simulation step. Actor observation t+1 provides an independent position check.
    if (
        not np.isfinite(poses).all()
        or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5, rtol=0)
        or not np.allclose(summary["initial_joint_pos_rad"], absolute_q[first], rtol=0, atol=1e-6)
        or not np.allclose(joint_pos[:-1], absolute_q[first + 1:last], rtol=0, atol=1e-6)
    ):
        raise ValueError(f"Pose or recorded joint angles differ from the corresponding ONNX episode: {trace}")
    return joint_pos[:-1], poses[:-1], file_sha(trace)


def pose_deltas(kinematics, run, manifest, absolute_q):
    result = []
    references = {}
    for episode in manifest["episodes"]:
        cid = episode["case_id"]
        joints, poses, references[cid] = read_trace(run, episode, manifest, absolute_q)
        for step, (q, pose) in enumerate(zip(joints, poses, strict=True), start=1):
            position, quat = kinematics.pose(q)
            delta = 1000 * (position - pose[:3])
            result.append({
                "case_id": cid, "delay_steps": episode["delay_steps"], "step": step,
                "position_error_mm": float(np.linalg.norm(delta)),
                "orientation_error_deg": angle_deg(pose[3:], quat),
                "delta_x_mm": delta[0], "delta_y_mm": delta[1], "delta_z_mm": delta[2],
            })
    return result, references


def metrics(rows, key, limit):
    peak = max(rows, key=lambda row: row[key])
    values = np.asarray([row[key] for row in rows])
    return {
        "mean": float(values.mean()), "p95": float(np.percentile(values, 95)),
        "max": peak[key], "outside_tolerance": int(np.count_nonzero(values > limit)),
        "worst_case": peak["case_id"], "worst_step": peak["step"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Full I05 capture directory containing bundle/ and cases/.")
    parser.add_argument("--model-xml", type=Path, help="Use a local copy of the pinned Panda MJCF.")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    bundle = run / "bundle"
    archive = json.loads(ARCHIVE.read_text())
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        manifest["smoke"] or manifest["samples"] != archive["samples"]
        or manifest["checkpoint_sha256"] != archive["checkpoint_sha256"]
        or manifest["episodes"] != archive["episodes"]
        or file_sha(bundle / "policy.onnx") != archive["model_sha256"]
        or file_sha(bundle / "samples.npz") != manifest["sha256"]["samples.npz"]
    ):
        raise ValueError("Expected the verified full I05 bundle and its original trajectories.")
    offset, end = next(term["columns"] for term in manifest["observation_terms"] if term["name"] == "joint_pos")
    order = manifest["observation_joint_order"]
    columns = [order.index(joint) for joint in ISAAC_JOINTS]
    with np.load(bundle / "samples.npz", allow_pickle=False) as saved:
        relative_q = saved["obs"][:, offset:end][:, columns]
    default_q = np.asarray(manifest["observation_default_joint_pos_rad"])[columns]

    if args.model_xml is None:
        with urlopen(MODEL_URL, timeout=20) as stream:
            xml = stream.read()
    else:
        xml = args.model_xml.read_bytes()
    rows, trace_hashes = pose_deltas(PandaFK(xml), run, manifest, relative_q + default_q)
    position = metrics(rows, "position_error_mm", POSITION_LIMIT_MM)
    orientation = metrics(rows, "orientation_error_deg", ORIENTATION_LIMIT_DEG)
    passed = position["outside_tolerance"] == orientation["outside_tolerance"] == 0
    output = Path(tempfile.mkdtemp(prefix="mujoco-fk-", dir=run))
    with (output / "fk-pairs.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    report = {
        "passed": passed, "pairs": len(rows), "pairs_by_delay": {
            str(delay): sum(row["delay_steps"] == delay for row in rows) for delay in (0, 2)
        },
        "isaaclab_revision": manifest["isaaclab_revision"], "isaac_body": "panda_hand", "isaac_frame": "robot_base",
        "mujoco": mujoco.__version__, "menagerie_revision": MENAGERIE_REVISION, "mjcf_sha256": MODEL_SHA256,
        "mujoco_body": "hand", "mujoco_base": "link0", "geometry": "kinematics without meshes or collisions",
        "position_tolerance_mm": POSITION_LIMIT_MM, "orientation_tolerance_deg": ORIENTATION_LIMIT_DEG,
        "position_error_mm": position, "orientation_error_deg": orientation, "trace_sha256": trace_hashes,
    }
    (output / "fk-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    print(f"I05 MuJoCo FK report: {output / 'fk-report.json'}", flush=True)
    if not passed:
        raise SystemExit("Cross-engine hand frame errors exceed the FK gate.")


if __name__ == "__main__":
    main()
