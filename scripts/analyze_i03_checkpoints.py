"""Align already-saved I03 checkpoint trajectories without running a simulator."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

from analyze_i03_pilot import JOINTS, read_trace, summarize_trace
from run_i03_pilot import sha256, write_json


def threshold_windows(rows, limit_m):
    within = [float(row["position_error_m"]) <= limit_m for row in rows]
    windows = []
    start = None
    for i, inside in enumerate([*within, False]):
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            windows.append({
                "entry_s": float(rows[start]["sim_time_s"]),
                "last_inside_s": float(rows[i - 1]["sim_time_s"]),
                "exit_s": float(rows[i]["sim_time_s"]) if i < len(rows) else None,
                "steps": i - start,
            })
            start = None
    return windows


def analyze_case(root, case_id, models):
    traces = []
    signatures = set()
    for model in models:
        folder = root / f"model-{model}" / "cases" / case_id
        summary = json.loads((folder / "summary.json").read_text())
        if summary["case"]["case_id"] != case_id:
            raise ValueError(f"Saved case ID differs from the requested case: {folder}")
        source = folder / "trajectory.csv"
        samples = read_trace(source, summary)
        dt = summary["control_dt_s"]
        info = summarize_trace(samples, dt, summary)
        limit = summary["position_limit_mm"]
        hold_steps = summary["hold_steps_required"]
        signatures.add((summary["case_sha256"], dt, len(samples), limit, hold_steps))
        with source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        windows = threshold_windows(rows, limit / 1000)
        longest = max((window["steps"] for window in windows), default=0)
        if longest != summary["longest_hold_steps"] or (longest >= hold_steps) != summary["reached"]:
            raise ValueError(f"Recomputed threshold results differ from the saved summary: {source}")
        targets = [[float(row[f"joint_target_rad_{j}"]) for j in JOINTS] for row in rows]
        velocities = [[float(row[f"joint_vel_rad_s_{j}"]) for j in JOINTS] for row in rows]
        if not all(math.isfinite(target) for row in targets for target in row):
            raise ValueError(f"Non-finite joint target: {source}")
        metrics = {
            "model": model,
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "trajectory": str(source.relative_to(root)),
            "trajectory_sha256": sha256(source),
            "closest_s": info["closest"]["time_s"],
            "closest_mm": info["closest"]["position_error_mm"],
            "threshold_entries": len(windows),
            "last_in_s": windows[-1]["last_inside_s"] if windows else None,
            "last_exit_s": windows[-1]["exit_s"] if windows else None,
            "longest_hold_steps": longest,
            "reached": summary["reached"],
            "held_at_end": bool(windows and windows[-1]["exit_s"] is None and windows[-1]["steps"] >= hold_steps),
            "final_1s_mm": info["final_1s_mean_position_error_mm"],
            "last_xyz_error_mm": info["last"]["signed_error_xyz_mm"],
            "final_1s_joint_rms_rad_s": info["final_1s_joint_velocity_rms_rad_s"],
            "threshold_windows": windows,
        }
        traces.append((metrics, samples, targets, velocities))
    if len(signatures) != 1:
        raise ValueError(f"Checkpoints differ in case configuration or time axis: {case_id}")
    (case_sha, dt, _, limit, hold_steps), = signatures
    result = {
        "case_id": case_id,
        "case_sha256": case_sha,
        "control_dt_s": dt,
        "position_limit_mm": limit,
        "hold_steps_required": hold_steps,
        "checkpoints": [trace[0] for trace in traces],
    }
    return result, traces


def plot_case(result, traces, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    dt = result["control_dt_s"]
    limit = result["position_limit_mm"]
    fig, axes = plt.subplots(4, len(traces), figsize=(4.5 * len(traces) + 1, 10),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    fig.suptitle(f"{result['case_id']} | I03 checkpoints")
    for column, (metrics, samples, targets, velocities) in enumerate(traces):
        error, xyz, target, velocity = axes[:, column]
        times = [sample.time_s for sample in samples]
        error.set_title(f"model_{metrics['model']}")
        error.plot(times, [sample.error_mm for sample in samples], color="#234780")
        error.axhline(limit, color="#666666", linestyle="--", linewidth=1.0, label=f"{limit:g} mm limit")
        error.scatter(metrics["closest_s"], metrics["closest_mm"], color="#234780", s=12, zorder=3)
        for i, label in enumerate("XYZ"):
            xyz.plot(times, [sample.signed_error_mm[i] for sample in samples], label=label)
        xyz.axhline(0, color="#666666", linewidth=0.8)
        for j, (cmd, speed) in enumerate(zip(zip(*targets, strict=True), zip(*velocities, strict=True), strict=True), 1):
            target.plot(times, cmd, label=f"J{j}", linewidth=0.9)
            velocity.plot(times, speed, linewidth=0.9)
        for axis in axes[:, column]:
            for window in metrics["threshold_windows"]:
                axis.axvspan(window["entry_s"] - dt / 2, window["last_inside_s"] + dt / 2,
                             color="#4b9f86", alpha=0.17, linewidth=0)
            if metrics["last_exit_s"] is not None:
                axis.axvline(metrics["last_exit_s"], color="#b65c18", linestyle=":", linewidth=1)
            axis.grid(alpha=0.18)
        velocity.set_xlabel("Simulation time (s)")
    for axis, label in zip(axes[:, 0], ("Position error (mm)", "Signed XYZ error (mm)",
                                        "Joint target (rad)", "Measured joint speed (rad/s)"), strict=True):
        axis.set_ylabel(label)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False, ncols=3)
    axes[2, 0].legend(frameon=False, ncols=4, fontsize=8)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Directory containing model-N/cases folders.")
    parser.add_argument("--cases", nargs="+", default=["dev-001", "dev-003"])
    parser.add_argument("--models", nargs="+", type=int, default=[300, 500, 599])
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    analyses = [analyze_case(root, case, args.models) for case in args.cases]
    output = Path(tempfile.mkdtemp(prefix="checkpoint-diagnostics-", dir=root))
    metrics = output / "timeline.json"
    write_json(metrics, {"source_run": str(root), "cases": [result for result, _ in analyses]})
    for result, traces in analyses:
        for checkpoint in result["checkpoints"]:
            summary = {key: checkpoint[key] for key in (
                "model", "closest_s", "closest_mm", "threshold_entries", "last_in_s", "last_exit_s",
                "longest_hold_steps", "held_at_end", "final_1s_mm", "last_xyz_error_mm", "final_1s_joint_rms_rad_s",
            )}
            print(json.dumps({"case_id": result["case_id"], **summary}, allow_nan=False), flush=True)
        try:
            plot_case(result, traces, output / f"{result['case_id']}-timeline.png")
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            print("Plot unavailable: Matplotlib is not installed.", flush=True)
    print(f"I03 checkpoint diagnostics: {metrics}", flush=True)


if __name__ == "__main__":
    main()
