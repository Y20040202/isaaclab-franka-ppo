"""Align already-saved I03 checkpoint trajectories without running a simulator."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from statistics import fmean, pstdev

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


def analyze_case(root, case_id, models, suites=None):
    if suites is None:
        sources = [(model, root / f"model-{model}", None) for model in models]
    else:
        sources = suites
    traces = []
    signatures = set()
    for model, directory, checkpoint_sha in sources:
        folder = directory / "cases" / case_id
        summary = json.loads((folder / "summary.json").read_text())
        if summary["case"]["case_id"] != case_id:
            raise ValueError(f"Saved case ID differs from the requested case: {folder}")
        if checkpoint_sha is not None and summary["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError(f"Case checkpoint differs from the saved suite: {folder}")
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
        angles = [math.degrees(float(row["orientation_error_rad"])) for row in rows] if suites is not None else []
        if not all(math.isfinite(target) for row in targets for target in row) or not all(map(math.isfinite, angles)):
            raise ValueError(f"Non-finite joint target or orientation error: {source}")
        metrics = {
            "model": model,
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "trajectory": str(source.relative_to(root) if suites is None else source),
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
        if angles:
            first_hold = next((window for window in windows if window["steps"] >= hold_steps), None)
            tail_steps = math.ceil(1 / dt)
            tail = samples[-tail_steps:]
            metrics.update(
                action_smoothing_alpha=summary.get("action_smoothing_alpha", 1.0),
                first_hold_completed_s=summary["time_to_reach_s"],
                first_hold_exit_s=first_hold["exit_s"] if first_hold else None,
                orientation_at_closest_deg=angles[info["closest"]["step"] - 1],
                final_1s_orientation_deg=fmean(angles[-tail_steps:]),
                final_1s_threshold_entries=sum(window["entry_s"] >= tail[0].time_s for window in windows),
                final_1s_inside_fraction=fmean(sample.error_mm <= limit for sample in tail),
                final_1s_error_sd_mm=pstdev(sample.error_mm for sample in tail),
            )
            if "applied_action_1" in rows[0]:
                applied = [[float(row[f"applied_action_{joint}"]) for joint in JOINTS] for row in rows[-tail_steps:]]
                if len(applied) >= 2:
                    metrics["final_1s_applied_action_delta_l2"] = fmean(
                        math.dist(before, after) for before, after in zip(applied, applied[1:])
                    )
        traces.append((metrics, samples, targets, velocities, angles))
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
    include_orientation = bool(traces[0][-1])
    fig, axes = plt.subplots(4 + include_orientation, len(traces), figsize=(4.5 * len(traces) + 1, 10),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    fig.suptitle(f"{result['case_id']} | Rollout comparison")
    for column, (metrics, samples, targets, velocities, angles) in enumerate(traces):
        error, xyz, target, velocity = axes[:4, column]
        times = [sample.time_s for sample in samples]
        model = metrics["model"]
        error.set_title(model if include_orientation else f"model_{model}")
        error.plot(times, [sample.error_mm for sample in samples], color="#234780")
        error.axhline(limit, color="#666666", linestyle="--", linewidth=1.0, label=f"{limit:g} mm limit")
        error.scatter(metrics["closest_s"], metrics["closest_mm"], color="#234780", s=12, zorder=3)
        for i, label in enumerate("XYZ"):
            xyz.plot(times, [sample.signed_error_mm[i] for sample in samples], label=label)
        xyz.axhline(0, color="#666666", linewidth=0.8)
        for j, (cmd, speed) in enumerate(zip(zip(*targets, strict=True), zip(*velocities, strict=True), strict=True), 1):
            target.plot(times, cmd, label=f"J{j}", linewidth=0.9)
            velocity.plot(times, speed, linewidth=0.9)
        if include_orientation:
            axes[-1, column].plot(times, angles, color="#724482")
        for axis in axes[:, column]:
            for window in metrics["threshold_windows"]:
                axis.axvspan(window["entry_s"] - dt / 2, window["last_inside_s"] + dt / 2,
                             color="#4b9f86", alpha=0.17, linewidth=0)
            if metrics["last_exit_s"] is not None:
                axis.axvline(metrics["last_exit_s"], color="#b65c18", linestyle=":", linewidth=1)
            axis.grid(alpha=0.18)
        axes[-1, column].set_xlabel("Simulation time (s)")
    for axis, label in zip(axes[:4, 0], ("Position error (mm)", "Signed XYZ error (mm)",
                                        "Joint target (rad)", "Measured joint speed (rad/s)"), strict=True):
        axis.set_ylabel(label)
    if include_orientation:
        axes[-1, 0].set_ylabel("Orientation error (deg)")
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False, ncols=3)
    axes[2, 0].legend(frameon=False, ncols=4, fontsize=8)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Directory containing model-N/cases folders.")
    mode.add_argument("--compare-suites", nargs="+", type=Path, metavar="SUITE",
                      help="At least two completed suite directories containing summary.json and cases.")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--models", nargs="+", type=int)
    args = parser.parse_args()
    suites = None
    if args.compare_suites:
        if len(args.compare_suites) < 2 or not args.cases or args.models:
            parser.error("--compare-suites requires at least two suites and --cases, with no --models.")
        folders = [path.resolve(strict=True) for path in args.compare_suites]
        summaries = [json.loads((path / "summary.json").read_text()) for path in folders]
        if len({summary["suite_sha256"] for summary in summaries}) != 1:
            raise ValueError("Saved suite hashes differ.")
        delays = [summary.get("delay_steps", 0) for summary in summaries]
        same_policy = len({summary["checkpoint_sha256"] for summary in summaries}) == 1
        if same_policy and len(set(delays)) == len(delays):
            labels = [f"delay-{delay}" for delay in delays]
        elif len(folders) == 2:
            labels = ["baseline", "candidate"]
        else:
            labels = ["baseline", *(f"candidate-{idx}" for idx in range(1, len(folders)))]
        suites = [
            (label, directory, summary["checkpoint_sha256"])
            for label, directory, summary in zip(labels, folders, summaries, strict=True)
        ]
        root = folders[-1]
    else:
        root = args.run.resolve(strict=True)
    analyses = [analyze_case(root, case, args.models or [300, 500, 599], suites)
                for case in (args.cases or ["dev-001", "dev-003"])]
    output = Path(tempfile.mkdtemp(prefix="checkpoint-diagnostics-", dir=root))
    metrics = output / "timeline.json"
    write_json(metrics, {"source_run": str(root), "cases": [result for result, _ in analyses]})
    for result, traces in analyses:
        for checkpoint in result["checkpoints"]:
            summary = {key: checkpoint[key] for key in (
                "model", "closest_s", "closest_mm", "threshold_entries", "last_in_s", "last_exit_s",
                "longest_hold_steps", "held_at_end", "final_1s_mm", "last_xyz_error_mm", "final_1s_joint_rms_rad_s",
            )}
            if suites is not None:
                summary.update({key: checkpoint[key] for key in (
                    "first_hold_completed_s", "first_hold_exit_s", "orientation_at_closest_deg", "final_1s_orientation_deg",
                    "action_smoothing_alpha", "final_1s_threshold_entries", "final_1s_inside_fraction", "final_1s_error_sd_mm",
                )})
                if "final_1s_applied_action_delta_l2" in checkpoint:
                    summary["final_1s_applied_action_delta_l2"] = checkpoint["final_1s_applied_action_delta_l2"]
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
