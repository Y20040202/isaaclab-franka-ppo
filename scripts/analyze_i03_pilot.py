"""Compare the saved A/B development trajectories without starting a simulator."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from evaluate_i02 import POSITION_LIMIT_M

JOINTS = range(1, 8)
DEPARTURE_MARGIN_MM = 20.0


@dataclass(frozen=True)
class Sample:
    step: int
    time_s: float
    error_mm: float
    signed_error_mm: tuple[float, ...]
    action_delta: float
    velocity_rms_rad_s: float


def read_trace(path, evaluation):
    dt = evaluation["control_dt_s"]
    observed_target = evaluation["observed_target_base_xyz_wxyz"][:3]
    samples = []
    previous_action = None
    with path.open(newline="") as stream:
        for step, row in enumerate(csv.DictReader(stream), start=1):
            time_s = float(row["sim_time_s"])
            ee = [float(row[f"ee_{axis}_base_m"]) for axis in "xyz"]
            goal = [float(row[f"target_{axis}_base_m"]) for axis in "xyz"]
            action = [float(row[f"policy_action_{i}"]) for i in JOINTS]
            velocity = [float(row[f"joint_vel_rad_s_{i}"]) for i in JOINTS]
            error = math.dist(ee, goal)
            if (
                not all(map(math.isfinite, [time_s, *ee, *goal, *action, *velocity]))
                or int(row["step"]) != step
                or not math.isclose(time_s, step * dt, abs_tol=1e-9)
                or math.dist(goal, observed_target) > 1e-6
                or not math.isclose(error, float(row["position_error_m"]), abs_tol=1e-9)
            ):
                raise ValueError(f"Inconsistent trajectory at step {step}: {path}")
            samples.append(Sample(
                step, time_s, error * 1000,
                tuple(1000 * (measured - desired) for measured, desired in zip(ee, goal, strict=True)),
                math.nan if previous_action is None else math.dist(previous_action, action),
                math.sqrt(fmean(rate * rate for rate in velocity)),
            ))
            previous_action = action
    if len(samples) < 2 or len(samples) != evaluation["planned_steps"] or len(samples) != evaluation["recorded_steps"]:
        raise ValueError(f"Expected a complete evaluation trajectory: {path}")
    return samples


def summarize_trace(samples, dt, reported):
    closest_index = min(range(len(samples)), key=lambda i: samples[i].error_mm)
    closest = samples[closest_index]
    last = samples[-1]
    tail = samples[-math.ceil(1 / dt):]
    final_mean = fmean(sample.error_mm for sample in tail)
    action_mean = fmean(sample.action_delta for sample in samples[1:])
    checks = (
        ("min_position_error_mm", closest.error_mm),
        ("final_1s_mean_position_error_mm", final_mean),
        ("mean_policy_action_delta_l2", action_mean),
    )
    for name, recomputed in checks:
        if not math.isclose(recomputed, reported[name], abs_tol=1e-6):
            raise ValueError(f"Recomputed {name} differs from the saved pilot summary.")

    # Find the final crossing of the diagnostic margin, with no return during the observed window.
    departure_threshold = closest.error_mm + DEPARTURE_MARGIN_MM
    last_near_index = max(
        i for i, sample in enumerate(samples)
        if sample.error_mm <= departure_threshold
        or math.isclose(sample.error_mm, departure_threshold, rel_tol=0, abs_tol=1e-9)
    )
    departure = None
    if last_near_index + 1 < len(samples):
        first_away = samples[last_near_index + 1]
        peak = max(samples[closest_index + 1:last_near_index + 2], key=lambda s: s.action_delta)
        departure = {
            "step": first_away.step, "time_s": first_away.time_s,
            "position_error_mm": first_away.error_mm, "signed_error_xyz_mm": first_away.signed_error_mm,
            "largest_action_delta_since_closest": {"time_s": peak.time_s, "l2": peak.action_delta},
        }
    return {
        "reached": reported["reached"],
        "closest": {
            "step": closest.step, "time_s": closest.time_s, "position_error_mm": closest.error_mm,
            "signed_error_xyz_mm": closest.signed_error_mm,
        },
        "last": {
            "step": last.step, "time_s": last.time_s, "position_error_mm": last.error_mm,
            "signed_error_xyz_mm": last.signed_error_mm,
        },
        "final_1s_mean_position_error_mm": final_mean,
        "mean_policy_action_delta_l2": action_mean,
        "final_1s_joint_velocity_rms_rad_s": math.sqrt(fmean(s.velocity_rms_rad_s ** 2 for s in tail)),
        "departure_threshold_mm": departure_threshold,
        "sustained_departure": departure,
    }


def make_figure(traces, analysis, destination):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True, layout="constrained")
    figure.suptitle(
        f"Franka Reach  |  {analysis['case_id']}  |  {analysis['max_iterations']} iterations",
        fontsize=14,
    )
    for group, color in (("A", "#2563eb"), ("B", "#b65c18")):
        samples = traces[group]
        times = [sample.time_s for sample in samples]
        data = analysis["groups"][group]
        axes[0].plot(times, [sample.error_mm for sample in samples], color=color, label=f"{group} (w={data['action_rate_weight']:g})")
        axes[0].scatter(data["closest"]["time_s"], data["closest"]["position_error_mm"], color=color, s=16, zorder=3)
        axes[1].plot(times, [sample.action_delta for sample in samples], color=color)
        axes[2].plot(times, [sample.velocity_rms_rad_s for sample in samples], color=color)
    axes[0].axhline(1000 * POSITION_LIMIT_M, color="#667085", linestyle="--", linewidth=1, label="20 mm position limit")
    axes[0].legend(loc="best", frameon=False, ncols=3)
    axes[0].set_ylabel("Position error (mm)")
    axes[1].set_ylabel("Action step change (L2)")
    axes[2].set_ylabel("Joint speed RMS (rad/s)")

    b = traces["B"]
    times = [sample.time_s for sample in b]
    for index, (label, color) in enumerate(zip("XYZ", ("#683f9b", "#358264", "#b65c18"), strict=True)):
        axes[3].plot(times, [sample.signed_error_mm[index] for sample in b], label=label, color=color)
    axes[3].axhline(0, color="#98a2b3", linewidth=1)
    axes[3].legend(loc="best", frameon=False, ncols=3)
    axes[3].set_ylabel("B position residual (mm)")
    axes[3].set_xlabel("Simulation time (s)")
    departure = analysis["groups"]["B"]["sustained_departure"]
    if departure is not None:
        for axis in axes:
            axis.axvline(departure["time_s"], color="#b65c18", alpha=0.4, linestyle=":")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def analyze(run):
    pilot = json.loads((run / "summary.json").read_text())
    iterations = pilot.get("max_iterations")
    if iterations is None:
        iterations = json.loads((run / "i03-pilot.json").read_text())["max_iterations"]
    traces = {}
    analysis = {
        "case_id": pilot["case_id"], "seed": pilot["seed"],
        "max_iterations": iterations,
        "departure_margin_above_closest_mm": DEPARTURE_MARGIN_MM,
        "groups": {},
    }
    case_hashes = set()
    for group in ("A", "B"):
        folder = run / group / "evaluation"
        evaluation = json.loads((folder / "summary.json").read_text())
        if evaluation["case"]["case_id"] != pilot["case_id"]:
            raise ValueError(f"Evaluation case differs from the pilot summary: {folder}")
        case_hashes.add(evaluation["case_sha256"])
        path = folder / "trajectory.csv"
        samples = read_trace(path, evaluation)
        traces[group] = samples
        with path.open("rb") as stream:
            trace_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        analysis["groups"][group] = {
            "action_rate_weight": pilot["groups"][group]["action_rate_weight"],
            "checkpoint_sha256": evaluation["checkpoint_sha256"],
            "trajectory_sha256": trace_sha256,
            **summarize_trace(samples, evaluation["control_dt_s"], pilot["groups"][group]),
        }
    if len(case_hashes) != 1 or [s.time_s for s in traces["A"]] != [s.time_s for s in traces["B"]]:
        raise ValueError("A and B must share the same fixed case and control time axis.")
    return traces, analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing an I03 pilot summary and trajectories.")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    traces, analysis = analyze(run)
    output = run / "analysis"
    output.mkdir(exist_ok=True)
    metrics = output / "trajectory-analysis.json"
    metrics.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    print(json.dumps(analysis, indent=2, allow_nan=False))
    print(f"I03 trajectory analysis: {metrics}", flush=True)
    figure = output / "trajectory-comparison.png"
    try:
        make_figure(traces, analysis, figure)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("Plot unavailable: Matplotlib is required to encode the figure.")
    else:
        print(f"I03 trajectory plot: {figure}", flush=True)


if __name__ == "__main__":
    main()
