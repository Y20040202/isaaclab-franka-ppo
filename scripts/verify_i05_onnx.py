"""Validate and benchmark the exported Franka actor with NumPy and ONNX Runtime."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from collections import deque
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

TOLERANCE = 1e-4
WARMUP = 100
TIMED_CALLS = 10_000
ARRAYS = ("obs", "actions", "ema_actions", "applied_actions", "joint_targets_rad")


class CommandPipeline:
    """Replay the evaluated action chain for one episode in action-joint order."""

    def __init__(self, manifest, delay_steps, hold):
        self.alpha = np.float32(manifest["action_ema_alpha"])
        self.scale = np.asarray(manifest["action_scale"], dtype=np.float32)
        self.offset = np.asarray(manifest["action_offset_rad"], dtype=np.float32)
        self.clip = manifest["wrapper_clip"]
        self.pending = deque([hold] * delay_steps)
        self.previous = None

    def step(self, raw):
        filtered = raw if self.previous is None else self.previous + self.alpha * (raw - self.previous)
        self.previous = filtered
        applied = filtered
        if self.pending:
            self.pending.append(filtered)
            applied = self.pending.popleft()
        if self.clip is not None:
            applied = np.clip(applied, -self.clip, self.clip)
        return filtered, applied, applied * self.scale + self.offset


def make_session(graph, manifest):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    for actual, expected in ((session.get_inputs(), manifest["input"]),
                             (session.get_outputs(), manifest["output"])):
        if len(actual) != 1 or (actual[0].name, actual[0].shape, actual[0].type) != (
            expected["name"], expected["shape"], "tensor(float)",
        ):
            raise ValueError("ONNX graph does not match the fixed batch-1 input/output contract.")
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Expected the standalone CPU execution provider.")
    return session


def evaluate(infer, manifest, data):
    n = manifest["samples"]
    width = manifest["input"]["shape"][1]
    actions = manifest["output"]["shape"][1]
    episodes = manifest["episodes"]
    for key, shape in {**{name: (n, actions) for name in ARRAYS}, "obs": (n, width),
                       "initial_hold_action": (len(episodes), actions)}.items():
        if data[key].shape != shape or data[key].dtype != np.float32 or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid reference array: {key}")
    if not manifest["smoke"] and (n < 1000 or all(item["reached"] for item in episodes)):
        raise ValueError("The full bundle requires at least 1,000 observations including failed episodes.")
    estimates = {key: np.empty_like(data[key]) for key in ARRAYS[1:]}
    end = 0
    for i, episode in enumerate(episodes):
        if end != episode["start"] or not end < episode["stop"] <= n:
            raise ValueError("Reference observations are not ordered by complete episode.")
        pipeline = CommandPipeline(manifest, episode["delay_steps"], data["initial_hold_action"][i])
        for index in range(end, episode["stop"]):
            raw = infer(data["obs"][index:index + 1])[0]
            candidates = (raw, *pipeline.step(raw))
            for name, candidate in zip(ARRAYS[1:], candidates, strict=True):
                estimates[name][index] = candidate
        end = episode["stop"]
    if end != n:
        raise ValueError("Episode boundaries do not cover all reference observations.")
    comparisons = {}
    for name, estimate in estimates.items():
        error = np.abs(estimate - data[name])
        if not np.isfinite(error).all():
            raise ValueError(f"Non-finite output during comparison: {name}")
        comparisons[name] = {
            "max_abs_error": float(error.max()),
            "p95_absolute_component_error": float(np.percentile(error, 95)),
            "p99_absolute_component_error": float(np.percentile(error, 99)),
            "samples_outside_tolerance": int(np.count_nonzero(np.any(error > TOLERANCE, axis=1))),
        }
    return comparisons


def benchmark(infer, manifest, data, timed_calls):
    # Inputs are in-memory observation terms. Sensor and simulator time is external to this benchmark.
    obs = data["obs"]
    term_slices = [slice(*term["columns"]) for term in manifest["observation_terms"]]
    terms = [tuple(row[s] for s in term_slices) for row in obs]
    pipeline = CommandPipeline(manifest, 0, data["initial_hold_action"][0])

    def raw(i):
        return infer(obs[i:i + 1])

    def command(i):
        return pipeline.step(infer(np.concatenate(terms[i])[None, :])[0])

    results = {}
    for key, call in (("model", raw), ("observation_terms_to_joint_target_delay_0", command)):
        for i in range(WARMUP):
            call(i % len(obs))
        elapsed = []
        for i in range(timed_calls):
            index = i % len(obs)
            start = perf_counter_ns()
            call(index)
            elapsed.append(perf_counter_ns() - start)
        ms = np.asarray(elapsed) / 1e6
        results[key] = {
            **{f"p{p}_ms": float(np.percentile(ms, p)) for p in (50, 95, 99)},
            "max_ms": float(ms.max()),
            "over_control_period": int(np.count_nonzero(ms > 1e3 * manifest["control_dt_s"])),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("Unknown I05 bundle version.")
    for name in ("policy.onnx", "samples.npz", "verify_i05_onnx.py"):
        with (bundle / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Bundle file differs from its manifest: {name}")
    session = make_session(bundle / "policy.onnx", manifest)
    inp, out = manifest["input"]["name"], manifest["output"]["name"]

    def infer(value):
        return session.run([out], {inp: value})[0]

    with np.load(bundle / "samples.npz", allow_pickle=False) as saved:
        data = {key: saved[key] for key in (*ARRAYS, "initial_hold_action")}
    errors = evaluate(infer, manifest, data)
    passed = all(result["max_abs_error"] <= TOLERANCE for result in errors.values())
    cpu_info = Path("/proc/cpuinfo")
    model = platform.processor()
    if cpu_info.is_file():
        names = [line.partition(":")[2].strip() for line in cpu_info.read_text().splitlines()
                 if line.startswith("model name")]
        if names:
            model = names[0]
    result = {
        "passed": passed, "smoke": manifest["smoke"], "samples": manifest["samples"],
        "episodes": manifest["episodes"], "model_sha256": manifest["sha256"]["policy.onnx"],
        "checkpoint_sha256": manifest["checkpoint_sha256"], "max_absolute_error_tolerance": TOLERANCE,
        "errors": errors, "warmup_calls": WARMUP, "timed_calls": TIMED_CALLS,
        "control_period_ms": 1000 * manifest["control_dt_s"],
        "latency_ms": benchmark(infer, manifest, data, TIMED_CALLS),
        "runtime": {"provider": "CPUExecutionProvider", "threads": 1, "batch": 1, "onnxruntime": ort.__version__,
                    "numpy": np.__version__, "python": platform.python_version(), "platform": platform.platform(),
                    "processor": model, "logical_cpus": os.cpu_count()},
    }
    with tempfile.NamedTemporaryFile(mode="w", prefix="onnx-verification-", suffix=".json", dir=bundle,
                                     delete=False) as report:
        json.dump(result, report, indent=2, allow_nan=False)
        report.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    print(f"I05 verification report: {report.name}", flush=True)
    if not passed:
        raise SystemExit("I05 FP32 comparison exceeds its absolute error tolerance.")


if __name__ == "__main__":
    main()
