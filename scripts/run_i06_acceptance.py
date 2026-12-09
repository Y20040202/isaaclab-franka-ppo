"""Recheck the frozen CPU bundle and optionally rerun a matching Isaac Lab case."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
I05_REPORT = ROOT / "evidence/i05/onnx-v1-benchmark.json"
EVIDENCE = ROOT / "evidence/i06"
BUNDLE_INPUTS = ("manifest.json", "policy.onnx", "samples.npz", "verify_i05_onnx.py")
CASE_ID = "ema-024"
CASE_ERROR_TOLERANCE_MM = 1.0


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_cpu(source, output, archive, python):
    source = source.resolve(strict=True)
    bundle = output / "bundle"
    bundle.mkdir()
    for name in BUNDLE_INPUTS:
        shutil.copyfile(source / name, bundle / name)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        manifest["smoke"] or manifest["samples"] != archive["samples"] or manifest["episodes"] != archive["episodes"]
        or manifest["checkpoint_sha256"] != archive["checkpoint_sha256"]
        or sha256(bundle / "policy.onnx") != archive["model_sha256"]
        or sha256(bundle / "verify_i05_onnx.py") != sha256(ROOT / "scripts/verify_i05_onnx.py")
    ):
        raise ValueError("The bundle does not match the verified I05 deployment artifacts.")

    log = output / "cpu.log"
    with log.open("wb") as stream:
        process = subprocess.run([str(python), "-I", str(bundle / "verify_i05_onnx.py")],
                                 cwd=output, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"Independent CPU verifier failed. See {log}")
    reports = list(bundle.glob("onnx-verification-*.json"))
    if len(reports) != 1:
        raise ValueError("Expected one new CPU verification report.")
    report = json.loads(reports[0].read_text())
    if (
        not report["passed"] or report["model_sha256"] != archive["model_sha256"]
        or report["checkpoint_sha256"] != archive["checkpoint_sha256"]
        or report["samples"] != archive["samples"] or report["episodes"] != archive["episodes"]
    ):
        raise ValueError("Independent CPU report differs from the I05 benchmark.")
    return bundle, manifest, reports[0], report


def repeat_physx(output, manifest, archive):
    from evaluate_i02 import HOLD_STEPS, POSITION_LIMIT_M
    from evaluate_i02_suite import evaluate_case, load_cases
    from run_i04_delay_confirmation import PROBE_ALPHA
    from run_i04_smoothing_confirmation import CONFIRMATION_SHA, DEVELOPMENT, SUITE, frozen_checkpoint

    if sha256(SUITE) != CONFIRMATION_SHA or manifest["suite_sha256"] != CONFIRMATION_SHA:
        raise ValueError("Unexpected physical verification target suite.")
    revision, checkpoint, digest = frozen_checkpoint(json.loads(DEVELOPMENT.read_text()))
    if digest != manifest["checkpoint_sha256"] or revision != manifest["isaaclab_revision"]:
        raise ValueError("Local checkpoint or Isaac Lab revision differs from the accepted bundle.")
    alpha = manifest.get("action_ema_alpha")
    if alpha != PROBE_ALPHA:
        raise ValueError("Smoothing coefficient differs from the accepted bundle.")

    case, = load_cases(json.loads(SUITE.read_text()), [CASE_ID])
    expected = next(episode for episode in archive["episodes"] if episode["case_id"] == CASE_ID)
    if expected["delay_steps"] != 0 or not expected["reached"]:
        raise ValueError("Expected the archived nominal PhysX reference.")
    for child in ("inputs", "cases", "logs"):
        (output / child).mkdir()
    print(f"I06 rerunning PhysX {CASE_ID}", flush=True)
    result = evaluate_case(case, checkpoint, digest, output, alpha)
    trace = (output / result["summary_path"]).with_name("trajectory.csv")
    with trace.open(newline="") as stream:
        errors = [float(row["position_error_m"]) for row in csv.DictReader(stream)]
    expected_steps = expected["stop"] - expected["start"]
    complete = len(errors) == result["recorded_steps"] == result["planned_steps"] == expected_steps
    held = complete and all(value <= POSITION_LIMIT_M for value in errors[-HOLD_STEPS:])
    delta = abs(result["final_1s_mean_position_error_mm"] - expected["final_1s_mean_position_error_mm"]) if complete else None
    return {
        "passed": bool(complete and result["reached"] and held and delta <= CASE_ERROR_TOLERANCE_MM),
        "case_id": CASE_ID, "samples": len(errors), "reached": result["reached"], "held_at_end": held,
        "final_1s_mm": result["final_1s_mean_position_error_mm"], "reference_final_1s_mm": expected["final_1s_mean_position_error_mm"],
        "absolute_delta_mm": delta, "tolerance_mm": CASE_ERROR_TOLERANCE_MM, "trajectory_sha256": sha256(trace),
        "isaaclab_revision": revision,
    }


def make_package(output, bundle, cpu_report, cpu, acceptance):
    runtime = cpu["runtime"]
    requirements = output / "requirements.txt"
    requirements.write_text(f"numpy=={runtime['numpy']}\nonnxruntime=={runtime['onnxruntime']}\n")
    instructions = output / "GETTING-STARTED.md"
    instructions.write_text(
        "# Franka Reach ONNX\n\n"
        "Use Python 3.11 and run the steps in the extracted folder.\n\n"
        "```bash\npython -m venv .venv\n"
        ".venv/bin/python -m pip install -r requirements.txt\n"
        ".venv/bin/python -I bundle/verify_i05_onnx.py\n```\n\n"
        "The report measures deterministic policy agreement and CPU inference latency. "
        "The separate simulation migration results are recorded in the project repository.\n"
    )
    package = output / "franka-reach-onnx.zip"
    with ZipFile(package, "x", ZIP_DEFLATED) as archive:
        for path in [*(bundle / name for name in BUNDLE_INPUTS), cpu_report, requirements, instructions, acceptance]:
            archive.write(path, path.relative_to(output))
    digest = sha256(package)
    package.with_suffix(".zip.sha256").write_text(f"{digest}  {package.name}\n")
    return package, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Use a local copy of the I05 formal ONNX bundle.")
    parser.add_argument("--cpu-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--verify-physx", action="store_true", help="Also rerun ema-024 in the active Isaac Lab environment.")
    args = parser.parse_args()
    archive = json.loads(I05_REPORT.read_text())
    source = args.bundle if args.bundle else (ROOT / archive["server_report"]).parent
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="acceptance-", dir=EVIDENCE))
    print(f"I06 acceptance directory: {output}", flush=True)
    bundle, manifest, cpu_report, cpu = verify_cpu(source, output, archive, args.cpu_python.absolute())
    print(f"I06 CPU verified {cpu['samples']} samples.", flush=True)
    physx = repeat_physx(output, manifest, archive) if args.verify_physx else None
    passed = cpu["passed"] and (physx is None or physx["passed"])
    summary = {
        "passed": passed,
        "cpu": {key: cpu[key] for key in ("samples", "model_sha256", "checkpoint_sha256", "errors", "latency_ms", "runtime")},
        "physx": physx,
    }
    acceptance = output / "acceptance.json"
    acceptance.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": passed, "cpu_samples": cpu["samples"], "physx": physx}, indent=2), flush=True)
    print(f"I06 acceptance report: {acceptance}", flush=True)
    if not passed:
        raise SystemExit("I06 acceptance exceeded the stated tolerances.")
    package, digest = make_package(output, bundle, cpu_report, cpu, acceptance)
    print(f"I06 handoff package: {package}\nSHA256: {digest}", flush=True)


if __name__ == "__main__":
    main()
