"""Export the frozen Franka actor and record real evaluation observations."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from evaluate_i02_suite import evaluate_case, load_cases
from run_i03_pilot import ROOT, sha256, write_json
from run_i04_delay_confirmation import PROBE_ALPHA, SEED
from run_i04_smoothing_confirmation import CONFIRMATION_SHA, DEVELOPMENT, SUITE, frozen_checkpoint

EVIDENCE = ROOT / "evidence/i05"
CASES_BY_DELAY = {
    0: ("ema-001", "ema-009", "ema-016", "ema-024"),
    2: ("ema-003", "ema-010", "ema-015", "ema-022"),
}


def capture_bundle(output, checkpoint, digest, revision, cases, smoke):
    bundle = output / "bundle"
    bundle.mkdir()
    for name in ("inputs", "logs", "cases"):
        (output / name).mkdir()
    manifest = None
    arrays = {}
    episodes = []
    next_index = 0
    for delay, ids in CASES_BY_DELAY.items():
        for cid in (ids[:1] if smoke else ids):
            print(f"I05 capture {cid}, action delay {delay}", flush=True)
            evaluate_case(cases[cid], checkpoint, digest, output, PROBE_ALPHA, delay_steps=delay,
                          policy_capture="export" if manifest is None else "record")
            folder = output / "cases" / cid
            summary = json.loads((folder / "summary.json").read_text())
            contract = json.loads((folder / "policy-contract.json").read_text())
            if manifest is None:
                manifest = contract
                shutil.move(folder / "policy.onnx", bundle / "policy.onnx")
            elif contract != manifest:
                raise ValueError(f"Policy I/O contract differs across episodes: {cid}")
            with np.load(folder / "policy-io.npz", allow_pickle=False) as record:
                count = len(record["obs"])
                if not count == summary["recorded_steps"] == summary["planned_steps"]:
                    raise ValueError(f"Partial policy capture: {cid}")
                for key in record.files:
                    samples = record[key]
                    if key == "initial_hold_action":
                        samples = samples[None, :]
                    arrays.setdefault(key, []).append(samples)
            episodes.append({
                "case_id": cid, "delay_steps": delay, "start": next_index, "stop": next_index + count,
                "reached": summary["reached"], "min_position_error_mm": summary["min_position_error_mm"],
                "final_1s_mean_position_error_mm": summary["final_1s_mean_position_error_mm"],
            })
            next_index += count

    if not smoke and (next_index < 1000 or all(e["reached"] for e in episodes)):
        raise ValueError("Expected at least 1,000 real observations including failed rollouts.")
    np.savez_compressed(bundle / "samples.npz", **{key: np.concatenate(value) for key, value in arrays.items()})
    shutil.copyfile(Path(__file__).with_name("verify_i05_onnx.py"), bundle / "verify_i05_onnx.py")
    write_json(bundle / "manifest.json", {
        **manifest, "checkpoint_file": checkpoint.name, "checkpoint_sha256": digest,
        "isaaclab_revision": revision, "training_seed": SEED, "suite_sha256": CONFIRMATION_SHA,
        "samples": next_index, "smoke": smoke, "episodes": episodes,
        "sha256": {name: sha256(bundle / name) for name in ("policy.onnx", "samples.npz", "verify_i05_onnx.py")},
    })
    return bundle, next_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Record one rollout at each of the two delay levels.")
    parser.add_argument("--output-dir", type=Path, help="Write the capture to this new directory.")
    args = parser.parse_args()
    if sha256(SUITE) != CONFIRMATION_SHA:
        raise ValueError("The frozen EMA confirmation suite has changed.")
    cases = {case["case_id"]: case for case in load_cases(json.loads(SUITE.read_text()), [])}
    revision, checkpoint, digest = frozen_checkpoint(json.loads(DEVELOPMENT.read_text()))
    if args.output_dir is None:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="onnx-smoke-" if args.smoke else "onnx-v1-", dir=EVIDENCE))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True)
    print(f"I05 ONNX capture: {output}", flush=True)
    bundle, count = capture_bundle(output, checkpoint, digest, revision, cases, args.smoke)
    print(f"I05 ONNX bundle: {bundle}", flush=True)
    print(f"I05 captured observations: {count}", flush=True)


if __name__ == "__main__":
    main()
