import base64
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from scripts.run_i06_acceptance import ROOT, sha256


# A test-only ONNX Identity graph with one FP32 input and output, both shaped [1, 1].
IDENTITY_ONNX = base64.b64decode(
    "CAg6VgoYCgNvYnMSB2FjdGlvbnMiCElkZW50aXR5EghpMDYtdGVzdFoVCgNvYnMSDgoMCAESCAoCCAEKAggB"
    "YhkKB2FjdGlvbnMSDgoMCAESCAoCCAEKAggBQgIQEg=="
)


@unittest.skipUnless(find_spec("numpy") and find_spec("onnxruntime"), "CPU verifier dependencies are unavailable")
class OnnxBundleTests(unittest.TestCase):
    def test_replays_ema_and_delayed_commands_in_an_independent_process(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "policy.onnx").write_bytes(IDENTITY_ONNX)
            verifier = bundle / "verify_i05_onnx.py"
            shutil.copyfile(ROOT / "scripts/verify_i05_onnx.py", verifier)
            raw = np.array([2, -2, 1, -1, 3, -2], dtype=np.float32).reshape(-1, 1)
            ema = np.array([2, 0, 0.5, -1, 1, -0.5], dtype=np.float32).reshape(-1, 1)
            applied = np.array([0.75, 0, 0.5, 0.1, 0.1, -0.75], dtype=np.float32).reshape(-1, 1)
            np.savez_compressed(
                bundle / "samples.npz", obs=raw, actions=raw, ema_actions=ema, applied_actions=applied,
                joint_targets_rad=applied * 0.5 + 0.2, initial_hold_action=np.array([[0], [0.1]], dtype=np.float32),
            )
            manifest = {
                "schema_version": 1, "smoke": True, "samples": len(raw), "checkpoint_sha256": "fixture",
                "input": {"name": "obs", "shape": [1, 1]}, "output": {"name": "actions", "shape": [1, 1]},
                "observation_terms": [{"columns": [0, 1]}], "control_dt_s": 1 / 30,
                "action_ema_alpha": 0.5, "wrapper_clip": 0.75, "action_scale": [0.5], "action_offset_rad": [0.2],
                "episodes": [
                    {"case_id": "nominal", "start": 0, "stop": 3, "delay_steps": 0},
                    {"case_id": "delayed", "start": 3, "stop": 6, "delay_steps": 2},
                ],
                "sha256": {name: sha256(bundle / name) for name in ("policy.onnx", "samples.npz", verifier.name)},
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest))
            run = subprocess.run([sys.executable, "-I", str(verifier)], cwd=bundle, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr)
            report_path, = bundle.glob("onnx-verification-*.json")
            report = json.loads(report_path.read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(report["samples"], 6)
            self.assertEqual(report["runtime"]["provider"], "CPUExecutionProvider")
            self.assertTrue(all(value["samples_outside_tolerance"] == 0 for value in report["errors"].values()))
