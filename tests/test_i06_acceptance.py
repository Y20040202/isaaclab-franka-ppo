import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import evaluate_i02, run_i06_acceptance as acceptance


class PhysxRerunTests(unittest.TestCase):
    def test_reads_ema_parameter_from_the_exported_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "suite.json"
            suite.write_text("{}")
            suite_sha = acceptance.sha256(suite)
            archive = json.loads(acceptance.I05_REPORT.read_text())
            expected = next(episode for episode in archive["episodes"] if episode["case_id"] == acceptance.CASE_ID)
            checkpoint = root / "model_200.pt"
            case = {"case_id": acceptance.CASE_ID}
            manifest = {
                "suite_sha256": suite_sha,
                "checkpoint_sha256": archive["checkpoint_sha256"],
                "isaaclab_revision": "fixture",
                "action_ema_alpha": 0.75,
            }

            def simulated_case(case, checkpoint, digest, output, alpha):
                folder = output / "cases" / case["case_id"]
                folder.mkdir()
                trace = folder / "trajectory.csv"
                trace.write_text("position_error_m\n" + "0.012\n" * 150)
                return {
                    "reached": True,
                    "recorded_steps": 150,
                    "planned_steps": 150,
                    "final_1s_mean_position_error_mm": expected["final_1s_mean_position_error_mm"],
                    "summary_path": str(trace.with_name("summary.json").relative_to(output)),
                }

            evaluator = Mock(side_effect=simulated_case)
            dependencies = {
                "evaluate_i02": evaluate_i02,
                "evaluate_i02_suite": SimpleNamespace(load_cases=Mock(return_value=[case]), evaluate_case=evaluator),
                "run_i04_delay_confirmation": SimpleNamespace(PROBE_ALPHA=0.75),
                "run_i04_smoothing_confirmation": SimpleNamespace(
                    CONFIRMATION_SHA=suite_sha,
                    SUITE=suite,
                    DEVELOPMENT=suite,
                    frozen_checkpoint=Mock(return_value=("fixture", checkpoint, manifest["checkpoint_sha256"])),
                ),
            }
            with patch.dict(sys.modules, dependencies):
                report = acceptance.repeat_physx(root, manifest, archive)
                with self.assertRaisesRegex(ValueError, "Smoothing coefficient"):
                    acceptance.repeat_physx(root, {**manifest, "action_ema_alpha": 0.5}, archive)

            self.assertTrue(report["passed"])
            self.assertTrue(report["held_at_end"])
            self.assertEqual(report["absolute_delta_mm"], 0.0)
            evaluator.assert_called_once_with(case, checkpoint, manifest["checkpoint_sha256"], root, 0.75)
