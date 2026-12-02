import unittest

from scripts.evaluate_i02 import summarize


class PositionReachTests(unittest.TestCase):
    def score(self, errors, planned_steps=None):
        dt = 1 / 30
        rows = [
            {"position_error_m": error, "sim_time_s": step * dt}
            for step, error in enumerate(errors, start=1)
        ]
        return summarize(rows, len(rows) if planned_steps is None else planned_steps, dt)

    def test_nine_samples_fail(self):
        self.assertFalse(self.score([0.020] * 9)["reached"])

    def test_ten_samples_at_boundary_pass(self):
        metrics = self.score([0.020] * 10)
        self.assertTrue(metrics["reached"])
        self.assertAlmostEqual(metrics["time_to_reach_s"], 1 / 3)

    def test_excursion_restarts_hold(self):
        metrics = self.score([0.01] * 9 + [0.021] + [0.01] * 10)
        self.assertAlmostEqual(metrics["time_to_reach_s"], 20 / 30)

    def test_early_end_is_failure(self):
        metrics = self.score([0.010] * 10, planned_steps=150)
        self.assertFalse(metrics["reached"])
        self.assertIsNone(metrics["final_1s_mean_position_error_mm"])

    def test_final_second_uses_last_thirty_samples(self):
        metrics = self.score([0.05] * 120 + [0.03] * 30)
        self.assertAlmostEqual(metrics["final_1s_mean_position_error_mm"], 30.0)
