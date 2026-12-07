import unittest

from scripts.evaluate_i02 import ActionDelay, ActionSmoother, summarize


class CommandSample(list):
    def clone(self):
        return CommandSample(self)

    def lerp(self, other, alpha):
        return CommandSample(a + alpha * (b - a) for a, b in zip(self, other, strict=True))


class ActionSmootherTests(unittest.TestCase):
    def test_previous_filtered_command_and_first_step(self):
        smoother = ActionSmoother(0.5)
        self.assertEqual(smoother.submit(CommandSample([0])), [0])
        second = smoother.submit(CommandSample([4]))
        self.assertEqual(second, [2])
        second[0] = 100
        self.assertEqual(smoother.submit(CommandSample([0])), [1])
        self.assertEqual(ActionSmoother(0.5).submit(CommandSample([7])), [7])

    def test_one_passthrough(self):
        smoother = ActionSmoother(1)
        for sample in (CommandSample([1]), CommandSample([9])):
            self.assertIs(smoother.submit(sample), sample)


class ActionDelayTests(unittest.TestCase):
    def test_queued_action_is_applied_at_the_expected_step(self):
        hold = CommandSample([-1])
        issued = [CommandSample([step]) for step in range(3)]
        for steps in (0, 1, 2):
            with self.subTest(steps=steps):
                delay = ActionDelay(steps, hold)
                received = [delay.submit(command) for command in issued]
                self.assertEqual(received, ([hold] * steps + issued)[:len(issued)])

    def test_queued_action_is_a_snapshot_and_history_is_per_rollout(self):
        first_case = ActionDelay(1, CommandSample([-1]))
        first = CommandSample([1])
        first_case.submit(first)
        first[0] = 99
        self.assertEqual(first_case.submit(CommandSample([2])), [1])

        second_case = ActionDelay(1, CommandSample([-2]))
        self.assertEqual(second_case.submit(CommandSample([3])), [-2])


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
