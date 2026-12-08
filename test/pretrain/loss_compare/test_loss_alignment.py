"""CPU-only regression coverage for iteration alignment."""

from pathlib import Path
import runpy
import unittest


common_iterations = runpy.run_path(
    str(Path(__file__).with_name("loss_alignment.py"))
)["common_iterations"]


class LossAlignmentTest(unittest.TestCase):
    def test_intersection_uses_iteration_ids_not_log_lengths(self):
        cuda = {1: 4, 3: 2, 4: 1}
        musa = {2: 3, 3: 2, 4: 1}
        self.assertEqual(common_iterations(cuda, musa, limit=10), [3, 4])

    def test_missing_learning_rate_is_excluded(self):
        loss = {1: 1, 2: 2, 3: 3}
        lr = {2: 0.1, 3: 0.1}
        self.assertEqual(common_iterations(loss, loss, lr, loss, limit=10), [2, 3])

    def test_numeric_order_for_string_iterations(self):
        metrics = {"100": 1, "2": 2, "10": 3}
        self.assertEqual(common_iterations(metrics, metrics, limit=2), ["2", "10"])

    def test_step_limit_applies_at_default_sizes(self):
        metrics = dict.fromkeys(range(6000), 1.0)
        self.assertEqual(len(common_iterations(metrics, metrics, limit=5000)), 5000)
        self.assertEqual(len(common_iterations(metrics, metrics, limit=3000)), 3000)

    def test_disjoint_iterations_and_invalid_limit(self):
        with self.assertRaisesRegex(ValueError, "No common"):
            common_iterations({1: 1}, {2: 2}, limit=10)
        with self.assertRaisesRegex(ValueError, "positive"):
            common_iterations({1: 1}, {1: 1}, limit=0)


if __name__ == "__main__":
    unittest.main()
