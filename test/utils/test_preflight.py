"""CPU-only checks for the dense topology preflight."""

from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
from io import StringIO
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/utils/preflight.py"
helpers = runpy.run_path(str(SOURCE))
validate = helpers["validate_dense_topology"]


class PreflightTest(unittest.TestCase):
    def test_valid_dense_topology(self):
        result = validate(64, 4, 2, 2, 2, 128)
        self.assertEqual(result["data_parallel_size"], 4)
        self.assertEqual(result["num_microbatches"], 16)

    def test_invalid_world_size(self):
        with self.assertRaisesRegex(ValueError, "world_size must be divisible"):
            validate(10, 4, 2, 1, 1, 16)

    def test_invalid_global_batch_size(self):
        with self.assertRaisesRegex(ValueError, "global_batch_size must be divisible"):
            validate(8, 2, 1, 1, 2, 15)

    def test_nonpositive_dimensions_are_rejected(self):
        for index in range(6):
            values = [8, 2, 1, 1, 1, 16]
            values[index] = 0
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate(*values)

    def test_package_metadata_does_not_require_gpu_packages(self):
        with patch("importlib.metadata.version", side_effect=metadata.PackageNotFoundError):
            self.assertTrue(all(value is None for value in helpers["installed_versions"]().values()))

    def test_cli_reports_runtime_checks_not_run(self):
        stdout = StringIO()
        with redirect_stdout(stdout), patch("importlib.metadata.version", return_value="test"):
            code = helpers["main"]([
                "--world-size", "8", "--tp", "2",
                "--micro-batch-size", "1", "--global-batch-size", "16",
            ])
        self.assertEqual(code, 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["runtime_checks"], "not run")
        self.assertEqual(report["topology"]["num_microbatches"], 4)

    def test_cli_rejects_invalid_topology(self):
        with redirect_stderr(StringIO()) as error:
            code = helpers["main"]([
                "--world-size", "7", "--tp", "2",
                "--micro-batch-size", "1", "--global-batch-size", "16",
            ])
        self.assertEqual(code, 2)
        self.assertIn("Invalid training topology", error.getvalue())


if __name__ == "__main__":
    unittest.main()
