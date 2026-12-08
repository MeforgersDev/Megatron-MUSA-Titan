"""CPU-only coverage for optional GMI memory diagnostics."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/utils/mem_utils.py"


class GmiMemoryTest(unittest.TestCase):
    def setUp(self):
        torch = SimpleNamespace(
            distributed=SimpleNamespace(is_available=lambda: False),
            musa=SimpleNamespace(current_device=lambda: 0),
        )
        with patch.dict(sys.modules, {"torch": torch}):
            self.helpers = runpy.run_path(str(SOURCE))

    def test_missing_command_and_timeout(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("mthreads-gmi", 5)):
            with self.subTest(error=error), patch("subprocess.run", side_effect=error) as run:
                self.assertIsNone(self.helpers["get_current_gpu_gmi_usage"]())
                self.assertEqual(self.helpers["get_max_gpu0_to_7_mem_usage"](), (None, None))
                self.assertEqual(run.call_count, 2)
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs["timeout"], 5)

    def test_nonzero_exit_ignores_output(self):
        result = subprocess.CompletedProcess(["mthreads-gmi"], 1, "0 100MiB(", "")
        with patch("subprocess.run", return_value=result):
            self.assertIsNone(self.helpers["get_current_gpu_gmi_usage"]())
            self.assertEqual(self.helpers["get_max_gpu0_to_7_mem_usage"](), (None, None))

    def test_success_preserves_existing_parsing(self):
        result = subprocess.CompletedProcess(
            ["mthreads-gmi"], 0, "0 100MiB(\n1 200MiB(\n", ""
        )
        with patch.dict(os.environ, {"MUSA_VISIBLE_DEVICES": "1,0"}), patch(
            "subprocess.run", return_value=result
        ):
            self.assertEqual(self.helpers["get_current_gpu_gmi_usage"](), 200.0)
            self.assertEqual(self.helpers["get_max_gpu0_to_7_mem_usage"](), (1, 200.0))


if __name__ == "__main__":
    unittest.main()
