"""CPU-only checks for MemMonitor nesting after diagnostic failures."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/utils/mem_utils.py"


class MemMonitorDepthTest(unittest.TestCase):
    def setUp(self):
        self.musa = SimpleNamespace(
            memory_allocated=Mock(return_value=0),
            memory_reserved=Mock(return_value=0),
            max_memory_allocated=Mock(return_value=0),
            max_memory_reserved=Mock(return_value=0),
        )
        with patch.dict(sys.modules, {"torch": SimpleNamespace(musa=self.musa)}):
            self.monitor = runpy.run_path(str(SOURCE))["MemMonitor"]
        self.monitor.__enter__.__globals__["get_current_gpu_gmi_usage"] = lambda: None

    def test_failed_enter_does_not_increment_depth(self):
        self.musa.memory_allocated.side_effect = RuntimeError("query failed")
        with self.assertRaises(RuntimeError):
            self.monitor().__enter__()
        self.assertEqual(self.monitor.depth, 0)

    def test_failed_exit_restores_depth(self):
        with redirect_stdout(StringIO()), self.assertRaises(RuntimeError):
            with self.monitor():
                self.musa.memory_allocated.side_effect = RuntimeError("query failed")
        self.assertEqual(self.monitor.depth, 0)

    def test_nested_monitors_restore_depth(self):
        with redirect_stdout(StringIO()):
            with self.monitor():
                self.assertEqual(self.monitor.depth, 1)
                with self.monitor():
                    self.assertEqual(self.monitor.depth, 2)
                self.assertEqual(self.monitor.depth, 1)
        self.assertEqual(self.monitor.depth, 0)


if __name__ == "__main__":
    unittest.main()
