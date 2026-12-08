"""Check ownership of the masks allocated by libnuma."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch, call


SOURCE = (
    Path(__file__).resolve().parents[2]
    / "examples/pretrain/kimi-k2/kimi-k2/numa_bind_exec.py"
)


class NumaMemoryTest(unittest.TestCase):
    def setUp(self):
        self.bind = runpy.run_path(str(SOURCE))["bind_memory"]
        self.lib = Mock()
        self.lib.numa_allocate_nodemask.return_value = 10
        self.lib.numa_get_membind.return_value = 20
        self.lib.numa_bitmask_isbitset.return_value = 1

    def test_both_masks_are_freed(self):
        with patch("ctypes.CDLL", return_value=self.lib):
            self.assertTrue(self.bind(0))
        self.assertEqual(self.lib.numa_bitmask_free.call_args_list, [call(10), call(20)])

    def test_verification_failure_frees_both_masks(self):
        self.lib.numa_bitmask_isbitset.return_value = 0
        with patch("ctypes.CDLL", return_value=self.lib), self.assertRaises(RuntimeError):
            self.bind(0)
        self.assertEqual(self.lib.numa_bitmask_free.call_args_list, [call(10), call(20)])

    def test_null_result_is_not_freed(self):
        self.lib.numa_get_membind.return_value = None
        with patch("ctypes.CDLL", return_value=self.lib), self.assertRaises(RuntimeError):
            self.bind(0)
        self.lib.numa_bitmask_free.assert_called_once_with(10)


if __name__ == "__main__":
    unittest.main()
