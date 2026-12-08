"""CPU-only checks for the VERL peak-FLOPS override."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/rl/verl_musa/device_flops.py"


class DeviceFlopsTest(unittest.TestCase):
    def setUp(self):
        self.original = Mock(return_value=123.0)
        self.original._verl_musa_hook = False
        counter = SimpleNamespace(get_device_flops=self.original, __file__=str(SOURCE))
        verl_utils = ModuleType("verl.utils")
        verl_utils.flops_counter = counter
        verl = ModuleType("verl")
        verl.utils = verl_utils
        modules = {
            "verl": verl,
            "verl.utils": verl_utils,
            "musa_titan.rl.common": SimpleNamespace(_VERL_AUTHORED={}),
            "musa_titan.utils.patching": SimpleNamespace(
                git_commit=lambda path: "test",
                replace_attr=lambda owner, name, replacement, **kw: setattr(owner, name, replacement),
            ),
        }
        with patch.dict(sys.modules, modules):
            runpy.run_path(str(SOURCE))["install"]()
        self.get_flops = counter.get_device_flops

    def test_invalid_values_fall_back(self):
        for value in ("nan", "inf", "-inf", "0", "-1", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, {"MUSA_BF16_DENSE_TFLOPS": value}):
                self.assertEqual(self.get_flops(unit="G", device_name="test"), 123.0)
                self.original.assert_called_with(unit="G", device_name="test")

    def test_positive_finite_value(self):
        with patch.dict(os.environ, {"MUSA_BF16_DENSE_TFLOPS": "250"}):
            self.assertEqual(self.get_flops(), 250.0)
            self.assertEqual(self.get_flops(unit="G"), 250000.0)
        self.original.assert_not_called()


if __name__ == "__main__":
    unittest.main()
