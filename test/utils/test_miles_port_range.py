"""Check that Miles port scans never probe invalid TCP ports."""

from argparse import Namespace
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/rl/miles_musa/config.py"


class MilesPortRangeTest(unittest.TestCase):
    def setUp(self):
        self.get_port = runpy.run_path(str(SOURCE))["_get_update_weight_master_port"]
        http_utils = ModuleType("miles.utils.http_utils")
        self.available = http_utils.is_port_available = Mock(return_value=True)
        self.modules = {"miles.utils.http_utils": http_utils}

    def test_invalid_base_is_rejected_before_probing(self):
        with patch.dict(sys.modules, self.modules):
            for base in (0, -1, 65536, "23000"):
                with self.subTest(base=base), self.assertRaises(ValueError):
                    self.get_port(Namespace(update_weight_master_port_base=base), "miles-pp_0")
        self.available.assert_not_called()

    def test_group_offset_outside_tcp_range_is_rejected(self):
        with patch.dict(sys.modules, self.modules), self.assertRaisesRegex(ValueError, "exceeds 65535"):
            self.get_port(Namespace(), "miles-pp_20-engine_0")
        self.available.assert_not_called()

    def test_scan_can_use_last_valid_eight_ports(self):
        args = Namespace(update_weight_master_port_base=65528)
        with patch.dict(sys.modules, self.modules):
            self.assertEqual(self.get_port(args, "miles-pp_0"), 65528)
        self.assertEqual([c.args[0] for c in self.available.call_args_list], list(range(65528, 65536)))

    def test_insufficient_ports_at_boundary(self):
        args = Namespace(update_weight_master_port_base=65529)
        with patch.dict(sys.modules, self.modules), self.assertRaises(RuntimeError):
            self.get_port(args, "miles-pp_0")
        self.available.assert_not_called()


if __name__ == "__main__":
    unittest.main()
