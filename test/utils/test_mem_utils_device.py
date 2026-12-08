"""CPU-only coverage for selected-device GMI memory lookup."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/utils/mem_utils.py"


class GmiSelectedDeviceTest(unittest.TestCase):
    def setUp(self):
        self.device = Mock(return_value=0)
        torch = SimpleNamespace(
            musa=SimpleNamespace(current_device=self.device),
            distributed=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                get_rank=lambda: 3,
            ),
        )
        with patch.dict(sys.modules, {"torch": torch}):
            self.get_usage = runpy.run_path(str(SOURCE))["get_current_gpu_gmi_usage"]
        self.result = subprocess.CompletedProcess(
            ["mthreads-gmi"], 0, "0 100MiB(\n3 300MiB(\n7 700MiB(\n", ""
        )

    def test_selected_device_takes_precedence_over_distributed_rank(self):
        with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "8"}, clear=True), patch(
            "subprocess.run", return_value=self.result
        ):
            self.assertEqual(self.get_usage(), 100.0)

    def test_numeric_mask_maps_selected_device(self):
        self.device.return_value = 1
        with patch.dict(os.environ, {"MUSA_VISIBLE_DEVICES": "3,7"}, clear=True), patch(
            "subprocess.run", return_value=self.result
        ):
            self.assertEqual(self.get_usage(), 700.0)

    def test_invalid_or_unknown_masks_do_not_guess_a_device(self):
        for mask in ("", "-1", "GPU-uuid", ",7", "0,GPU-uuid"):
            with self.subTest(mask=mask), patch.dict(
                os.environ, {"MUSA_VISIBLE_DEVICES": mask}, clear=True
            ), patch("subprocess.run") as run:
                self.assertIsNone(self.get_usage())
                run.assert_not_called()

    def test_out_of_range_device_returns_none(self):
        self.device.return_value = 2
        with patch.dict(os.environ, {"MUSA_VISIBLE_DEVICES": "0,7"}, clear=True), patch(
            "subprocess.run"
        ) as run:
            self.assertIsNone(self.get_usage())
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
