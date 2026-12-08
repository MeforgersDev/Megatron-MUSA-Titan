"""Check that an explicitly enabled RL bootstrap fails closed."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "sitecustomize.py"


class RlStartupFailureTest(unittest.TestCase):
    def test_failed_patch_stops_startup_and_clears_guards(self):
        stub = ModuleType("musa_titan")

        def fail():
            raise RuntimeError("patch failed")

        stub.apply_rl_patch = fail
        for marker in ("SLIME_MUSA_PATCH_AT_STARTUP", "MILES_MUSA_PATCH_AT_STARTUP"):
            with self.subTest(marker=marker), patch.dict(
                os.environ, {marker: "1"}, clear=True
            ), patch.dict(sys.modules, {"musa_titan": stub}), patch.object(
                sys, "orig_argv", ["python", "train.py"], create=True
            ):
                with self.assertRaisesRegex(SystemExit, "MUSA RL patch initialization failed") as error:
                    runpy.run_path(str(SOURCE))
                self.assertIsInstance(error.exception.__cause__, RuntimeError)
                self.assertNotIn("MUSA_TITAN_RL_BOOTSTRAPPING", os.environ)
                self.assertNotIn("MILES_MUSA_PATCH_BOOTSTRAPPING", os.environ)

    def test_resource_tracker_stays_unpatched(self):
        stub = ModuleType("musa_titan")
        stub.apply_rl_patch = lambda: self.fail("resource tracker must not be patched")
        with patch.dict(os.environ, {"MILES_MUSA_PATCH_AT_STARTUP": "1"}, clear=True), patch.dict(
            sys.modules, {"musa_titan": stub}
        ), patch.object(sys, "orig_argv", ["python", "-c", "multiprocessing.resource_tracker"], create=True):
            runpy.run_path(str(SOURCE))


if __name__ == "__main__":
    unittest.main()
