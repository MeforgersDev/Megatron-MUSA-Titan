"""CPU-only regression tests for DLRover import failures."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/megatron/checkpointing.py"


class FlashCheckpointFailureTest(unittest.TestCase):
    def setUp(self):
        global_vars = ModuleType("megatron.training.global_vars")
        global_vars.get_args = lambda: self.fail("checkpoint import failure must stop first")
        patching = ModuleType("musa_titan.utils.patching")
        patching.git_commit = lambda path: "test"
        patching.replace_attr = lambda *args, **kwargs: None
        with patch.dict(sys.modules, {
            "megatron.training.global_vars": global_vars,
            "musa_titan.utils.patching": patching,
        }), patch.dict(os.environ, {"ENABLE_ASYNC_CKPT": "0"}):
            self.helpers = runpy.run_path(str(SOURCE))

    def test_save_import_failure_is_not_silent(self):
        with patch.dict(sys.modules, {"dlrover": None}), self.assertRaisesRegex(
            RuntimeError, "checkpoint save helpers"
        ) as error:
            self.helpers["save_checkpoint"](1, None, None, None, 0)
        self.assertIsInstance(error.exception.__cause__, ImportError)

    def test_load_import_failure_does_not_report_iteration_zero(self):
        with patch.dict(sys.modules, {"dlrover": None}), self.assertRaisesRegex(
            RuntimeError, "checkpoint load helpers"
        ) as error:
            self.helpers["load_checkpoint"](None, None, None)
        self.assertIsInstance(error.exception.__cause__, ImportError)


if __name__ == "__main__":
    unittest.main()
