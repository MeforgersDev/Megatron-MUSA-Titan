"""CPU-only checks that flash checkpoint saves retain training FLOP counters."""

import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/megatron/checkpointing.py"
module = ast.parse(SOURCE.read_text())
function = next(n for n in module.body if isinstance(n, ast.FunctionDef)
                and n.name == "save_checkpoint")


class FlashCheckpointFlopsTest(unittest.TestCase):
    def test_flop_counter_is_forwarded_to_both_checkpoint_backends(self):
        normal = Mock()
        distributed = Mock()
        normal_module = ModuleType("dlrover.trainer.torch.flash_checkpoint.megatron")
        normal_module.save_checkpoint = normal
        dist_module = ModuleType("dlrover.trainer.torch.flash_checkpoint.megatron_dist_ckpt")
        dist_module.save_checkpoint = distributed
        modules = {
            normal_module.__name__: normal_module,
            dist_module.__name__: dist_module,
        }
        args = SimpleNamespace(use_distributed_optimizer=False, no_save_optim=False)
        namespace = {"get_args": lambda: args}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
        save = namespace["save_checkpoint"]
        flops = 123456789
        callback = Mock()
        with patch.dict(sys.modules, modules):
            save(7, "model", "optimizer", "scheduler", flops)
            normal.assert_called_once_with(7, "model", "optimizer", "scheduler", flops)
            args.use_distributed_optimizer = True
            save(8, "model", "optimizer", "scheduler", flops,
                 preprocess_common_state_dict_fn=callback)
            distributed.assert_called_once_with(
                8, "model", "optimizer", "scheduler", flops, callback
            )


if __name__ == "__main__":
    unittest.main()
