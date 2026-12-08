"""CPU-only validation of Miles rollout weight-update group inputs."""

from argparse import Namespace
import ast
from collections.abc import Sequence
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/rl/miles_musa/weight_update.py"
FUNCTIONS = {
    "_validated_engine_gpu_counts",
    "patched_connect_rollout_engines_from_distributed",
    "patched_connect_rollout_engines",
}


class EngineGpuCountsTest(unittest.TestCase):
    def setUp(self):
        source = ast.parse(SOURCE.read_text())
        nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
        self.namespace = {
            "Namespace": Namespace,
            "Sequence": Sequence,
            "_get_update_mode": Mock(return_value="broadcast"),
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), self.namespace)
        self.validate = self.namespace["_validated_engine_gpu_counts"]
        self.args = Namespace(rollout_num_gpus_per_engine=2)
        self.engines = [Mock(), Mock()]

    def test_default_and_explicit_counts(self):
        self.assertEqual(self.validate(self.args, self.engines, None), [2, 2])
        self.assertEqual(self.validate(self.args, self.engines, [1, 4]), [1, 4])

    def test_invalid_counts_before_remote_group_creation(self):
        connect = self.namespace["patched_connect_rollout_engines_from_distributed"]
        for counts in ([1], [1, 1, 1], [0, 2], [-1, 2], [True, 2], [1.5, 2]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                connect(self.args, "test", self.engines, counts)
        for engine in self.engines:
            engine.init_weights_update_group.remote.assert_not_called()

    def test_invalid_reconnect_does_not_disconnect_existing_group(self):
        module_path = "miles.backends.megatron_utils.update_weight.update_weight_from_distributed"
        parallel_path = "miles.backends.training_utils.parallel"
        broadcast = SimpleNamespace(disconnect_rollout_engines_from_distributed=Mock())
        parent = ModuleType(module_path)
        parent.broadcast = broadcast
        parallel = ModuleType(parallel_path)
        parallel.get_parallel_state = Mock(return_value=SimpleNamespace(pp=SimpleNamespace(rank=0)))
        old_engines = [Mock()]
        old_group = ("old", object(), old_engines)
        updater = SimpleNamespace(
            args=self.args, _is_source=True, rollout_engines=old_engines,
            _weight_update_connections=[old_group], _connection_stale=True,
            rollout_engine_lock=object(),
        )
        connect = self.namespace["patched_connect_rollout_engines"]
        with patch.dict(sys.modules, {module_path: parent, parallel_path: parallel}):
            with self.assertRaises(ValueError):
                connect(updater, self.engines, object(), [1])
            self.namespace["_get_update_mode"].return_value = "p2p-broadcast"
            updater.is_lora = True
            with self.assertRaises(ValueError):
                connect(updater, self.engines, object(), [1, 2])
        self.assertIs(updater.rollout_engines, old_engines)
        self.assertEqual(updater._weight_update_connections, [old_group])
        self.assertTrue(updater._connection_stale)
        broadcast.disconnect_rollout_engines_from_distributed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
