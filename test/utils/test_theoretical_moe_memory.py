"""CPU-only parameter accounting checks for the Titan memory estimate."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "musa_titan/pretrain/theoretical_memory_usage.py"
# Avoid importing Megatron just to exercise the arithmetic.
module = ast.parse(SOURCE.read_text())
function = next(n for n in module.body if isinstance(n, ast.FunctionDef)
                and n.name == "compute_weight_and_optimizer_memory")
namespace = {}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
estimate = namespace[function.name]


def config(**overrides):
    values = dict(
        kv_channels=8, num_attention_heads=2, kv_lora_rank=None, q_lora_rank=None,
        group_query_attention=False, hidden_size=16, swiglu=True, num_experts=4,
        moe_shared_expert_intermediate_size=None, moe_ffn_hidden_size=8,
        moe_layer_freq=[0, 1, 0, 1], num_layers=4, ffn_hidden_size=32,
        padded_vocab_size=128, untie_embeddings_and_output_weights=False,
        pipeline_model_parallel_size=1, tensor_model_parallel_size=1,
        use_distributed_optimizer=False, data_parallel_size=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class MoeMemoryAccountingTest(unittest.TestCase):
    def test_dense_without_expert_dimensions(self):
        dense = config(num_experts=None, moe_ffn_hidden_size=None, moe_layer_freq=None)
        self.assertGreater(estimate(dense), 0)

    def test_integer_frequency_matches_equivalent_pattern(self):
        self.assertEqual(estimate(config(moe_layer_freq=2)),
                         estimate(config(moe_layer_freq=[1, 0, 1, 0])))

    def test_shared_expert_width_is_counted_once_per_moe_layer(self):
        baseline = estimate(config())
        with_shared = estimate(config(moe_shared_expert_intermediate_size=24))
        self.assertEqual(with_shared - baseline, 2 * 3 * 16 * 24 * 18)

    def test_router_is_counted_only_for_moe_layers(self):
        # Routed FFN width (4 * 8) matches the dense width, so only routers differ.
        all_dense = estimate(config(moe_layer_freq=[0, 0, 0, 0]))
        two_moe = estimate(config())
        self.assertEqual(two_moe - all_dense, 2 * 16 * 4 * 18)

    def test_invalid_frequency_is_rejected(self):
        for frequency in (0, -1, [1], [0, 1, 2, 0]):
            with self.subTest(frequency=frequency), self.assertRaises(ValueError):
                estimate(config(moe_layer_freq=frequency))


if __name__ == "__main__":
    unittest.main()
