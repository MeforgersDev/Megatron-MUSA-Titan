"""CPU-only checks for ZeroBubble scheduling and cache invalidation."""

import ast
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]
ZBB = ROOT / "musa_titan/megatron/zbb_light"
auto_schedule = runpy.run_path(str(ZBB / "auto_schedule.py"))["auto_schedule"]


class ZeroBubbleScheduleTest(unittest.TestCase):
    def test_schedule_counts_and_neighbor_messages(self):
        for stages in range(1, 9):
            for microbatches in range(1, 17):
                with self.subTest(stages=stages, microbatches=microbatches):
                    with redirect_stdout(StringIO()):
                        schedule = auto_schedule(stages, microbatches)
                    for rank, nodes in enumerate(schedule):
                        forwards = [n.minibatch for n in nodes if n.type == "F"]
                        backwards = [n.minibatch for n in nodes if n.type in {"B", "BW"}]
                        self.assertEqual(forwards, list(range(microbatches)))
                        self.assertEqual(backwards, forwards)
                        pending = 0
                        for node in nodes:
                            self.assertEqual(node.stage, rank)
                            if node.type == "B":
                                pending += 1
                            elif node.type == "W":
                                pending -= 1
                                self.assertGreaterEqual(pending, 0)
                        self.assertEqual(pending, 0)
                        if rank + 1 < stages:
                            neighbor = schedule[rank + 1]
                            self.assertEqual(
                                Counter(n.minibatch for n in nodes if n.type == "SEND_FORWARD"),
                                Counter(n.minibatch for n in neighbor if n.type == "RECV_FORWARD"),
                            )
                            self.assertEqual(
                                Counter(n.minibatch for n in nodes if n.type == "RECV_BACKWARD"),
                                Counter(n.minibatch for n in neighbor if n.type == "SEND_BACKWARD"),
                            )

    def test_cache_tracks_call_microbatches_and_topology(self):
        # Load only the pure scheduling method, not the GPU/Megatron runtime.
        source = ast.parse((ZBB / "zb_schedule.py").read_text())
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "ZeroBubbleScheduler")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_schedules")
        state = SimpleNamespace(
            get_pipeline_model_parallel_world_size=Mock(return_value=2),
            get_pipeline_model_parallel_rank=Mock(return_value=0),
        )
        build = Mock(side_effect=auto_schedule)
        namespace = {"parallel_state": state, "auto_schedule": SimpleNamespace(auto_schedule=build)}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(ZBB / "zb_schedule.py"), "exec"), namespace)
        scheduler = SimpleNamespace(schedules=None, _schedule_key=None, num_microbatches=2)
        get = namespace["get_schedules"]
        with redirect_stdout(StringIO()):
            first = get(scheduler)
            self.assertIs(first, get(scheduler))
            scheduler.num_microbatches = 5
            second = get(scheduler)
            self.assertEqual(sum(n.type == "F" for n in second), 5)
            state.get_pipeline_model_parallel_rank.return_value = 1
            third = get(scheduler)
            self.assertTrue(all(n.stage == 1 for n in third))
            state.get_pipeline_model_parallel_world_size.return_value = 3
            get(scheduler)
        self.assertEqual(build.call_count, 4)


if __name__ == "__main__":
    unittest.main()
