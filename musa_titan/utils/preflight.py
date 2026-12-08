"""CPU-only preflight for dense Megatron training topology.

Run this file directly to avoid importing the MUSA runtime.
This checks arithmetic and reports installed package metadata; it does not
validate MoE/EP topology, actual GPU availability, or package compatibility.
"""

import argparse
from importlib import metadata
import json
import sys


def validate_dense_topology(world_size, tp, pp, cp, micro_batch_size, global_batch_size):
    """Return DP size and microbatch count, or raise on an invalid topology."""
    values = {
        "world_size": world_size, "tp": tp, "pp": pp, "cp": cp,
        "micro_batch_size": micro_batch_size, "global_batch_size": global_batch_size,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    model_parallel = tp * pp * cp
    if world_size % model_parallel:
        raise ValueError("world_size must be divisible by TP * PP * CP")
    dp = world_size // model_parallel
    per_microbatch = dp * micro_batch_size
    if global_batch_size % per_microbatch:
        raise ValueError("global_batch_size must be divisible by DP * micro_batch_size")
    return {
        **values,
        "data_parallel_size": dp,
        "num_microbatches": global_batch_size // per_microbatch,
    }


def installed_versions():
    """Inspect installed distributions without importing accelerator packages."""
    result = {}
    for package in ("torch", "torch_musa", "torchada", "transformer-engine", "megatron-core"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--micro-batch-size", type=int, required=True)
    parser.add_argument("--global-batch-size", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        topology = validate_dense_topology(**vars(args))
    except ValueError as error:
        print(f"Invalid training topology: {error}", file=sys.stderr)
        return 2
    print(json.dumps({
        "topology": topology,
        "installed_distributions": installed_versions(),
        "runtime_checks": "not run",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
