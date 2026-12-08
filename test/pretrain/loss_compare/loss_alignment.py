"""Common iteration alignment for CUDA/MUSA training log comparisons."""


def common_iterations(*metrics, limit):
    """Select shared iteration keys in numerical order, bounded by limit."""
    if not metrics:
        raise ValueError("At least one metric is required")
    if limit <= 0:
        raise ValueError("The comparison step limit must be positive")
    common = set(metrics[0])
    for metric in metrics[1:]:
        common.intersection_update(metric)
    if not common:
        raise ValueError("No common training iterations found")
    return sorted(common, key=int)[:limit]
