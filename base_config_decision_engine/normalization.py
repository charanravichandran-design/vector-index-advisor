import math


def normalize_ctx(ctx):
    """
    Convert raw inputs into normalized heuristic signals [0,1].
    Each signal is clamped to [0, 1] and designed to spread meaningfully
    across realistic input ranges.
    """

    # dataset scale: logarithmic (10K → 0.5, 1M → 0.75, 100M → 1.0)
    dataset_scale = min(math.log10(max(ctx["num_documents"], 1)) / 8, 1.0)

    # recall bias: map priority label to [0, 1]
    recall_map = {
        "low": 0.2,
        "medium": 0.5,
        "high": 0.8,
        "very_high": 1.0
    }
    recall_bias = recall_map.get(ctx["recall_priority"], 0.5)

    # latency pressure: tighter SLO → higher pressure
    # Linear scale: 10 ms (very tight) → 1.0, 500 ms (relaxed) → ~0.0
    latency_pressure = min(1.0, max(0.0, 1.0 - (ctx["latency_slo_p50_ms"] - 10) / 490))

    # update pressure: higher write rate → more pressure
    update_pressure = min(1.0, ctx["update_rate_per_sec"] / 200)

    # query pressure: higher QPS → more pressure
    query_pressure = min(1.0, ctx["query_rate_qps"] / 500)

    # filter selectivity: only meaningful when filters are required
    if ctx.get("filters_required", False):
        filter_selectivity = ctx.get("selectivity", 0.0)
    else:
        filter_selectivity = 0.0

    # memory pressure: grounded in actual vector memory footprint
    # Each vector = dim × 4 bytes (FP32)
    embedding_dim = ctx.get("embedding_dim", 768)
    estimated_memory_gb = (ctx["num_documents"] * embedding_dim * 4) / (1024 ** 3)

    if ctx.get("memory_budget_gb") is None:
        # No budget specified → infer pressure from dataset size
        # Moderate pressure when vectors would exceed ~32 GB
        memory_pressure = min(1.0, estimated_memory_gb / 32)
    else:
        memory_pressure = min(1.0, estimated_memory_gb / ctx["memory_budget_gb"])

    # embedding dimension factor: higher dims → heavier index overhead
    # 128 → 0.08, 768 → 0.5, 1536 → 1.0
    dim_factor = min(1.0, embedding_dim / 1536)

    return {
        "dataset_scale": dataset_scale,
        "recall_bias": recall_bias,
        "latency_pressure": latency_pressure,
        "update_pressure": update_pressure,
        "query_pressure": query_pressure,
        "filter_selectivity": filter_selectivity,
        "memory_pressure": memory_pressure,
        "dim_factor": dim_factor,
        "estimated_memory_gb": round(estimated_memory_gb, 2),
    }
