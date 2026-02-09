import math
from normalization import normalize_ctx


# ------------------------------------------
# Shared helpers
# ------------------------------------------

def choose_quantization(h):
    """
    Decide between none / SQ / PQ.

    Considers dataset scale, memory pressure, embedding dimensionality,
    and update rate (PQ is expensive to retrain with frequent updates).
    """
    # Small datasets with low memory pressure: no quantization needed
    if h["dataset_scale"] < 0.4 and h["memory_pressure"] < 0.3:
        return "none"

    # High memory pressure or high-dim at large scale → aggressive quantization
    if h["memory_pressure"] > 0.7 or (h["dim_factor"] > 0.7 and h["dataset_scale"] > 0.7):
        # PQ is expensive to update; avoid when update rate is high
        if h["update_pressure"] > 0.5:
            return "SQ"
        return "PQ"

    return "SQ"


def choose_replicas(h, ctx):
    """Replica count based on query pressure and availability requirements."""
    if h["query_pressure"] > 0.7 and ctx.get("availability_sla") == "strict":
        return 2
    return 1


# ------------------------------------------
# Hyperscale config  (HNSW-based)
# ------------------------------------------

def _hnsw_M(h):
    """
    HNSW M parameter: number of bi-directional links per node.
    Higher M → better recall, more memory.  Typical range: 16-64.
    """
    if h["recall_bias"] > 0.7:
        return 48 if h["dim_factor"] > 0.5 else 32
    elif h["recall_bias"] > 0.4:
        return 32 if h["dim_factor"] > 0.5 else 24
    else:
        return 16


def _hnsw_ef_construction(h):
    """
    efConstruction: controls index build quality.  Typical range: 100-500.
    Higher → better graph but slower build.  Driven by recall and update
    pressure (high update rate → favour faster incremental builds).
    """
    base = 200
    ef = int(base * (1 + 0.5 * h["recall_bias"]))

    # High update rate → lower efConstruction to speed up incremental builds
    if h["update_pressure"] > 0.5:
        ef = int(ef * 0.7)

    return min(max(ef, 100), 500)


def _hnsw_ef_search(h):
    """
    efSearch: controls query-time recall vs latency.  Typical range: 50-500.
    Recall sets the target; latency imposes a cap.
    """
    # Recall-driven target
    target = int(100 * (1 + 1.5 * h["recall_bias"]))

    # Latency-derived cap
    cap = int(500 * (1 - 0.6 * h["latency_pressure"]))
    cap = max(cap, 50)

    return min(max(target, 50), cap)


def synthesize_hyperscale_config(ctx, h):
    """Config for HNSW-based hyperscale index."""
    return {
        "index_type": "hyperscale (HNSW)",
        "M": _hnsw_M(h),
        "ef_construction": _hnsw_ef_construction(h),
        "ef_search": _hnsw_ef_search(h),
        "quantization": choose_quantization(h),
        "replicas": choose_replicas(h, ctx),
    }


# ------------------------------------------
# Composite config  (IVF-based)
# ------------------------------------------

def _ivf_num_centroids(h, num_docs):
    """
    IVF nlist (number of Voronoi cells).
    FAISS guideline: between sqrt(N) and 16*sqrt(N).
    """
    sqrt_n = int(math.sqrt(num_docs))

    if h["dataset_scale"] < 0.4:
        nlist = max(sqrt_n, 256)
    elif h["dataset_scale"] < 0.7:
        nlist = max(4 * sqrt_n, 1024)
    else:
        nlist = max(8 * sqrt_n, 4096)

    # Cap at reasonable maximum
    return min(nlist, 65536)


def _ivf_training_list_size(num_centroids, num_docs):
    """
    Training samples for IVF centroids.
    FAISS recommends 30×K to 256×K vectors.  We use 50×K, bounded by dataset.
    """
    return min(num_docs, num_centroids * 50)


def _ivf_probes(h, num_centroids):
    """
    IVF nprobe: number of cells to search at query time.
    Recall sets the target; latency imposes a separate cap so the two
    goals don't cancel each other out.
    """
    # Recall-driven target: 0.5 % to 3 % of centroids
    recall_pct = 0.005 + 0.025 * h["recall_bias"]
    target_probes = int(num_centroids * recall_pct)

    # Latency-derived cap
    max_probes = int(128 * (1 - 0.5 * h["latency_pressure"]))
    max_probes = max(max_probes, 8)

    return min(max(target_probes, 8), max_probes)


def _ivf_top_n(h, quantization, k=100):
    """
    Candidate pool size before final re-scoring.
    Quantized results need a larger pool due to approximation error.
    """
    multiplier = 5 if quantization == "none" else 10
    top_n = int(k * multiplier * (1 + h["recall_bias"]))
    return min(max(top_n, 100), 2000)


def _ivf_partitioning(h, ctx):
    """
    Whether to enable filter-aware partitioning.
    Only relevant when filters are actually required.
    """
    if not ctx.get("filters_required", False):
        return False, False

    partition = h["filter_selectivity"] > 0.25
    partition_elimination = partition
    return partition, partition_elimination


def synthesize_composite_config(ctx, h):
    """Config for IVF-based composite index with filter support."""
    quantization = choose_quantization(h)
    num_centroids = _ivf_num_centroids(h, ctx["num_documents"])
    partition, partition_elimination = _ivf_partitioning(h, ctx)

    return {
        "index_type": "composite (IVF)",
        "quantization": quantization,
        "num_centroids": num_centroids,
        "training_list_size": _ivf_training_list_size(num_centroids, ctx["num_documents"]),
        "probes": _ivf_probes(h, num_centroids),
        "top_n_scan": _ivf_top_n(h, quantization),
        "partition": partition,
        "partition_elimination": partition_elimination,
        "replicas": choose_replicas(h, ctx),
    }


# ------------------------------------------
# Search config  (FTS-backed vector search)
# ------------------------------------------

def synthesize_search_config(ctx, h):
    """
    Config for FTS-backed search index.
    Vector search is secondary to full-text; fewer FAISS-level knobs.
    """
    # Search indexes typically use lighter quantization
    if h["memory_pressure"] > 0.7:
        quantization = "SQ"
    else:
        quantization = "none"

    return {
        "index_type": "search (FTS)",
        "quantization": quantization,
        "replicas": choose_replicas(h, ctx),
    }


# ------------------------------------------
# Hybrid config  (hyperscale + search)
# ------------------------------------------

def synthesize_hybrid_config(ctx, h):
    """
    Config for hybrid deployment: hyperscale for vectors, search for FTS.

    FTS (text search) scales to billions natively on the search index.
    Vector search at scale is handled by the hyperscale index.
    This combination avoids pushing vector load onto an index
    (search) that wasn't designed to handle it at billion-scale,
    while preserving full FTS / geospatial capabilities.
    """
    vector_part = synthesize_hyperscale_config(ctx, h)
    fts_part = synthesize_search_config(ctx, h)
    return {
        "index_type": "hybrid (hyperscale + search)",
        "vector_component": vector_part,
        "fts_component": fts_part,
    }


# ------------------------------------------
# Dispatch & public API
# ------------------------------------------

_CONFIG_DISPATCH = {
    "hyperscale": synthesize_hyperscale_config,
    "composite": synthesize_composite_config,
    "search": synthesize_search_config,
    "hybrid": synthesize_hybrid_config,
}


def synthesize_base_config(ctx, index_type):
    """
    Generate base configuration for the given index type.

    Args:
        ctx:        Raw input context dictionary.
        index_type: One of "hyperscale", "composite", "search", "hybrid".

    Returns:
        dict with index-type-specific configuration parameters.
    """
    h = normalize_ctx(ctx)

    if index_type not in _CONFIG_DISPATCH:
        raise ValueError(
            f"Unknown index type: {index_type}. "
            f"Expected one of {list(_CONFIG_DISPATCH.keys())}"
        )

    return _CONFIG_DISPATCH[index_type](ctx, h)
