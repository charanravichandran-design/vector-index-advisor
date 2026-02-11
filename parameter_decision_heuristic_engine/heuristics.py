import math

RECALL_RANK = {"low": 0, "medium": 1, "high": 2, "very_high": 3}


# ─────────────────────────────────────────────
# Memory pressure
# ─────────────────────────────────────────────

def compute_memory_pressure(ctx):
    """
    Ratio of raw FP32 vector memory to per-node budget.
      < 1.0 → vectors fit in node memory
      > 1.0 → vectors exceed node budget
    """
    dim = ctx.get("embedding_dim", 768)
    estimated_gb = (ctx["num_documents"] * dim * 4) / (1024 ** 3)

    budget_per_node = ctx.get("memory_budget_per_node")
    num_nodes = ctx.get("num_index_nodes", 1)

    if budget_per_node is None or budget_per_node <= 0:
        budget_per_node = 32

    per_node_gb = estimated_gb / num_nodes
    return per_node_gb / budget_per_node


# ─────────────────────────────────────────────
# Quantization
# ─────────────────────────────────────────────

def _best_pq_subquantizers(dim, target_m):
    """Find largest valid M ≤ target_m where dim % M == 0 and dim/M >= 4."""
    for m in [128, 96, 64, 48, 32, 16, 8]:
        if m <= target_m and dim % m == 0 and dim // m >= 4:
            return m
    return 8


def choose_quantization(ctx, memory_pressure):
    """
    Couchbase best practices (quantization table):
      - SQ8: best recall, QPS, and latency for lower-dimensional datasets
      - SQ4: acceptable recall at billion-scale with low dimensions
      - PQ:  75% less memory than SQ8, but lower recall/QPS, higher latency.
             Use for higher-dimensional datasets when memory is the constraint.

    Ref: vector-index-best-practices.html#quantization
    """
    recall = RECALL_RANK.get(ctx["recall_priority"], 1)
    dim = ctx.get("embedding_dim", 768)
    n = ctx["num_documents"]

    # Very small datasets: no quantization (flat / IVF-flat)
    if n < 10_000:
        return None

    # High-dimensional + memory constrained → PQ
    if dim > 768 and memory_pressure > 0.7:
        if recall >= 2:       # high / very_high → least aggressive PQ
            target_m = 128
        elif recall == 1:     # medium
            target_m = 64
        else:                 # low → most aggressive
            target_m = 32
        m = _best_pq_subquantizers(dim, target_m)
        return f"PQ{m}X8"

    # Billion-scale + low dimensions → SQ4
    if n >= 1_000_000_000 and dim <= 256:
        return "SQ4"

    # Default: SQ8 (best balance)
    return "SQ8"


# ─────────────────────────────────────────────
# Persist full vector (reranking support)
# ─────────────────────────────────────────────

def choose_persist_full_vector(ctx, quantization):
    """
    Couchbase docs:
      - Reranking (requires persist_full_vector) improves recall
        "in limited cases" and decreases QPS.
      - Only recommended for SQ4 or PQ128x8 or below.
      - "If you do not enable reranking, consider preventing the
        persistence of the full vector value to reduce memory and disk use."

    Enable when: aggressive quantization AND recall matters.

    Ref: vector-index-best-practices.html#reranking
    """
    if quantization is None or quantization == "SQ8":
        return False  # SQ8 recall is already good; no reranking needed

    recall = RECALL_RANK.get(ctx["recall_priority"], 1)

    # SQ4 or any PQ: reranking can recover recall, but only worth it
    # when the user actually cares about recall
    return recall >= 2


# ─────────────────────────────────────────────
# nList (centroids) — INDEX CREATION parameter
# ─────────────────────────────────────────────

def choose_nlist(ctx):
    """
    Couchbase docs:
      - Default: num_vectors / 1000
      - Composite: "increasing nList improves QPS and lowers latency"
        (does not affect build time)
      - Hyperscale: "tends to perform better with larger centroids
        (smaller nList values)" — balance against disk I/O

    Ref: vector-index-best-practices.html#nlist
    """
    n = ctx["num_documents"]
    index_type = ctx.get("index_type", "composite")
    qps = ctx.get("query_rate_qps", 0)
    latency_p95 = ctx.get("latency_slo_p95_ms", 200)

    # Couchbase default
    base = n // 1000

    if index_type == "hyperscale":
        # Docs: performs better with larger centroids = smaller nList
        base = int(base * 0.7)
        # If working set fits in memory, can go even smaller
        # (fast random access, no disk I/O penalty for large centroids)
        if ctx.get("memory_budget_per_node") and compute_memory_pressure(ctx) < 0.8:
            base = int(base * 0.5)

    elif index_type == "composite":
        # Docs: i173
        if qps > 300 or latency_p95 < 100:
            base = int(base * 1.5)

    return max(1, base)


# ─────────────────────────────────────────────
# nProbes — QUERY-TIME parameter
# ─────────────────────────────────────────────

def choose_nprobes(ctx):
    """
    Couchbase docs:
      - nProbes is set at QUERY TIME (4th arg in APPROX_VECTOR_DISTANCE)
      - Default: 1 (only searches the closest centroid)
      - "increasing nProbes improves accuracy non-linearly
         (larger values show diminishing improvements)"
      - "caused a linear decrease in QPS and increase in latency"
      - Example in docs: nProbes=4 achieved 100% recall on test dataset

    Practical range: 1–10.

    Ref: vector-index-best-practices.html#nprobes
    """
    recall = RECALL_RANK.get(ctx["recall_priority"], 1)
    latency_p95 = ctx.get("latency_slo_p95_ms", 200)

    # Scale with recall priority (diminishing returns beyond ~8)
    if recall >= 3:       # very_high
        probes = 10
    elif recall == 2:     # high
        probes = 6
    elif recall == 1:     # medium
        probes = 4
    else:                 # low
        probes = 1        # Couchbase default

    # Very tight latency: reduce to protect QPS
    if latency_p95 < 50 and probes > 2:
        probes = max(2, probes // 2)

    return probes


# ─────────────────────────────────────────────
# train_list — INDEX CREATION parameter
# ─────────────────────────────────────────────

def choose_train_list(ctx, nlist):
    """
    Couchbase docs:
      - < 10,000 vectors: sample all vectors
      - >= 10,000: max(num_vectors / 10, 10 × nlist), cap at 1,000,000
      - "increasing the trainlist improves QPS and reduces latency,
         but slightly increases memory usage"

    Ref: vector-index-best-practices.html#train_list
    """
    n = ctx["num_documents"]

    if n < 10_000:
        return n  # sample everything

    base = max(n // 10, 10 * nlist)

    # If QPS/latency demands are high, push toward the cap
    qps = ctx.get("query_rate_qps", 0)
    latency_p95 = ctx.get("latency_slo_p95_ms", 200)

    if qps > 300 or latency_p95 < 100:
        base = int(base * 1.3)

    # Couchbase caps at 1,000,000
    return min(base, 1_000_000)


# ─────────────────────────────────────────────
# Replicas — INDEX CREATION parameter
# ─────────────────────────────────────────────

def choose_replicas(ctx, max_nodes=6):
    """
    Couchbase docs:
      - "linearly increases QPS and linearly reduces latency"
      - "linearly increases memory footprint"
      - "does not affect build time"

    Ref: vector-index-best-practices.html#replicas
    """
    qps = ctx.get("query_rate_qps", 0)
    sla = ctx.get("availability_sla", "normal")

    replicas = 1

    # QPS-driven scaling
    if qps > 1000:
        replicas = 3
    elif qps > 500:
        replicas = 2

    # Strict SLA: extra replica for failover
    if sla == "strict":
        replicas += 1

    return max(1, min(replicas, max_nodes - 1))

# ─────────────────────────────────────────────
# Search Vector Index — only tunable is optimization focus
# ─────────────────────────────────────────────

def choose_search_optimization(ctx):
    """
    For Search Vector Indexes, Couchbase auto-manages all internal
    parameters (nlist, nprobes, quantization).  The only user-facing
    setting is the optimization focus:

      "recall"           → best accuracy        (uses SQ8 internally)
      "latency"          → fastest response time (uses SQ8, fewer probes)
      "memory_optimized" → smallest footprint    (uses SQ4 internally)

    Ref: search-index-params.html#vector-index-optimized-param
    """
    recall = RECALL_RANK.get(ctx.get("recall_priority", "medium"), 1)
    memory_pressure = compute_memory_pressure(ctx)
    latency_p95 = ctx.get("latency_slo_p95_ms", 200)

    if memory_pressure > 1.0:
        return "memory_optimized"

    if latency_p95 < 80 and recall <= 1:
        return "latency"

    return "recall"


def generate_search_vector_index_config(ctx):
    """
    Config for a Search Vector Index.
    Everything is auto-managed by Couchbase except the optimization focus.
    """
    return {
        "index_type": "search",
        "vector_index_optimized_for": choose_search_optimization(ctx),
    }


# ─────────────────────────────────────────────
# Hybrid — Hyperscale (vector) + Search (FTS)
# ─────────────────────────────────────────────

def generate_hybrid_config(ctx):
    """
    Hybrid = two separate indexes working together:
      - Hyperscale Vector Index for vector similarity search
      - Search Vector Index for full-text search (FTS)

    Returns configs for both so the developer knows what to create.
    """
    hyperscale_ctx = {**ctx, "index_type": "hyperscale"}
    return {
        "index_type": "hybrid",
        "hyperscale": generate_base_vector_index_config(hyperscale_ctx),
        "search": generate_search_vector_index_config(ctx),
    }


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def generate_base_vector_index_config(ctx):
    """
    Produce config for a Hyperscale or Composite vector index.
    Reads index_type from ctx to apply index-specific tuning.

    Separates index-creation params (CREATE [VECTOR] INDEX ... WITH {})
    from query-time params (APPROX_VECTOR_DISTANCE arguments).
    """
    memory_pressure = compute_memory_pressure(ctx)
    quantization = choose_quantization(ctx, memory_pressure)
    nlist = choose_nlist(ctx)

    return {
        # ── Index creation parameters ──
        "index_type": ctx.get("index_type", "composite"),
        "dimension": ctx["embedding_dim"],
        "similarity": ctx["similarity_metric"],
        "quantization": quantization,
        "persist_full_vector": choose_persist_full_vector(ctx, quantization),
        "nlist": nlist,
        "train_list": choose_train_list(ctx, nlist),
        "replicas": choose_replicas(ctx),

        # ── Recommended query-time parameters ──
        "nprobes": choose_nprobes(ctx),
    }


# ─────────────────────────────────────────────
# Sample execution
# ─────────────────────────────────────────────

if __name__ == "__main__":
    base_ctx = {
        "num_documents": 300_000_000,
        "projected_num_documents": 500_000_000,
        "embedding_dim": 768,
        "similarity_metric": "cosine",

        "query_rate_qps": 300,
        "update_rate_per_sec": 100,
        "recall_priority": "high",
        "latency_slo_p50_ms": 10,
        "latency_slo_p95_ms": 100,
        "availability_sla": "strict",

        "filters_present": False,
        "selectivity_bucket": "none",
        "pure_semantic_search": True,
        "memory_budget_per_node": 32,
        "num_index_nodes": 5,
    }

    for idx_type in ["hyperscale", "composite"]:
        ctx = {**base_ctx, "index_type": idx_type}
        config = generate_base_vector_index_config(ctx)

        print(f"\n{'=' * 50}")
        print(f"  {idx_type.upper()} config")
        print(f"{'=' * 50}")
        for k, v in config.items():
            print(f"  {k:25s}: {v}")