"""
Base configuration engine for Couchbase vector index tuning.

Implements the design flow:
1) set Couchbase defaults
2) extract workload signals
3) apply pressure-map adjustments with rationale
4) add operational parameters
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


RECALL_LEVEL = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "very_high": 4,
}

LATENCY_FACTOR = {
    "strict": 0.5,
    "moderate": 0.75,
    "relaxed": 1.0,
}

COVERAGE_PCT = {
    "very_high": 0.0005,
    "high": 0.00025,
    "medium": 0.0001,
    "low": None,
}


def _normalize_recall_priority(value: Any) -> str:
    text = str(value).strip().lower()
    if text == "very high":
        return "very_high"
    if text not in RECALL_LEVEL:
        return "medium"
    return text


def _to_similarity(value: Any) -> str:
    text = str(value).strip().lower()
    if "cos" in text:
        return "COSINE"
    if "dot" in text or "inner" in text:
        return "DOT"
    if "l2" in text or "euclid" in text:
        return "L2_SQUARED"
    raise ValueError(
        "Unsupported similarity_metric in input context. "
        "Use one of: cosine, dot/inner_product, l2/euclidean."
    )


def _format_int(num: int) -> str:
    return f"{int(num):,}"


def extract_signals(ctx: Dict[str, Any]) -> Dict[str, Any]:
    recall_signal = _normalize_recall_priority(ctx.get("recall_priority", "medium"))

    p95 = float(ctx.get("latency_slo_p95_ms", 50))
    if p95 < 10:
        latency_signal = "strict"
    elif p95 <= 50:
        latency_signal = "moderate"
    else:
        latency_signal = "relaxed"

    current_docs = int(ctx.get("num_documents", 0))
    projected_docs = int(ctx.get("projected_num_documents", current_docs))
    effective_docs = max(current_docs, projected_docs)
    if effective_docs < 1_000_000:
        scale_signal = "small"
    elif effective_docs <= 10_000_000:
        scale_signal = "medium"
    elif effective_docs <= 100_000_000:
        scale_signal = "large"
    else:
        scale_signal = "massive"

    if current_docs <= 0:
        growth_ratio = float("inf") if projected_docs > 0 else 1.0
    else:
        growth_ratio = projected_docs / current_docs
    if growth_ratio <= 2:
        growth_signal = "stable"
    elif growth_ratio <= 5:
        growth_signal = "growing"
    else:
        growth_signal = "rapid"

    qps = float(ctx.get("query_rate_qps", 0))
    if qps < 100:
        throughput_signal = "low"
    elif qps <= 1_000:
        throughput_signal = "moderate"
    else:
        throughput_signal = "high"

    return {
        "recall_signal": recall_signal,
        "latency_signal": latency_signal,
        "scale_signal": scale_signal,
        "growth_signal": growth_signal,
        "throughput_signal": throughput_signal,
        "effective_docs": effective_docs,
        "growth_ratio": growth_ratio,
    }


def _compute_train_list(nvecs: int, nlist: int) -> int:
    if nvecs < 10_000:
        return nvecs
    return min(max(int(nvecs * 0.1), nlist * 10), 1_000_000)


def _base_defaults_hyperscale_like(ctx: Dict[str, Any]) -> Dict[str, Any]:
    nvecs = int(ctx.get("num_documents", 0))
    nlist = max(int(nvecs / 1000), 1)
    return {
        "nlist": nlist,
        "nprobe": 1,
        "quantization": "SQ8",
        "train_list": _compute_train_list(nvecs, nlist),
        "similarity": _to_similarity(ctx.get("similarity_metric")),
        "persist_full_vector": False,
    }


def _base_defaults_search(ctx: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "optimized_for": "recall",
        "scoring_model": "BM25",
        "similarity": _to_similarity(ctx.get("similarity_metric")),
        "dimension": int(ctx.get("embedding_dim", 0)),
    }


def _apply_similarity(config: Dict[str, Any], ctx: Dict[str, Any], tradeoff: Dict[str, str]) -> None:
    sim = _to_similarity(ctx.get("similarity_metric"))
    config["similarity"] = sim
    tradeoff["similarity"] = (
        f"set from input similarity_metric -> {sim}"
    )


def _apply_nlist(
    config: Dict[str, Any],
    ctx: Dict[str, Any],
    signals: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    current_docs = int(ctx.get("num_documents", 0))
    projected_docs = int(ctx.get("projected_num_documents", current_docs))
    default_nlist = max(int(current_docs / 1000), 1)
    docs_for_nlist = current_docs
    growth = signals["growth_signal"]
    if growth in {"growing", "rapid"}:
        docs_for_nlist = max(current_docs, projected_docs)
    adjusted_nlist = max(int(docs_for_nlist / 1000), 100)
    config["nlist"] = adjusted_nlist
    tradeoff["nlist"] = (
        f"default {_format_int(default_nlist)} ({_format_int(current_docs)}/1000) -> "
        f"{'adjusted' if adjusted_nlist != default_nlist else 'kept'} "
        f"{_format_int(adjusted_nlist)} "
        f"(growth {growth}, nvecs {_format_int(docs_for_nlist)})"
    )


def _apply_nprobe(
    config: Dict[str, Any],
    signals: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    recall_signal = signals["recall_signal"]
    latency_signal = signals["latency_signal"]
    scale_signal = signals["scale_signal"]
    nlist = int(config["nlist"])
    default = 1

    if recall_signal == "low":
        # Keep behavior conservative while avoiding fragile nprobe=1 defaults.
        config["nprobe"] = 3
        coverage_pct = (config["nprobe"] / nlist) * 100 if nlist > 0 else 0.0
        tradeoff["nprobe"] = (
            "default 1 -> low recall profile, bumped to safety floor 3 "
            f"(coverage {coverage_pct:.4f}% of centroids)"
        )
        return

    coverage = COVERAGE_PCT[recall_signal]
    nprobe_base_target = int(math.ceil(float(coverage) * nlist))
    base_target_coverage_pct = (nprobe_base_target / nlist) * 100 if nlist > 0 else 0.0
    nprobe_ideal = nprobe_base_target
    if scale_signal == "massive":
        nprobe_ideal = int(round(nprobe_ideal * 1.2))
    post_scale_target_coverage_pct = (nprobe_ideal / nlist) * 100 if nlist > 0 else 0.0
    nprobe_capped = int(round(nprobe_ideal * LATENCY_FACTOR[latency_signal]))
    nprobe = max(3, nprobe_capped)
    config["nprobe"] = nprobe
    final_coverage_pct = (nprobe / nlist) * 100 if nlist > 0 else 0.0
    tradeoff["nprobe"] = (
        f"default 1 -> recall base target {nprobe_base_target} "
        f"({base_target_coverage_pct:.4f}% coverage), "
        f"post-scale target {nprobe_ideal} "
        f"({post_scale_target_coverage_pct:.4f}% coverage), "
        f"latency caps at {nprobe_capped} ({latency_signal}) -> adjusted to {nprobe} "
        f"(final coverage {final_coverage_pct:.4f}%)"
    )


def _apply_quantization(
    config: Dict[str, Any],
    ctx: Dict[str, Any],
    signals: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    recall_signal = signals["recall_signal"]
    scale_signal = signals["scale_signal"]
    dim = int(ctx.get("embedding_dim", 0))

    if recall_signal == "very_high":
        config["quantization"] = "SQ8"
        if scale_signal == "massive":
            tradeoff["quantization"] = (
                "default SQ8 -> kept for very_high recall at massive scale; monitor memory"
            )
        else:
            tradeoff["quantization"] = "default SQ8 -> kept (very_high recall)"
        return

    if scale_signal == "massive" or (dim > 1000 and scale_signal == "large"):
        config["quantization"] = "PQ128x8"
        tradeoff["quantization"] = (
            f"default SQ8 -> adjusted to PQ128x8 (scale {scale_signal}, dim {dim})"
        )
        return

    if scale_signal == "large" and RECALL_LEVEL[recall_signal] <= RECALL_LEVEL["medium"]:
        config["quantization"] = "SQ4"
        tradeoff["quantization"] = "default SQ8 -> adjusted to SQ4 (large scale, moderate/low recall)"
        return

    config["quantization"] = "SQ8"
    tradeoff["quantization"] = "default SQ8 -> kept (no strong memory pressure)"


def _apply_persist_full_vector(
    config: Dict[str, Any],
    signals: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    recall_signal = signals["recall_signal"]
    latency_signal = signals["latency_signal"]
    scale_signal = signals["scale_signal"]

    if RECALL_LEVEL[recall_signal] >= RECALL_LEVEL["very_high"]:
        config["persist_full_vector"] = True
        tradeoff["persist_full_vector"] = "default False -> adjusted to True (very_high recall override)"
        return

    if (
        recall_signal == "high"
        and latency_signal != "strict"
        and scale_signal != "massive"
    ):
        config["persist_full_vector"] = True
        tradeoff["persist_full_vector"] = (
            "default False -> adjusted to True (high recall + non-strict latency + non-massive scale)"
        )
        return

    config["persist_full_vector"] = False
    tradeoff["persist_full_vector"] = "default False -> kept"


def _apply_train_list(config: Dict[str, Any], ctx: Dict[str, Any], tradeoff: Dict[str, str]) -> None:
    nvecs = int(ctx.get("num_documents", 0))
    nlist = int(config["nlist"])
    config["train_list"] = _compute_train_list(nvecs, nlist)
    tradeoff["train_list"] = f"default {_format_int(config['train_list'])} (Couchbase formula) -> kept"


def _replicas_from_context(ctx: Dict[str, Any], signals: Dict[str, Any]) -> int:
    if "replicas" in ctx:
        return int(ctx["replicas"])
    if "num_replicas" in ctx:
        return int(ctx["num_replicas"])

    availability = str(ctx.get("availability_sla", "normal")).lower()
    throughput = signals["throughput_signal"]
    node_count = int(ctx.get("node_count", ctx.get("num_nodes", 0)) or 0)

    replicas = 0
    if availability in {"strict", "high", "critical"}:
        replicas = max(replicas, 1)
    if throughput == "moderate":
        replicas = max(replicas, 1)
    if throughput == "high":
        replicas = max(replicas, 2)
    if node_count > 0:
        replicas = min(replicas, max(node_count - 1, 0))
    return replicas


def _add_operational_hyperscale(
    ctx: Dict[str, Any],
    signals: Dict[str, Any],
    config: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    config["replicas"] = _replicas_from_context(ctx, signals)
    include_fields = ctx.get("include_fields", ctx.get("filter_fields", []))
    if include_fields:
        config["include_fields"] = include_fields
    hash_field = ctx.get("hash_field", ctx.get("partition_by_hash"))
    if hash_field:
        config["partition_by_hash"] = hash_field
    where_clause = ctx.get("where_clause", ctx.get("filter_conditions"))
    if where_clause:
        config["where_clause"] = where_clause
    tradeoff["operational"] = "added factual operational params (replicas/include/partition/where)"


def _add_operational_composite(
    ctx: Dict[str, Any],
    signals: Dict[str, Any],
    config: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    _add_operational_hyperscale(ctx, signals, config, tradeoff)
    gsi_fields = ctx.get("gsi_filter_fields", ctx.get("filter_fields", []))
    if gsi_fields:
        config["gsi_filter_fields"] = gsi_fields


def _add_operational_search(
    ctx: Dict[str, Any],
    signals: Dict[str, Any],
    config: Dict[str, Any],
    tradeoff: Dict[str, str],
) -> None:
    config["num_replicas"] = _replicas_from_context(ctx, signals)
    if "num_partitions" in ctx:
        config["num_partitions"] = int(ctx["num_partitions"])
    else:
        search_nodes = int(ctx.get("search_service_nodes", 0) or 0)
        if search_nodes > 0:
            config["num_partitions"] = search_nodes
    tradeoff["operational"] = "added factual operational params (num_partitions/num_replicas)"


def base_config_hyperscale(ctx: Dict[str, Any]) -> Dict[str, Any]:
    config = _base_defaults_hyperscale_like(ctx)
    signals = extract_signals(ctx)
    tradeoff: Dict[str, str] = {}

    _apply_nlist(config, ctx, signals, tradeoff)
    _apply_nprobe(config, signals, tradeoff)
    _apply_quantization(config, ctx, signals, tradeoff)
    _apply_similarity(config, ctx, tradeoff)
    _apply_persist_full_vector(config, signals, tradeoff)
    _apply_train_list(config, ctx, tradeoff)
    _add_operational_hyperscale(ctx, signals, config, tradeoff)

    return {
        "index_type": "hyperscale",
        "signals": {k: v for k, v in signals.items() if not k.endswith("_docs") and k != "growth_ratio"},
        "config": config,
        "tradeoff_report": tradeoff,
    }


def base_config_composite(ctx: Dict[str, Any]) -> Dict[str, Any]:
    config = _base_defaults_hyperscale_like(ctx)
    signals = extract_signals(ctx)
    tradeoff: Dict[str, str] = {}

    _apply_nlist(config, ctx, signals, tradeoff)
    _apply_nprobe(config, signals, tradeoff)
    _apply_quantization(config, ctx, signals, tradeoff)
    _apply_similarity(config, ctx, tradeoff)
    _apply_persist_full_vector(config, signals, tradeoff)
    _apply_train_list(config, ctx, tradeoff)
    _add_operational_composite(ctx, signals, config, tradeoff)

    return {
        "index_type": "composite",
        "signals": {k: v for k, v in signals.items() if not k.endswith("_docs") and k != "growth_ratio"},
        "config": config,
        "tradeoff_report": tradeoff,
    }


def base_config_search(ctx: Dict[str, Any]) -> Dict[str, Any]:
    config = _base_defaults_search(ctx)
    signals = extract_signals(ctx)
    tradeoff: Dict[str, str] = {
        "scoring_model": "default BM25 -> kept",
        "dimension": f"default {config['dimension']} (from embedding model) -> kept",
        "similarity": f"default {config['similarity']} (from embedding model) -> kept",
    }

    default_optimized_for = "recall"
    recall_signal = signals["recall_signal"]
    latency_signal = signals["latency_signal"]
    if RECALL_LEVEL[recall_signal] >= RECALL_LEVEL["high"]:
        config["optimized_for"] = "recall"
        tradeoff["optimized_for"] = "default recall -> kept (high recall pressure)"
    elif latency_signal == "strict":
        config["optimized_for"] = "latency"
        tradeoff["optimized_for"] = "default recall -> adjusted to latency (strict latency SLO)"
    else:
        config["optimized_for"] = default_optimized_for
        tradeoff["optimized_for"] = "default recall -> kept (safe default)"

    _add_operational_search(ctx, signals, config, tradeoff)
    return {
        "index_type": "search",
        "signals": {k: v for k, v in signals.items() if not k.endswith("_docs") and k != "growth_ratio"},
        "config": config,
        "tradeoff_report": tradeoff,
    }


def base_config_hybrid(ctx: Dict[str, Any]) -> Dict[str, Any]:
    hyperscale_cfg = base_config_hyperscale(ctx)
    search_cfg = base_config_search(ctx)
    return {
        "index_type": "hybrid",
        "config": {
            "hyperscale": hyperscale_cfg["config"],
            "search": search_cfg["config"],
        },
        "tradeoff_report": {
            "hyperscale": hyperscale_cfg["tradeoff_report"],
            "search": search_cfg["tradeoff_report"],
        },
        "signals": hyperscale_cfg["signals"],
    }


def build_base_config_for_index(index_type: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    if index_type == "hyperscale":
        return base_config_hyperscale(ctx)
    if index_type == "composite":
        return base_config_composite(ctx)
    if index_type == "search":
        return base_config_search(ctx)
    if index_type == "hybrid":
        return base_config_hybrid(ctx)
    raise ValueError(f"Unsupported index type for base config: {index_type}")


def build_base_configs_for_candidates(index_types: List[str], ctx: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {idx: build_base_config_for_index(idx, ctx) for idx in index_types}
