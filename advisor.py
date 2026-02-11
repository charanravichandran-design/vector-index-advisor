"""
Vector Index Advisor
====================
Orchestrator connecting:
  1. Index Decision Engine — rule-based elimination with tally scoring
  2. Parameter Decision Heuristic Engine — base config generation

Run:  python advisor.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "index_decision_engine"))
sys.path.insert(0, str(ROOT / "parameter_decision_heuristic_engine"))

from index_rule_engine import load_rules, apply_rules, print_tally_report    # noqa: E402
from heuristics import (                                                      # noqa: E402
    generate_base_vector_index_config,
    generate_search_vector_index_config,
    generate_hybrid_config,
)


def advise(ctx, rules_path=None):
    """
    End-to-end advisor pipeline.

    1. Runs the rule engine to build an elimination tally per index type.
    2. Generates the appropriate config for each winning index type:
       - hyperscale / composite → full tunable config
       - search                 → optimization focus only
       - hybrid                 → hyperscale config + search config

    Returns:
        tally       – dict {index_type: [rule_ids that eliminated it]}
        winners     – set of index types with the fewest elimination votes
        fired_rules – flat list of all rule IDs that fired
        configs     – dict {index_type: config_dict} for each winner
    """
    if rules_path is None:
        rules_path = ROOT / "index_decision_engine" / "index_rules.json"

    # Step 1 — Index type selection (rule engine)
    rules = load_rules(rules_path)
    tally, winners, fired_rules = apply_rules(ctx, rules)

    # Step 2 — Config generation for every winner
    configs = {}
    for index_type in sorted(winners):
        if index_type in ("hyperscale", "composite"):
            config_ctx = {**ctx, "index_type": index_type}
            configs[index_type] = generate_base_vector_index_config(config_ctx)
        elif index_type == "search":
            configs[index_type] = generate_search_vector_index_config(ctx)
        elif index_type == "hybrid":
            configs[index_type] = generate_hybrid_config(ctx)

    return tally, winners, fired_rules, configs


# ------------------------------------------------------------------
# Pretty-print helpers
# ------------------------------------------------------------------

def _print_tunable_config(label, config):
    """Print a hyperscale/composite config block."""
    thin = "-" * 61
    print(f"  {label}")
    print(f"  {thin}")
    print(f"  Index creation parameters:")
    for k, v in config.items():
        if k in ("nprobes", "index_type"):
            continue
        print(f"    {k:25s}: {v}")
    print(f"\n  Recommended query-time parameters:")
    print(f"    {'nprobes':25s}: {config.get('nprobes', 1)}")


def _print_search_config(label, config):
    """Print a search vector index config block."""
    thin = "-" * 61
    print(f"  {label}")
    print(f"  {thin}")
    print(f"    {'vector_index_optimized_for':25s}: {config['vector_index_optimized_for']}")


def _print_config_report(configs):
    """Route each winning config to the right printer."""
    if not configs:
        print("  No configuration to generate.\n")
        return

    for idx_type, config in configs.items():
        print()

        if idx_type in ("hyperscale", "composite"):
            _print_tunable_config(f"[{idx_type.upper()} BASE CONFIG]", config)

        elif idx_type == "search":
            _print_search_config("[SEARCH VECTOR INDEX CONFIG]", config)

        elif idx_type == "hybrid":
            print(f"  [HYBRID — requires two indexes]")
            print(f"  {'=' * 61}")
            print()
            _print_tunable_config(
                "1. Hyperscale Vector Index (vector similarity)",
                config["hyperscale"],
            )
            print()
            _print_search_config(
                "2. Search Vector Index (full-text search)",
                config["search"],
            )

    print()


def _run(label, ctx):
    """Run the full advisor pipeline for a single scenario."""
    tally, winners, fired_rules, configs = advise(ctx)
    print_tally_report(label, tally, winners, fired_rules)
    _print_config_report(configs)


# ------------------------------------------------------------------
# Example scenarios
# ------------------------------------------------------------------

def main():
    _run("Large-scale FTS + semantic  →  hybrid path", {
        "num_documents": 150_000_000,
        "projected_num_documents": 1_000_000_000,
        "embedding_dim": 768,
        "similarity_metric": "cosine",

        "needs_semantic_search": True,
        "needs_text_search": True,

        "filters_required": True,
        "pure_semantic_search": False,
        "selectivity": 0.35,

        "recall_priority": "high",
        "update_rate_per_sec": 80,
        "query_rate_qps": 500,

        "latency_slo_p50_ms": 30,
        "latency_slo_p95_ms": 100,

        "memory_budget_per_node": 64,
        "num_index_nodes": 3,
        "availability_sla": "strict",
    })


if __name__ == "__main__":
    main()