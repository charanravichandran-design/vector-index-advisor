"""
Vector Index Advisor
====================
Orchestrator that connects the index decision engine (rule-based elimination)
with the base config decision engine (heuristic parameter generation).

Run:  python advisor.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "index_decision_engine"))
sys.path.insert(0, str(ROOT / "base_config_decision_engine"))

from index_rule_engine import load_rules, apply_rules, print_tally_report  # noqa: E402
from heuristic_engine import synthesize_base_config                        # noqa: E402


def advise(ctx, rules_path=None):
    """
    End-to-end advisor pipeline.

    1. Runs the rule engine — every rule fires (no early exit), building
       an elimination tally per index type.
    2. The index(es) with the fewest elimination votes are the winners.
    3. Generates a base configuration for each winning candidate.

    Returns:
        tally       – dict {index_type: [rule_ids that eliminated it]}
        winners     – set of index types with the minimum elimination count
        fired_rules – flat list of all rule IDs that fired
        configs     – dict mapping each winner to its heuristic config
    """
    if rules_path is None:
        rules_path = ROOT / "index_decision_engine" / "index_rules.json"

    # Step 1 — Index type selection (rule engine with tally)
    rules = load_rules(rules_path)
    tally, winners, fired_rules = apply_rules(ctx, rules)

    # Step 2 — Base config generation (heuristic engine) for winners only
    configs = {}
    for index_type in sorted(winners):
        configs[index_type] = synthesize_base_config(ctx, index_type)

    return tally, winners, fired_rules, configs


# ------------------------------------------------------------------
# Pretty-print helper
# ------------------------------------------------------------------

def _print_config_report(configs):
    """Print heuristic configs for winning candidates."""
    sep = "=" * 65

    print(sep)
    print("  BASE CONFIGURATION  (heuristic engine)")
    print(sep)
    for idx_type, config in configs.items():
        print(f"\n  [{idx_type}]")
        for k, v in config.items():
            if isinstance(v, dict):
                print(f"    {k}:")
                for sub_k, sub_v in v.items():
                    print(f"      {sub_k:23s}: {sub_v}")
            else:
                print(f"    {k:25s}: {v}")
    print()


# ------------------------------------------------------------------
# Example execution
# ------------------------------------------------------------------

def _run(label, ctx):
    """Run advisor for a single scenario and print full report."""
    tally, winners, fired_rules, configs = advise(ctx)
    print_tally_report(label, tally, winners, fired_rules)
    _print_config_report(configs)


def main():
    # ------------------------------------------------------------------
    # Scenario 1 — Hybrid path
    # Large-scale platform needing both FTS and semantic search.
    # Current: 150M docs, projected: 1B.
    # Expected: hybrid (search eliminated by scale/growth, but FTS needed)
    # ------------------------------------------------------------------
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

        "memory_budget_gb": None,
        "availability_sla": "strict",
    })

    # ------------------------------------------------------------------
    # Scenario 2 — Pure vector, large scale
    # No FTS needed, pure semantic search at 500M docs.
    # Expected: hyperscale only
    # ------------------------------------------------------------------
    _run("Pure vector at 500M docs  →  hyperscale", {
        "num_documents": 500_000_000,
        "projected_num_documents": 500_000_000,
        "embedding_dim": 768,
        "similarity_metric": "cosine",

        "needs_semantic_search": True,
        "needs_text_search": False,

        "filters_required": False,
        "pure_semantic_search": True,
        "selectivity": 0.0,

        "recall_priority": "high",
        "update_rate_per_sec": 100,
        "query_rate_qps": 500,

        "latency_slo_p50_ms": 40,
        "latency_slo_p95_ms": 120,

        "memory_budget_gb": None,
        "availability_sla": "normal",
    })

    # ------------------------------------------------------------------
    # Scenario 3 — Migration guard
    # Small now (8M) but growing fast (200M projected), needs FTS + vector.
    # Expected: hybrid (search eliminated by migration guard)
    # ------------------------------------------------------------------
    _run("Migration guard: small now, growing fast  →  hybrid", {
        "num_documents": 8_000_000,
        "projected_num_documents": 200_000_000,
        "embedding_dim": 768,
        "similarity_metric": "cosine",

        "needs_semantic_search": True,
        "needs_text_search": True,

        "filters_required": True,
        "pure_semantic_search": False,
        "selectivity": 0.25,

        "recall_priority": "high",
        "update_rate_per_sec": 25,
        "query_rate_qps": 300,

        "latency_slo_p50_ms": 40,
        "latency_slo_p95_ms": 120,

        "memory_budget_gb": None,
        "availability_sla": "normal",
    })


if __name__ == "__main__":
    main()
