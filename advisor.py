"""
Vector Index Advisor
====================
Orchestrator for the index decision engine (rule-based elimination with
tally scoring).  The base config / heuristic engine will be plugged in
once it is rebuilt.

Run:  python advisor.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "index_decision_engine"))

from index_rule_engine import load_rules, apply_rules, print_tally_report  # noqa: E402


def advise(ctx, rules_path=None):
    """
    Run the rule engine — every rule fires (no early exit), building
    an elimination tally per index type.  The index(es) with the fewest
    elimination votes are the winners.

    Returns:
        tally       – dict {index_type: [rule_ids that eliminated it]}
        winners     – set of index types with the minimum elimination count
        fired_rules – flat list of all rule IDs that fired
    """
    if rules_path is None:
        rules_path = ROOT / "index_decision_engine" / "index_rules.json"

    rules = load_rules(rules_path)
    tally, winners, fired_rules = apply_rules(ctx, rules)

    return tally, winners, fired_rules


# ------------------------------------------------------------------
# Example execution
# ------------------------------------------------------------------

def _run(label, ctx):
    """Run advisor for a single scenario and print the tally report."""
    tally, winners, fired_rules = advise(ctx)
    print_tally_report(label, tally, winners, fired_rules)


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
