"""
Vector Index Advisor
====================
Orchestrator for the index decision engine (rule-based elimination with
tally scoring + base configuration synthesis).

Run:  python advisor.py
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "index_decision_engine"))

from index_rule_engine import (  # noqa: E402
    load_rules,
    apply_rules,
    build_recommendation,
    print_tally_report,
    validate_ctx,
)
from base_config_engine import (  # noqa: E402
    build_base_config_for_index,
    build_base_configs_for_candidates,
)


def advise(ctx: Dict[str, Any], rules_path=None) -> Dict[str, Any]:
    """
    Run full advisor flow:
    1) validate context
    2) apply all rules
    3) generate deterministic, explainable recommendation payload
    4) build base config(s) for winner and finalists
    """
    if rules_path is None:
        rules_path = ROOT / "index_decision_engine" / "index_rules.json"

    rules = load_rules(rules_path)
    validate_ctx(ctx)
    tally, winners, fired_rules = apply_rules(dict(ctx), rules)
    recommendation = build_recommendation(ctx, tally, winners, fired_rules, rules)
    primary = recommendation["primary_recommendation"]
    recommendation["base_config"] = build_base_config_for_index(primary, ctx)
    recommendation["candidate_base_configs"] = build_base_configs_for_candidates(
        recommendation["winners"], ctx
    )
    return recommendation


def _load_context_file(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


# ------------------------------------------------------------------
# Example execution
# ------------------------------------------------------------------

def _run(label, ctx):
    """Run advisor for a single scenario and print the tally report."""
    recommendation = advise(ctx)
    print_tally_report(
        label=label,
        tally=recommendation["elimination_tally"],
        winners=set(recommendation["winners"]),
        fired_rules=recommendation["fired_rules"],
        recommendation=recommendation,
    )


def main():
    parser = argparse.ArgumentParser(description="Vector Index Advisor")
    parser.add_argument(
        "--context-file",
        type=str,
        help="Path to JSON context payload for recommendation",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON output",
    )
    args = parser.parse_args()

    if args.context_file:
        ctx_path = Path(args.context_file)
        ctx = _load_context_file(ctx_path)
        recommendation = advise(ctx)
        if args.json:
            print(json.dumps(recommendation, indent=2))
        else:
            print_tally_report(
                label=f"Recommendation for {ctx_path.name}",
                tally=recommendation["elimination_tally"],
                winners=set(recommendation["winners"]),
                fired_rules=recommendation["fired_rules"],
                recommendation=recommendation,
            )
        return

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
