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

from index_rule_engine import load_rules, apply_rules          # noqa: E402
from heuristic_engine import synthesize_base_config             # noqa: E402


def advise(ctx, rules_path=None):
    """
    End-to-end advisor pipeline.

    1. Runs the rule engine to eliminate incompatible index types.
    2. Generates a base configuration for each surviving candidate.

    Returns:
        candidates   – set of remaining index types
        fired_rules  – list of rule IDs that fired
        configs      – dict mapping each candidate to its config
    """
    if rules_path is None:
        rules_path = ROOT / "index_decision_engine" / "index_rules.json"

    # Step 1 — Index type selection (rule engine)
    rules = load_rules(rules_path)
    candidates, fired_rules = apply_rules(ctx, rules)

    # Step 2 — Base config generation (heuristic engine)
    configs = {}
    for index_type in sorted(candidates):
        configs[index_type] = synthesize_base_config(ctx, index_type)

    return candidates, fired_rules, configs


# ------------------------------------------------------------------
# Pretty-print helper
# ------------------------------------------------------------------

def _print_report(candidates, fired_rules, configs):
    sep = "=" * 55

    print(sep)
    print("  INDEX DECISION  (rule engine)")
    print(sep)
    print(f"  Surviving candidates : {sorted(candidates)}")
    print(f"  Rules fired          : {len(fired_rules)}")
    for r in fired_rules:
        print(f"    - {r}")

    print()
    print(sep)
    print("  BASE CONFIGURATION  (heuristic engine)")
    print(sep)
    for idx_type, config in configs.items():
        print(f"\n  [{idx_type}]")
        for k, v in config.items():
            print(f"    {k:25s}: {v}")
    print()


# ------------------------------------------------------------------
# Example execution
# ------------------------------------------------------------------

def main():
    ctx = {
        "num_documents": 500_000_000,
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

        # Optional fields
        "memory_budget_gb": None,       # None = unknown
        "availability_sla": "normal",   # low | normal | strict
    }

    candidates, fired_rules, configs = advise(ctx)
    _print_report(candidates, fired_rules, configs)


if __name__ == "__main__":
    main()
