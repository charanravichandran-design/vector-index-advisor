import json
from pathlib import Path


# -------------------------------
# Operator dispatch table
# -------------------------------
OPERATORS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<":  lambda a, b: a < b,
    ">":  lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}


# -------------------------------
# Rule engine
# -------------------------------
def evaluate_condition(ctx, condition):
    # AND
    if "all" in condition:
        return all(evaluate_condition(ctx, c) for c in condition["all"])

    # OR
    if "any" in condition:
        return any(evaluate_condition(ctx, c) for c in condition["any"])

    # NOT: invert a single sub-condition
    if "not" in condition:
        return not evaluate_condition(ctx, condition["not"])

    # Leaf condition: single field check (existing logic)
    field = condition["field"]
    if field not in ctx:
        return False  # missing field => condition not met
    op = condition["operator"]
    if op not in OPERATORS:
        raise ValueError(f"Unsupported operator: {op}")
    return OPERATORS[op](ctx[field], condition["value"])

def apply_rules(ctx, rules):
    """
    Run ALL rules and build an elimination tally for each index type.

    Every rule runs (no early exit) so we get a complete picture of how
    many rules voted against each index and which ones.  The index(es)
    with the fewest elimination votes win.

    Returns:
        tally      – dict mapping each index type to the list of rule IDs
                     that eliminated it, e.g.
                     {"hyperscale": ["rule_a"], "search": ["rule_b", "rule_c"], ...}
        winners    – set of index types with the minimum elimination count
        fired_rules – flat list of all rule IDs that fired (in order)
    """
    ALL_INDEXES = ["hyperscale", "composite", "search", "hybrid"]

    # tally: index → [list of rule IDs that voted to eliminate it]
    tally = {idx: [] for idx in ALL_INDEXES}
    fired_rules = []

    for rule in rules:
        # Skip comment/separator entries (no condition key)
        if "condition" not in rule:
            continue

        if not evaluate_condition(ctx, rule["condition"]):
            continue

        # Support both single "action" and list "actions"
        actions = rule.get("actions", [])
        if "action" in rule:
            actions = [rule["action"]]

        rule_had_effect = False
        for action in actions:
            if action["type"] == "eliminate":
                tally[action["index"]].append(rule["id"])
                rule_had_effect = True
            elif action["type"] == "set_field":
                ctx[action["field"]] = action["value"]
                rule_had_effect = True

        if rule_had_effect:
            fired_rules.append(rule["id"])

    # Winner(s) = index(es) with the fewest eliminations
    min_eliminations = min(len(v) for v in tally.values())
    winners = {idx for idx, votes in tally.items()
               if len(votes) == min_eliminations}

    return tally, winners, fired_rules


# -------------------------------
# Load rules.json
# -------------------------------
def load_rules(path: str):
    with open(path, "r") as f:
        data = json.load(f)

    if "rules" not in data:
        raise ValueError("rules.json must contain a top-level 'rules' key")

    return data["rules"]


# -------------------------------
# Example execution
# -------------------------------
def print_tally_report(label, tally, winners, fired_rules):
    """Pretty-print the full elimination tally for a scenario."""
    sep = "=" * 65
    thin = "-" * 65

    print(f"\n{sep}")
    print(f"  SCENARIO: {label}")
    print(sep)

    # Sort indexes: winners first, then by elimination count
    sorted_indexes = sorted(tally.keys(),
                            key=lambda idx: (len(tally[idx]), idx))

    print(f"\n  {'Index':<14} {'Eliminations':>13}   Eliminated by")
    print(f"  {thin[2:]}")
    for idx in sorted_indexes:
        votes = tally[idx]
        count = len(votes)
        marker = " ★" if idx in winners else ""
        if count == 0:
            print(f"  {idx:<14} {count:>13}   (none){marker}")
        else:
            # First rule on the same line
            print(f"  {idx:<14} {count:>13}   {votes[0]}{marker}")
            # Remaining rules indented
            for rule_id in votes[1:]:
                print(f"  {'':<14} {'':>13}   {rule_id}")

    print(f"\n  Winner(s): {sorted(winners)}")
    print(f"  Total rules fired: {len(fired_rules)}")
    print()


def _run_scenario(label, ctx):
    """Helper to run a single scenario and print results."""
    rules_path = Path(__file__).parent / "index_rules.json"
    rules = load_rules(rules_path)
    tally, winners, fired_rules = apply_rules(ctx, rules)
    print_tally_report(label, tally, winners, fired_rules)


def main():
    # Scenario 1 — Hybrid path: needs FTS + semantic, large scale, growing fast
    # Expected outcome: hybrid (search eliminated by scale/growth, but FTS needed)
    _run_scenario("Large-scale FTS + semantic (hybrid path)", {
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
    })

    # Scenario 2 — Migration guard: small now, big projected, needs FTS
    # Expected outcome: hybrid (search eliminated by migration guard)
    _run_scenario("Migration guard (small now, growing fast)", {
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
    })

    # Scenario 3 — Pure text search, moderate scale
    # Expected outcome: search only
    _run_scenario("Pure text search (FTS only)", {
        "num_documents": 50_000_000,
        "projected_num_documents": 50_000_000,
        "embedding_dim": 768,
        "similarity_metric": "cosine",

        "needs_semantic_search": False,
        "needs_text_search": True,

        "filters_required": True,
        "pure_semantic_search": False,
        "selectivity": 0.3,

        "recall_priority": "high",
        "update_rate_per_sec": 25,
        "query_rate_qps": 300,

        "latency_slo_p50_ms": 40,
        "latency_slo_p95_ms": 120,
    })


if __name__ == "__main__":
    main()
