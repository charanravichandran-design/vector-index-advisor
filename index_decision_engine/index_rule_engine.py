import json
from pathlib import Path

ALL_INDEXES = ["hyperscale", "composite", "search", "hybrid"]

REQUIRED_CTX_FIELDS = {
    "num_documents": int,
    "projected_num_documents": int,
    "embedding_dim": int,
    "similarity_metric": str,
    "needs_semantic_search": bool,
    "needs_text_search": bool,
    "filters_required": bool,
    "pure_semantic_search": bool,
    "selectivity": (int, float),
    "recall_priority": str,
    "update_rate_per_sec": (int, float),
    "query_rate_qps": (int, float),
    "latency_slo_p50_ms": (int, float),
    "latency_slo_p95_ms": (int, float),
}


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


def validate_ctx(ctx):
    missing = [name for name in REQUIRED_CTX_FIELDS if name not in ctx]
    if missing:
        raise ValueError(f"Missing required context fields: {', '.join(missing)}")

    wrong_type = []
    for field, expected_type in REQUIRED_CTX_FIELDS.items():
        if not isinstance(ctx[field], expected_type):
            wrong_type.append(field)
    if wrong_type:
        raise TypeError(
            "Invalid field types for: "
            + ", ".join(wrong_type)
            + ". Check your context payload."
        )

    if ctx["num_documents"] < 0 or ctx["projected_num_documents"] < 0:
        raise ValueError("Document counts must be >= 0")
    if ctx["embedding_dim"] <= 0:
        raise ValueError("embedding_dim must be > 0")
    if not 0 <= float(ctx["selectivity"]) <= 1:
        raise ValueError("selectivity must be between 0 and 1")
    if float(ctx["latency_slo_p50_ms"]) <= 0 or float(ctx["latency_slo_p95_ms"]) <= 0:
        raise ValueError("Latency SLO values must be > 0")
    if float(ctx["query_rate_qps"]) < 0 or float(ctx["update_rate_per_sec"]) < 0:
        raise ValueError("query_rate_qps and update_rate_per_sec must be >= 0")

    recall_priority = ctx["recall_priority"].lower().replace(" ", "_")
    if recall_priority not in {"low", "medium", "high", "very_high"}:
        raise ValueError("recall_priority must be one of: low, medium, high, very_high")


def _tie_break_priority(ctx):
    """Return deterministic ranking order when elimination tally ties."""
    needs_text = ctx.get("needs_text_search", False)
    needs_semantic = ctx.get("needs_semantic_search", False)
    filters_required = ctx.get("filters_required", False)
    selectivity = float(ctx.get("selectivity", 0))

    if needs_text and not needs_semantic:
        return ["search", "hybrid", "composite", "hyperscale"]
    if needs_text and needs_semantic:
        return ["hybrid", "search", "composite", "hyperscale"]
    if filters_required and selectivity < 0.2:
        return ["composite", "hyperscale", "hybrid", "search"]
    return ["hyperscale", "composite", "hybrid", "search"]


def build_recommendation(ctx, tally, winners, fired_rules, rules):
    """Build explainable recommendation payload from rule outcomes."""
    rules_by_id = {r["id"]: r for r in rules if "id" in r}
    priority = _tie_break_priority(ctx)
    primary = next((idx for idx in priority if idx in winners), sorted(winners)[0])

    fired_rule_details = []
    for rule_id in fired_rules:
        rule = rules_by_id.get(rule_id, {})
        fired_rule_details.append(
            {
                "id": rule_id,
                "phase": rule.get("phase"),
                "description": rule.get("description"),
            }
        )

    return {
        "primary_recommendation": primary,
        "winners": sorted(winners),
        "elimination_tally": tally,
        "fired_rules": fired_rules,
        "fired_rule_details": fired_rule_details,
    }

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
                if action["index"] not in tally:
                    raise ValueError(
                        f"Rule {rule['id']} refers to unknown index: {action['index']}"
                    )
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
def _print_kv_table(title, data, key_col="Parameter", value_col="Value"):
    """Print a compact key/value table with aligned columns."""
    if not isinstance(data, dict) or not data:
        return
    print(f"\n  {title}")
    thin = "-" * 65
    width = max(len(key_col), max(len(str(k)) for k in data.keys()))
    print(f"  {key_col:<{width}}   {value_col}")
    print(f"  {thin[2:]}")
    for key, value in data.items():
        print(f"  {str(key):<{width}}   {value}")


def _print_config_with_tradeoffs(title, config, tradeoff):
    """Print config and rationale side-by-side in a clean table."""
    if not isinstance(config, dict) or not config:
        return
    print(f"\n  {title}")
    thin = "-" * 120
    param_col = "Parameter"
    value_col = "Value"
    why_col = "Rationale"
    width = max(len(param_col), max(len(str(k)) for k in config.keys()))
    print(f"  {param_col:<{width}}   {value_col:<24}   {why_col}")
    print(f"  {thin[2:]}")
    for key, value in config.items():
        reason = ""
        if isinstance(tradeoff, dict):
            reason = tradeoff.get(key, "")
        print(f"  {str(key):<{width}}   {str(value):<24}   {reason}")


def print_tally_report(label, tally, winners, fired_rules, recommendation=None):
    """Pretty-print the full elimination tally for a scenario."""
    sep = "=" * 65
    thin = "-" * 65

    print(f"\n{sep}")
    print(f"  SCENARIO: {label}")
    print(sep)

    # Sort indexes: winners first, then by elimination count
    sorted_indexes = sorted(tally.keys(),
                            key=lambda idx: (len(tally[idx]), idx))

    print("\n  PHASE 1 — Index Type Decision")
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
    if recommendation:
        print(f"  Primary recommendation: {recommendation['primary_recommendation']}")
        print("\n  PHASE 2 — Base Configuration Engine")
        base_cfg = recommendation.get("base_config", {})
        if base_cfg:
            print(f"  Index type: {base_cfg.get('index_type')}")
            signals = base_cfg.get("signals", {})
            _print_kv_table("Signals used:", signals, key_col="Signal", value_col="Bucket")

            config = base_cfg.get("config", {})
            tradeoff = base_cfg.get("tradeoff_report", {})
            if base_cfg.get("index_type") == "hybrid":
                hs_cfg = config.get("hyperscale", {})
                hs_tr = tradeoff.get("hyperscale", {}) if isinstance(tradeoff, dict) else {}
                se_cfg = config.get("search", {})
                se_tr = tradeoff.get("search", {}) if isinstance(tradeoff, dict) else {}
                _print_config_with_tradeoffs(
                    "Hyperscale config (hybrid):",
                    hs_cfg,
                    hs_tr,
                )
                _print_config_with_tradeoffs(
                    "Search config (hybrid):",
                    se_cfg,
                    se_tr,
                )
            else:
                _print_config_with_tradeoffs("Primary config:", config, tradeoff)

            candidate_cfgs = recommendation.get("candidate_base_configs", {})
            if isinstance(candidate_cfgs, dict) and len(candidate_cfgs) > 1:
                print(
                    f"\n  Additional winner configs available for: {sorted(candidate_cfgs.keys())}"
                )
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
