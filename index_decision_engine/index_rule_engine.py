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
    candidates = {"hyperscale", "composite", "search"}
    fired_rules = []

    for rule in rules:
        if not evaluate_condition(ctx, rule["condition"]):
            continue

        actions = rule.get("actions", [])
        if "action" in rule:
            actions = [rule["action"]]

        for action in actions:
            if action["type"] == "eliminate":
                candidates.discard(action["index"])
                fired_rules.append(rule["id"])
            elif action["type"] == "set_field":
                ctx[action["field"]] = action["value"]
                fired_rules.append(rule["id"])
            
            if len(candidates) == 1:
                break
    return candidates, fired_rules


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
def main():
    # Example ctx
    ctx = {
        "num_documents": 50000000,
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
        "latency_slo_p95_ms": 120
    }

    # Load rules
    print(Path(__file__))
    rules_path = Path(__file__).parent / "index_rules.json"
    rules = load_rules(rules_path)

    # Apply rules
    candidates, fired_rules = apply_rules(ctx, rules)

    # Output
    print("Final candidates:", candidates)
    print("Fired rules:")
    for rule_id in fired_rules:
        print(" -", rule_id)


if __name__ == "__main__":
    main()
