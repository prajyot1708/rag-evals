"""Offline eval metrics + CI gate."""

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids: return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)

def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, rid in enumerate(retrieved_ids, 1):
        if rid in relevant_ids: return 1 / i
    return 0.0

def faithfulness(answer: str, context: str) -> float:
    """Cheap proxy: fraction of answer content words present in context.
    Replace with LLM-judge in roadmap; keep interface same."""
    stop = {"the","a","is","are","of","to","in","and","for","on","with"}
    words = [w.strip(".,").lower() for w in answer.split() if w.lower() not in stop and len(w) > 2]
    if not words: return 0.0
    ctx = context.lower()
    return sum(1 for w in words if w in ctx) / len(words)

def ci_gate(metrics: dict, thresholds: dict) -> tuple[bool, list[str]]:
    failures = [f"{k}={metrics.get(k,0):.3f} < {v}" for k, v in thresholds.items() if metrics.get(k, 0) < v]
    return (not failures, failures)
