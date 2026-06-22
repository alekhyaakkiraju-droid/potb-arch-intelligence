"""WO-022 — Bias monitoring for ML-assisted recommendations."""
from collections import defaultdict


def compute_bias_metrics(predictions: list[dict]) -> dict:
    """
    Compute demographic parity and equalized odds deltas across groups.
    Each prediction: {group: str, outcome: bool, score: float}
    """
    if not predictions:
        return {"demographicParityDelta": 0.0, "equalizedOddsDelta": 0.0, "groupCounts": {}}

    groups: dict[str, list[dict]] = defaultdict(list)
    for p in predictions:
        groups[p.get("group", "unknown")].append(p)

    positive_rates = {}
    tpr_rates = {}
    for group, items in groups.items():
        positives = sum(1 for i in items if i.get("outcome"))
        positive_rates[group] = positives / len(items) if items else 0.0
        high_score = [i for i in items if i.get("score", 0) >= 0.5]
        tpr_rates[group] = (
            sum(1 for i in high_score if i.get("outcome")) / len(high_score)
            if high_score else 0.0
        )

    pr_values = list(positive_rates.values())
    tpr_values = list(tpr_rates.values())
    dp_delta = max(pr_values) - min(pr_values) if pr_values else 0.0
    eo_delta = max(tpr_values) - min(tpr_values) if tpr_values else 0.0

    return {
        "demographicParityDelta": round(dp_delta, 4),
        "equalizedOddsDelta": round(eo_delta, 4),
        "positiveRates": positive_rates,
        "groupCounts": {g: len(v) for g, v in groups.items()},
    }
