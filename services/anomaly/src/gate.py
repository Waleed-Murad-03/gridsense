"""Offline promotion policy for Anomaly ranking bundles."""

from math import isfinite

GATE_MARGIN = 0.02
MAX_CATEGORY_RECALL_DROP = 0.10
EXPECTED_METER_COUNT = 600


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def passes_gate(challenger_metrics, champion_metrics, baseline_metrics):
    """Return a verdict and actionable reasons from a frozen evaluation."""
    candidate = challenger_metrics
    reference = champion_metrics
    reasons = []
    if candidate.get("sufficient_holdout") is False:
        reasons.append("Quarterly evidence requires at least five confirmed and five negative scored holdout meters.")
    ap = candidate.get("average_precision")
    baseline = baseline_metrics.get("average_precision")
    if not (_number(ap) and _number(baseline) and ap > baseline):
        reasons.append("Average precision must exceed the robust peer baseline.")
    lo, hi = candidate.get("score_min"), candidate.get("score_max")
    if not (
        candidate.get("n_rows") == EXPECTED_METER_COUNT and candidate.get("n_null_scores") == 0
        and candidate.get("rank_unique") is True and _number(lo) and _number(hi) and 0 <= lo <= hi <= 1
    ):
        reasons.append("Expected 600 bounded scores and unique ranks with no null scores.")
    if reference is not None:
        for key in ("eval_split", "data_version"):
            if not candidate.get(key) or candidate[key] != reference.get(key):
                reasons.append(f"Challenger and champion must share {key}.")
        champion_ap, se = reference.get("average_precision"), candidate.get("paired_ap_se")
        if not (
            _number(ap) and _number(champion_ap) and _number(se) and se >= 0
            and ap - champion_ap + 1e-12 >= GATE_MARGIN and ap - champion_ap > se
        ):
            reasons.append("AP gain must be at least 0.02 and greater than one paired standard error.")
        for category, old in reference.get("category_recall", {}).items():
            new = candidate.get("category_recall", {}).get(category)
            if _number(old) and (not _number(new) or new < (1 - MAX_CATEGORY_RECALL_DROP) * old):
                reasons.append(f"{category} recall must retain at least 90% of the champion's recall.")
    return not reasons, reasons
