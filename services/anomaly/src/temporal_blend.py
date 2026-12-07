"""Choose supervised weights from paired, forward-in-time evaluations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import BLEND_WEIGHTS, RANDOM_SEED
from features import IST

CHALLENGER_K_VALUES = (12, 20, 25)
DEFAULT_INSPECTION_CAPACITY = 20


@dataclass(frozen=True)
class BlendFold:
    cutoff: date
    end: date
    # Indexed by meter_id, one score column per numeric weight.
    ranking: pd.DataFrame
    inspections: pd.DataFrame


def _evidence(
    folds: list[tuple[BlendFold, float]], available_at: date, samples: int,
    capacities: tuple[int, ...],
) -> dict:
    """Keep meter-level bootstrap draws paired between blend and zero weight."""
    observed = []
    counts = dict.fromkeys(capacities, 0)
    baseline_counts = dict.fromkeys(capacities, 0)
    completed = dict.fromkeys(capacities, 0)
    cutoff = pd.Timestamp(available_at, tz=IST) + pd.Timedelta(days=1)
    for fold, weight in folds:
        labels = fold.inspections
        recorded = pd.to_datetime(labels["created_at"], utc=True, format="mixed")
        known = recorded.lt(cutoff) | (recorded.isna() & labels["source"].eq("legacy_csv"))
        labels = labels.loc[known & labels["meter_id"].isin(fold.ranking.index)]
        if labels.empty:
            continue
        observed.append(labels[["meter_id", "label"]].assign(
            candidate=labels["meter_id"].map(fold.ranking[weight]),
            baseline=labels["meter_id"].map(fold.ranking[0.0]),
        ))
        confirmed = set(labels.loc[labels["label"].eq(1), "meter_id"])
        for k in capacities:
            if len(fold.ranking) >= k:
                for column, target in ((weight, counts), (0.0, baseline_counts)):
                    top = fold.ranking[column].sort_values(ascending=False, kind="stable").head(k)
                    target[k] += len(confirmed.intersection(top.index))
                completed[k] += 1
    evidence = {
        "scored_windows": len(observed),
        "confirmed_hits": counts,
        "zero_weight_hits": baseline_counts,
        "windows_at_capacity": completed,
        "average_precision": None,
        "zero_weight_average_precision": None,
        "paired_standard_error": None,
        "enough_evidence": False,
    }
    if len(observed) < 2:
        return evidence
    data = pd.concat(observed, ignore_index=True)
    distinct = data.groupby("label")["meter_id"].nunique().reindex([0, 1], fill_value=0)
    if distinct.min() < 5:
        return evidence
    y = data["label"].to_numpy()
    predictions = data["candidate"].to_numpy()
    zero = data["baseline"].to_numpy()
    groups = tuple(data.groupby("meter_id", sort=True).indices.values())
    rng = np.random.default_rng(RANDOM_SEED)
    differences = []
    for _ in range(samples):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if np.unique(y[idx]).size == 2:
            differences.append(
                average_precision_score(y[idx], predictions[idx]) - average_precision_score(y[idx], zero[idx])
            )
    if len(differences) < 2:
        return evidence
    return {
        **evidence,
        "average_precision": float(average_precision_score(y, predictions)),
        "zero_weight_average_precision": float(average_precision_score(y, zero)),
        "paired_standard_error": float(np.std(differences, ddof=1)),
        "enough_evidence": True,
    }


def _passes(metrics: dict, inspection_capacity: int) -> bool:
    return (
        metrics["enough_evidence"]
        and metrics["windows_at_capacity"][inspection_capacity] >= 2
        and metrics["confirmed_hits"][inspection_capacity] >= metrics["zero_weight_hits"][inspection_capacity]
        and metrics["average_precision"] - metrics["zero_weight_average_precision"] > metrics["paired_standard_error"]
    )


def _trial_weights(
    folds: list[BlendFold], available_at: date, samples: int,
    capacities: tuple[int, ...], inspection_capacity: int,
) -> tuple[float, dict]:
    trials = {
        weight: _evidence([(fold, weight) for fold in folds], available_at, samples, capacities)
        for weight in BLEND_WEIGHTS
    }
    selected = next(
        (weight for weight in sorted(trials) if weight and _passes(trials[weight], inspection_capacity)),
        0.0,
    )
    return selected, trials


def select_temporal_blend(
    folds: list[BlendFold], available_at: date, *,
    inspection_capacity: int = DEFAULT_INSPECTION_CAPACITY, samples: int = 100,
) -> dict:
    """Test inner choices on later windows before allowing a positive weight."""
    capacities = tuple(sorted(set(CHALLENGER_K_VALUES) | {inspection_capacity}))
    folds = sorted(
        (fold for fold in folds if fold.end <= available_at), key=lambda fold: fold.cutoff
    )
    proposed, trials = _trial_weights(folds, available_at, samples, capacities, inspection_capacity)
    outer = []
    decisions = []
    for fold in folds:
        earlier = [item for item in folds if item.end <= fold.cutoff]
        if len(earlier) < 2:
            continue
        weight, _ = _trial_weights(earlier, fold.cutoff, samples, capacities, inspection_capacity)
        outer.append((fold, weight))
        decisions.append({
            "cutoff": fold.cutoff.isoformat(), "end": fold.end.isoformat(),
            "inner_windows": len(earlier), "selected_weight": weight,
        })
    outer_metrics = _evidence(outer, available_at, samples, capacities)
    selected = proposed if proposed and _passes(outer_metrics, inspection_capacity) else 0.0
    if selected:
        reason = f"positive_weight_improved_ap_and_preserved_top_{inspection_capacity}_hits"
    elif not trials[0.0]["enough_evidence"]:
        reason = "insufficient_rolling_evidence"
    elif not proposed:
        reason = "no_positive_weight_beats_zero"
    else:
        reason = "nested_outer_evidence_did_not_support_a_positive_weight"
    return {
        "selected_weight": selected, "proposed_weight": proposed, "reason": reason,
        "inspection_capacity": inspection_capacity,
        "trials": [{"weight": weight, **metrics} for weight, metrics in trials.items()],
        "outer_decisions": decisions, "outer_evidence": outer_metrics,
    }
