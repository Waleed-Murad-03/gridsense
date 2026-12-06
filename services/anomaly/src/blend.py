"""Nested selection and scoring for unsupervised/supervised rank blends."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import (
    BLEND_WEIGHTS,
    DEFAULT_SUPERVISED_WEIGHT,
    INDUSTRIAL_SUPERVISED_WEIGHT,
    RANDOM_SEED,
)
from models import SupervisedCVResult, _label_table, repeated_oof_supervised

UNSUPERVISED_RANK_COLUMNS = ("baseline_rank", "iforest_rank", "lof_rank")


@dataclass
class WeightSelection:
    selected_weight: float
    average_precision: dict[float, float]
    standard_error: dict[float, float]


@dataclass
class BlendCVResult:
    all_meter_scores: pd.DataFrame
    labelled_oof_scores: pd.DataFrame
    weight_selections: pd.DataFrame
    selected_deployment_weight: float
    weight_summary: pd.DataFrame
    supervised_cv: SupervisedCVResult


def average_unsupervised_ranks(scores: pd.DataFrame) -> pd.DataFrame:
    """Return U, the equal-weight mean of three within-category percentiles."""
    required = {"meter_id", "category", *UNSUPERVISED_RANK_COLUMNS}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"unsupervised scores are missing columns: {sorted(missing)}")
    if scores["meter_id"].astype(str).duplicated().any():
        raise ValueError("unsupervised scores must have one row per meter_id")
    ranks = scores.loc[:, UNSUPERVISED_RANK_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    if ranks.isna().any().any() or not ranks.ge(0).all().all() or not ranks.le(1).all().all():
        raise ValueError("unsupervised percentile ranks must be finite values in [0, 1]")
    result = scores[["meter_id", "category"]].copy()
    result["unsupervised_score"] = ranks.mean(axis=1)
    if "baseline_reasons" in scores:
        result["baseline_reasons"] = scores["baseline_reasons"].values
    return result


def _rank_supervised(scores: pd.DataFrame, score_column: str) -> pd.Series:
    if not {"meter_id", "category", score_column}.issubset(scores.columns):
        raise ValueError(f"supervised scores must contain {score_column}")
    result = pd.Series(np.nan, index=scores.index, dtype=float)
    for _, indices in scores.groupby("category", sort=False).groups.items():
        result.loc[indices] = scores.loc[indices, score_column].rank(
            method="average", pct=True
        )
    return result


def _effective_weight(category: pd.Series, weight: float) -> np.ndarray:
    return np.where(
        category.astype(str).eq("industrial"),
        INDUSTRIAL_SUPERVISED_WEIGHT,
        weight,
    )


def blend_scores(
    unsupervised_scores: pd.DataFrame,
    supervised_scores: pd.DataFrame,
    *,
    weight: float = DEFAULT_SUPERVISED_WEIGHT,
    supervised_column: str = "logistic_probability",
) -> pd.DataFrame:
    """Blend U with category-ranked supervised scores and rank all meters."""
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    unsupervised = average_unsupervised_ranks(unsupervised_scores)
    supervised = supervised_scores[["meter_id", "category", supervised_column]].copy()
    if supervised["meter_id"].astype(str).duplicated().any():
        raise ValueError("supervised scores must have one row per meter_id")
    supervised["meter_id"] = supervised["meter_id"].astype(str)
    supervised["supervised_rank"] = _rank_supervised(supervised, supervised_column)
    merged = unsupervised.merge(
        supervised[["meter_id", "category", supervised_column, "supervised_rank"]],
        on=["meter_id", "category"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(unsupervised):
        raise ValueError("unsupervised and supervised scores must cover the same meters")
    effective = _effective_weight(merged["category"], weight)
    merged["supervised_weight"] = effective
    merged["score"] = (
        (1 - effective) * merged["unsupervised_score"]
        + effective * merged["supervised_rank"]
    )
    if not merged["score"].between(0, 1).all():
        raise RuntimeError("blended scores must be in [0, 1]")
    merged = merged.sort_values(
        ["score", "meter_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    merged["rank"] = np.arange(1, len(merged) + 1)
    return merged


def _paired_bootstrap_standard_error(
    labels: np.ndarray,
    candidate: np.ndarray,
    default: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> float:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if not len(positive) or not len(negative):
        raise ValueError("weight selection requires both label classes")
    rng = np.random.default_rng(seed)
    deltas = np.empty(samples, dtype=float)
    for i in range(samples):
        sample = np.concatenate(
            [
                rng.choice(positive, size=len(positive), replace=True),
                rng.choice(negative, size=len(negative), replace=True),
            ]
        )
        deltas[i] = average_precision_score(
            labels[sample], candidate[sample]
        ) - average_precision_score(labels[sample], default[sample])
    return float(deltas.std(ddof=1))


def select_blend_weight(
    inner_all_meter_scores: pd.DataFrame,
    training_labels: pd.DataFrame,
    unsupervised_scores: pd.DataFrame,
    *,
    candidate_weights: tuple[float, ...] = BLEND_WEIGHTS,
    default_weight: float = DEFAULT_SUPERVISED_WEIGHT,
    bootstrap_samples: int = 300,
    seed: int = RANDOM_SEED,
) -> WeightSelection:
    """Choose a blend weight from pooled inner OOF AP with a paired 1-SE rule.

    The AP is computed once over the pooled inner OOF label predictions, never
    averaged from single folds. A stratified paired bootstrap estimates the
    candidate-vs-default standard error while preserving the number of cases
    and controls.
    """
    if default_weight not in candidate_weights:
        raise ValueError("default_weight must be one of candidate_weights")
    if bootstrap_samples < 2:
        raise ValueError("bootstrap_samples must be at least two")
    rank_column = "logistic_probability"
    ranks = inner_all_meter_scores.copy()
    if "repeat" in ranks:
        repeats = ranks["repeat"].unique()
        if len(repeats) != 1:
            raise ValueError("inner_all_meter_scores must contain one repeat")
    ranks["supervised_rank"] = _rank_supervised(ranks, rank_column)
    unsupervised = average_unsupervised_ranks(unsupervised_scores)
    ranks = ranks.merge(
        unsupervised, on=["meter_id", "category"], how="inner", validate="one_to_one"
    )
    labels = _label_table(training_labels)
    evaluation = labels.merge(
        ranks[["meter_id", "category", "unsupervised_score", "supervised_rank"]],
        on="meter_id",
        how="inner",
        validate="one_to_one",
    )
    if len(evaluation) != len(labels):
        raise ValueError("some training labels are absent from inner OOF scores")
    y = evaluation["label"].to_numpy(dtype=int)
    if np.bincount(y, minlength=2).min() < 1:
        raise ValueError("weight selection requires both label classes")

    blend_values: dict[float, np.ndarray] = {}
    average_precision: dict[float, float] = {}
    for weight in candidate_weights:
        effective = _effective_weight(evaluation["category"], weight)
        blend = (
            (1 - effective) * evaluation["unsupervised_score"].to_numpy()
            + effective * evaluation["supervised_rank"].to_numpy()
        )
        blend_values[weight] = blend
        average_precision[weight] = float(average_precision_score(y, blend))

    default_scores = blend_values[default_weight]
    standard_error = {
        weight: (
            0.0
            if weight == default_weight
            else _paired_bootstrap_standard_error(
                y,
                blend_values[weight],
                default_scores,
                samples=bootstrap_samples,
                seed=seed,
            )
        )
        for weight in candidate_weights
    }
    eligible = [
        weight
        for weight in candidate_weights
        if weight != default_weight
        and average_precision[weight] - average_precision[default_weight]
        > standard_error[weight]
    ]
    selected = (
        max(eligible, key=lambda value: (average_precision[value], -abs(value - default_weight)))
        if eligible
        else default_weight
    )
    return WeightSelection(selected, average_precision, standard_error)


def choose_deployment_weight(
    selections: pd.DataFrame,
    *,
    candidate_weights: tuple[float, ...] = BLEND_WEIGHTS,
    default_weight: float = DEFAULT_SUPERVISED_WEIGHT,
) -> tuple[float, pd.DataFrame]:
    """Use repeat-level paired differences and a one-SE default-preserving rule."""
    if selections.empty or "repeat" not in selections:
        raise ValueError("weight selections must contain repeat-level rows")
    ap_columns = {weight: f"ap_{weight:g}" for weight in candidate_weights}
    missing = set(ap_columns.values()) - set(selections.columns)
    if missing:
        raise ValueError(f"weight selections are missing columns: {sorted(missing)}")
    repeat_scores = selections.groupby("repeat")[
        list(ap_columns.values())
    ].mean()
    rows = []
    default_column = ap_columns[default_weight]
    default_mean = float(repeat_scores[default_column].mean())
    eligible: list[tuple[float, float]] = []
    for weight, column in ap_columns.items():
        if weight == default_weight:
            delta_mean, standard_error = 0.0, 0.0
        else:
            delta = repeat_scores[column] - repeat_scores[default_column]
            delta_mean = float(delta.mean())
            standard_error = float(
                delta.std(ddof=1) / sqrt(len(delta)) if len(delta) > 1 else 0.0
            )
            if delta_mean > standard_error:
                eligible.append((weight, float(repeat_scores[column].mean())))
        rows.append(
            {
                "weight": weight,
                "mean_inner_ap": float(repeat_scores[column].mean()),
                "mean_delta_vs_default": delta_mean,
                "standard_error": standard_error,
            }
        )
    selected = (
        max(eligible, key=lambda item: (item[1], -abs(item[0] - default_weight)))[0]
        if eligible
        else default_weight
    )
    summary = pd.DataFrame(rows)
    summary["selected_for_deployment"] = summary["weight"].eq(selected)
    summary.attrs["default_mean_inner_ap"] = default_mean
    return float(selected), summary


def nested_blend_cv(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    unsupervised_scores: pd.DataFrame,
    *,
    n_splits: int = 5,
    n_repeats: int = 20,
    seed: int = RANDOM_SEED,
    forest_estimators: int = 500,
    inner_splits: int = 3,
    bootstrap_samples: int = 300,
) -> BlendCVResult:
    """Evaluate nested weight selection with held-out outer-fold blend scores."""
    outer = repeated_oof_supervised(
        features,
        labels,
        n_splits=n_splits,
        n_repeats=n_repeats,
        seed=seed,
        forest_estimators=forest_estimators,
    )
    label_table = _label_table(labels)
    outer_blends: list[pd.DataFrame] = []
    oof_blends: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []

    for (repeat, fold), held_out in outer.labelled_oof_scores.groupby(
        ["repeat", "fold"], sort=True
    ):
        held_out_ids = set(held_out["meter_id"].astype(str))
        training_labels = label_table.loc[
            ~label_table["meter_id"].isin(held_out_ids), ["meter_id", "label"]
        ]
        inner = repeated_oof_supervised(
            features,
            training_labels,
            n_splits=inner_splits,
            n_repeats=1,
            seed=seed,
            fit_forest=False,
        )
        selected = select_blend_weight(
            inner.all_meter_scores,
            training_labels,
            unsupervised_scores,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        outer_scores = outer.outer_fold_scores.loc[
            outer.outer_fold_scores["repeat"].eq(repeat)
            & outer.outer_fold_scores["fold"].eq(fold)
        ]
        blended = blend_scores(
            unsupervised_scores,
            outer_scores,
            weight=selected.selected_weight,
        )
        blended["repeat"] = repeat
        blended["fold"] = fold
        blended["selected_weight"] = selected.selected_weight
        outer_blends.append(blended)
        held_out_blend = blended.loc[blended["meter_id"].isin(held_out_ids)].merge(
            label_table, on="meter_id", how="left", validate="one_to_one"
        )
        oof_blends.append(held_out_blend)
        selection_row: dict[str, object] = {
            "repeat": int(repeat),
            "fold": int(fold),
            "selected_weight": selected.selected_weight,
        }
        for weight in BLEND_WEIGHTS:
            selection_row[f"ap_{weight:g}"] = selected.average_precision[weight]
            selection_row[f"se_{weight:g}"] = selected.standard_error[weight]
        selection_rows.append(selection_row)

    outer_frame = pd.concat(outer_blends, ignore_index=True)
    oof_frame = pd.concat(oof_blends, ignore_index=True)
    repeat_rows: list[pd.DataFrame] = []
    for repeat, group in outer_frame.groupby("repeat", sort=True):
        mean_scores = (
            group.groupby(["meter_id", "category"], as_index=False)
            .agg(
                score=("score", "mean"),
                supervised_weight=("supervised_weight", "mean"),
            )
        )
        oof_repeat = oof_frame.loc[oof_frame["repeat"].eq(repeat)].set_index("meter_id")
        replacements = oof_repeat["score"]
        mean_scores["score"] = mean_scores["score"].where(
            ~mean_scores["meter_id"].isin(replacements.index),
            mean_scores["meter_id"].map(replacements),
        )
        mean_scores["supervised_weight"] = mean_scores["supervised_weight"].where(
            ~mean_scores["meter_id"].isin(replacements.index),
            mean_scores["meter_id"].map(oof_repeat["supervised_weight"]),
        )
        mean_scores["repeat"] = repeat
        mean_scores["is_labelled_oof"] = mean_scores["meter_id"].isin(replacements.index)
        repeat_rows.append(mean_scores)

    weight_selections = pd.DataFrame(selection_rows)
    deployment_weight, weight_summary = choose_deployment_weight(weight_selections)
    return BlendCVResult(
        all_meter_scores=pd.concat(repeat_rows, ignore_index=True),
        labelled_oof_scores=oof_frame.reset_index(drop=True),
        weight_selections=weight_selections,
        selected_deployment_weight=deployment_weight,
        weight_summary=weight_summary,
        supervised_cv=outer,
    )
