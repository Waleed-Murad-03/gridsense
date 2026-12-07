"""Pooled repeated-CV ranking metrics and operational error analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import K_VALUES, RANDOM_EXPLORATION_COUNT, RANDOM_SEED
from blend import average_unsupervised_ranks
from models import _label_table

UNSUPERVISED_COLUMNS = {
    "baseline": "baseline_rank",
    "isolation_forest": "iforest_rank",
    "lof": "lof_rank",
}
SUPERVISED_COLUMNS = {
    "logistic": "logistic_probability",
    "random_forest": "forest_probability",
}


@dataclass
class EvaluationReport:
    labelled_per_repeat: pd.DataFrame
    labelled_summary: pd.DataFrame
    positive_rank_summary: pd.DataFrame
    all600_per_repeat: pd.DataFrame
    all600_summary: pd.DataFrame


def _rank_by_category(frame: pd.DataFrame, score_column: str) -> pd.Series:
    ranks = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, indices in frame.groupby("category", sort=False).groups.items():
        ranks.loc[indices] = frame.loc[indices, score_column].rank(
            method="average", pct=True
        )
    return ranks


def _summary(per_repeat: pd.DataFrame, metric_columns: list[str]) -> pd.DataFrame:
    summary = per_repeat.groupby("model")[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def _ordered(frame: pd.DataFrame, score_column: str) -> pd.DataFrame:
    return frame.sort_values(
        [score_column, "meter_id"], ascending=[False, True], kind="stable"
    )


def evaluate_models(
    features: pd.DataFrame,
    unsupervised_scores: pd.DataFrame,
    supervised_all_meter_scores: pd.DataFrame,
    blend_all_meter_scores: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    k_values: tuple[int, ...] = K_VALUES,
) -> EvaluationReport:
    """Evaluate every model using pooled OOF predictions once per repeat.

    Labelled-view ROC-AUC, average precision, AP lift, and positive ranks use
    all 84 OOF predictions in a repeat. All-600 top-k metrics treat every
    non-confirmed meter, including never-inspected meters, as normal.
    """
    label_table = _label_table(labels)
    category_table = features[["meter_id", "category"]].copy()
    if category_table["meter_id"].astype(str).duplicated().any():
        raise ValueError("features must have one row per meter_id")
    category_table["meter_id"] = category_table["meter_id"].astype(str)
    label_table = label_table.merge(
        category_table, on="meter_id", how="inner", validate="one_to_one"
    )
    if len(label_table) != len(labels):
        raise ValueError("some labelled meter_ids are absent from features")
    y_labelled = label_table.set_index("meter_id")["label"]
    if y_labelled.nunique() != 2:
        raise ValueError("evaluation requires both label classes")
    base_rate_labelled = float(y_labelled.mean())

    if len(unsupervised_scores) != len(features):
        raise ValueError("unsupervised scores must cover all meters")
    repeat_values = sorted(
        set(supervised_all_meter_scores["repeat"].unique())
        & set(blend_all_meter_scores["repeat"].unique())
    )
    if not repeat_values:
        raise ValueError("supervised and blend scores need shared repeat values")
    model_scores: dict[tuple[int, str], pd.Series] = {}
    labelled_rows: list[dict[str, object]] = []
    rank_rows: list[dict[str, object]] = []

    for model, column in UNSUPERVISED_COLUMNS.items():
        values = unsupervised_scores.set_index("meter_id")[column]
        for repeat in repeat_values:
            model_scores[(repeat, model)] = values

    for repeat in repeat_values:
        supervised = supervised_all_meter_scores.loc[
            supervised_all_meter_scores["repeat"].eq(repeat)
        ].copy()
        blend = blend_all_meter_scores.loc[
            blend_all_meter_scores["repeat"].eq(repeat)
        ].copy()
        if supervised["meter_id"].astype(str).nunique() != len(features):
            raise ValueError(f"supervised repeat {repeat} does not cover all meters")
        if blend["meter_id"].astype(str).nunique() != len(features):
            raise ValueError(f"blend repeat {repeat} does not cover all meters")
        for model, column in SUPERVISED_COLUMNS.items():
            supervised[f"{model}_rank"] = _rank_by_category(supervised, column)
            model_scores[(repeat, model)] = supervised.set_index("meter_id")[
                f"{model}_rank"
            ]
        model_scores[(repeat, "blend")] = blend.set_index("meter_id")["score"]

        for model in (*UNSUPERVISED_COLUMNS, *SUPERVISED_COLUMNS, "blend"):
            scores = model_scores[(repeat, model)].reindex(y_labelled.index)
            if scores.isna().any():
                raise ValueError(f"{model} has missing labelled scores in repeat {repeat}")
            y = y_labelled.to_numpy(dtype=int)
            values = scores.to_numpy(dtype=float)
            ap = float(average_precision_score(y, values))
            top10 = _ordered(
                pd.DataFrame({"meter_id": y_labelled.index, "score": values}),
                "score",
            ).head(10)
            top10_hits = int(y_labelled.loc[top10["meter_id"]].sum())
            labelled_rows.append(
                {
                    "repeat": repeat,
                    "model": model,
                    "roc_auc": float(roc_auc_score(y, values)),
                    "pr_auc": ap,
                    "pr_auc_lift": ap / base_rate_labelled,
                    "lift_at_10": (top10_hits / 10) / base_rate_labelled,
                }
            )
            ranks = scores.rank(method="min", ascending=False)
            for meter_id in y_labelled.index[y_labelled.eq(1)]:
                rank_rows.append(
                    {
                        "repeat": repeat,
                        "model": model,
                        "meter_id": meter_id,
                        "rank_among_labelled": float(ranks.loc[meter_id]),
                    }
                )

    labelled_per_repeat = pd.DataFrame(labelled_rows)
    labelled_summary = _summary(
        labelled_per_repeat, ["roc_auc", "pr_auc", "pr_auc_lift", "lift_at_10"]
    )
    ranks = pd.DataFrame(rank_rows)
    positive_rank_summary = (
        ranks.groupby(["model", "meter_id"])["rank_among_labelled"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "rank_mean", "std": "rank_std"})
        .reset_index()
    )

    all_ids = category_table["meter_id"].astype(str)
    all_labels = pd.Series(0, index=all_ids, dtype=int)
    all_labels.loc[label_table.loc[label_table["label"].eq(1), "meter_id"]] = 1
    base_rate_all = float(all_labels.mean())
    all_rows: list[dict[str, object]] = []
    for repeat in repeat_values:
        for model in (*UNSUPERVISED_COLUMNS, *SUPERVISED_COLUMNS, "blend"):
            scores = model_scores[(repeat, model)].copy()
            scores.index = scores.index.astype(str)
            ranked = _ordered(
                pd.DataFrame({"meter_id": scores.index, "score": scores.to_numpy()}),
                "score",
            )
            for k in k_values:
                top = ranked.head(k)
                hits = int(all_labels.loc[top["meter_id"]].sum())
                precision = hits / k
                recall = hits / int(all_labels.sum())
                all_rows.append(
                    {
                        "repeat": repeat,
                        "model": model,
                        "k": k,
                        "hits": hits,
                        "precision_at_k": precision,
                        "recall_at_k": recall,
                        "lift_at_k": precision / base_rate_all,
                    }
                )
    all600_per_repeat = pd.DataFrame(all_rows)
    all600_summary = (
        all600_per_repeat.groupby(["model", "k"])[
            ["precision_at_k", "recall_at_k", "lift_at_k"]
        ]
        .agg(["mean", "std"])
    )
    all600_summary.columns = [
        f"{metric}_{stat}" for metric, stat in all600_summary.columns
    ]
    all600_summary = all600_summary.reset_index()
    return EvaluationReport(
        labelled_per_repeat=labelled_per_repeat,
        labelled_summary=labelled_summary,
        positive_rank_summary=positive_rank_summary,
        all600_per_repeat=all600_per_repeat,
        all600_summary=all600_summary,
    )


def forward_check(
    unsupervised_scores: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    cutoff: str,
    k_values: tuple[int, ...] = (30, 50),
) -> pd.DataFrame:
    """Count post-cutoff confirmed meters in an as-of unsupervised ranking."""
    _, future_labels = split_inspection_labels_by_date(labels, cutoff)
    label_table = _label_table(future_labels)
    scores = average_unsupervised_ranks(unsupervised_scores)
    ranked = _ordered(scores, "unsupervised_score")
    positive_ids = set(label_table.loc[label_table["label"].eq(1), "meter_id"])
    if not positive_ids:
        raise ValueError("forward check requires a post-cutoff confirmed inspection")
    rows = []
    for k in k_values:
        top = ranked.head(k)
        hits = [meter_id for meter_id in top["meter_id"] if meter_id in positive_ids]
        rows.append(
            {
                "cutoff": pd.Timestamp(cutoff).date().isoformat(),
                "future_inspected": len(future_labels),
                "future_confirmed": len(positive_ids),
                "k": k,
                "confirmed_in_top_k": len(hits),
                "recall_at_k": len(hits) / len(positive_ids),
                "confirmed_meter_ids": ", ".join(sorted(hits)),
            }
        )
    return pd.DataFrame(rows)


def split_inspection_labels_by_date(
    labels: pd.DataFrame, cutoff: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split unique inspection labels into available-by-cutoff and future sets."""
    required = {"meter_id", "outcome", "inspected_on"}
    if not required.issubset(labels.columns):
        raise ValueError(f"labels must contain {sorted(required)}")
    _label_table(labels)
    inspected_dates = pd.to_datetime(labels["inspected_on"], errors="coerce")
    if inspected_dates.isna().any():
        raise ValueError("labels.inspected_on contains invalid dates")
    cutoff_date = pd.Timestamp(cutoff).date()
    before_cutoff = inspected_dates.dt.date <= cutoff_date
    training = labels.loc[before_cutoff].copy()
    future = labels.loc[~before_cutoff].copy()
    if training.empty or future.empty:
        raise ValueError("cutoff must leave inspection labels on both sides")
    return training, future


def temporal_holdout_evaluation(
    model_scores: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    cutoff: str,
    score_columns: Mapping[str, str],
    k_values: tuple[int, ...] = K_VALUES,
) -> pd.DataFrame:
    """Evaluate rankings against labels inspected strictly after ``cutoff``.

    ROC-AUC and average precision use only the post-cutoff inspected cohort.
    Top-k recall ranks the full meter population and counts only future
    confirmed inspections, without treating uninspected meters as negatives.
    """
    if not score_columns:
        raise ValueError("score_columns must contain at least one model")
    if "meter_id" not in model_scores:
        raise ValueError("model_scores must contain meter_id")
    if model_scores["meter_id"].astype(str).duplicated().any():
        raise ValueError("model_scores must have one row per meter_id")
    missing = set(score_columns.values()) - set(model_scores.columns)
    if missing:
        raise ValueError(f"model_scores are missing columns: {sorted(missing)}")

    training, future = split_inspection_labels_by_date(labels, cutoff)
    future_labels = _label_table(future)
    if future_labels["label"].nunique() != 2:
        raise ValueError("temporal holdout requires confirmed and non-confirmed inspections")
    scores = model_scores.copy()
    scores["meter_id"] = scores["meter_id"].astype(str)
    if scores["meter_id"].duplicated().any():
        raise ValueError("model_scores must have one row per meter_id")
    future_labels = future_labels.merge(
        scores[["meter_id", *score_columns.values()]],
        on="meter_id",
        how="left",
        validate="one_to_one",
    )
    if future_labels[list(score_columns.values())].isna().any().any():
        raise ValueError("some post-cutoff inspected meters have missing scores")

    positives = set(future_labels.loc[future_labels["label"].eq(1), "meter_id"])
    positive_count = len(positives)
    rows: list[dict[str, object]] = []
    for model, column in score_columns.items():
        values = pd.to_numeric(future_labels[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{column} contains invalid scores")
        row: dict[str, object] = {
            "cutoff": pd.Timestamp(cutoff).date().isoformat(),
            "model": model,
            "training_inspected": len(training),
            "training_confirmed": int(training["outcome"].eq("confirmed").sum()),
            "holdout_inspected": len(future_labels),
            "holdout_confirmed": positive_count,
            "holdout_nonconfirmed": len(future_labels) - positive_count,
            "holdout_roc_auc": float(
                roc_auc_score(future_labels["label"], values)
            ),
            "holdout_pr_auc": float(
                average_precision_score(future_labels["label"], values)
            ),
            "holdout_pr_auc_lift": float(
                average_precision_score(future_labels["label"], values)
                / future_labels["label"].mean()
            ),
        }
        ranked = _ordered(
            scores[["meter_id", column]].rename(columns={column: "score"}),
            "score",
        )
        for k in k_values:
            hits = sorted(set(ranked.head(k)["meter_id"]) & positives)
            row[f"future_confirmed_in_top_{k}"] = len(hits)
            row[f"future_recall_at_{k}"] = len(hits) / positive_count
            row[f"future_confirmed_ids_at_{k}"] = ", ".join(hits)
        rows.append(row)
    return pd.DataFrame(rows)


def inspection_review_status(outcomes: pd.Series) -> pd.Series:
    return outcomes.map({
        "confirmed": "confirmed_anomaly",
        "no_issue": "verified_false_positive",
        "false_positive": "verified_false_positive",
    }).fillna("unverified_alert")


def ranked_inspection_review(
    ranked_scores: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Keep verified outcomes and unverified alerts distinct, in rank order."""
    if not {"meter_id", "score", "rank"}.issubset(ranked_scores.columns):
        raise ValueError("ranked_scores must contain meter_id, score, and rank")
    outcomes = labels[["meter_id", "outcome"]].copy()
    outcomes["meter_id"] = outcomes["meter_id"].astype(str)
    ranked = ranked_scores.drop(columns=["category"], errors="ignore")
    result = ranked.merge(
        features[["meter_id", "category", "no_consumption"]],
        on="meter_id",
        how="left",
        validate="one_to_one",
    ).merge(outcomes, on="meter_id", how="left", validate="one_to_one")
    result["label_status"] = result["outcome"].fillna("never_inspected")
    result["review_status"] = inspection_review_status(result["outcome"])
    columns = [
        "meter_id",
        "category",
        "rank",
        "score",
        "label_status",
        "review_status",
        "no_consumption",
    ]
    if "baseline_reasons" in result:
        columns.append("baseline_reasons")
    return result.sort_values("rank", kind="stable")[columns].reset_index(drop=True)


def top_false_positives(
    ranked_scores: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    limit: int = 20,
) -> pd.DataFrame:
    """Return only alerts with a verified negative inspection outcome."""
    if limit < 1:
        raise ValueError("limit must be positive")
    review = ranked_inspection_review(ranked_scores, features, labels)
    return review.loc[review["review_status"].eq("verified_false_positive")].head(limit).reset_index(drop=True)


def select_inspection_candidates(
    ranked_scores: pd.DataFrame,
    *,
    k_values: tuple[int, ...] = K_VALUES,
    random_count: int = RANDOM_EXPLORATION_COUNT,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Select each K as its top K-random_count plus random remaining meters."""
    required = {"meter_id", "score", "rank"}
    if not required.issubset(ranked_scores.columns):
        raise ValueError(f"ranked_scores must contain {sorted(required)}")
    if random_count < 1:
        raise ValueError("random_count must be positive")
    if ranked_scores["meter_id"].astype(str).duplicated().any():
        raise ValueError("ranked_scores must contain one row per meter_id")

    ranked = ranked_scores.copy()
    ranked["score"] = pd.to_numeric(ranked["score"], errors="coerce")
    ranked["rank"] = pd.to_numeric(ranked["rank"], errors="coerce")
    if not np.isfinite(ranked["score"]).all():
        raise ValueError("ranked_scores.score must contain finite values")
    if not np.isfinite(ranked["rank"]).all():
        raise ValueError("ranked_scores.rank must contain finite values")
    ordered = _ordered(ranked, "score").reset_index(drop=True)

    selections = []
    for k in k_values:
        if k <= random_count:
            raise ValueError("each k must be greater than random_count")
        if k > len(ordered):
            raise ValueError(f"k={k} exceeds the ranked meter population")

        ranked_count = k - random_count
        top_ranked = ordered.iloc[:ranked_count].copy()
        top_ranked["selection_method"] = "top_ranked"
        remaining = ordered.iloc[ranked_count:]
        rng = np.random.default_rng(seed + k)
        sampled_positions = np.sort(
            rng.choice(len(remaining), size=random_count, replace=False)
        )
        random_sample = remaining.iloc[sampled_positions].copy()
        random_sample["selection_method"] = "random_exploration"

        selected = pd.concat([top_ranked, random_sample], ignore_index=True)
        selected.insert(0, "selection_order", np.arange(1, k + 1))
        selected.insert(0, "k", k)
        selections.append(selected)

    return pd.concat(selections, ignore_index=True)
