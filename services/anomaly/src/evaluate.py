"""Pooled repeated-CV ranking metrics and operational error analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import K_VALUES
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
    k_values: tuple[int, ...] = (30, 50),
) -> pd.DataFrame:
    """Count confirmed meters in unsupervised top-k ranks at a past cutoff."""
    label_table = _label_table(labels)
    scores = average_unsupervised_ranks(unsupervised_scores)
    ranked = _ordered(scores, "unsupervised_score")
    positive_ids = set(label_table.loc[label_table["label"].eq(1), "meter_id"])
    rows = []
    for k in k_values:
        top = ranked.head(k)
        hits = [meter_id for meter_id in top["meter_id"] if meter_id in positive_ids]
        rows.append(
            {
                "k": k,
                "confirmed_in_top_k": len(hits),
                "confirmed_meter_ids": ", ".join(sorted(hits)),
            }
        )
    return pd.DataFrame(rows)


def top_false_positives(
    ranked_scores: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    limit: int = 20,
) -> pd.DataFrame:
    """List highest-ranked non-confirmed meters with category and explanations."""
    if limit < 1:
        raise ValueError("limit must be positive")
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
    result = result.loc[result["outcome"].ne("confirmed") | result["outcome"].isna()]
    columns = [
        "meter_id",
        "category",
        "rank",
        "score",
        "label_status",
        "no_consumption",
    ]
    if "baseline_reasons" in result:
        columns.append("baseline_reasons")
    return result.sort_values("rank", kind="stable")[columns].head(limit).reset_index(drop=True)
