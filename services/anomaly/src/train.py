"""Run anomaly evaluation, fit final models, and publish meter scores."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import joblib
import mlflow
import pandas as pd

from blend import blend_scores, nested_blend_cv, select_blend_weight
from config import (
    AS_OF,
    BLEND_WEIGHTS,
    CV_REPEATS,
    CV_SPLITS,
    DEFAULT_SUPERVISED_WEIGHT,
    ISOLATION_FOREST_ESTIMATORS,
    ISOLATION_FOREST_SEEDS,
    JUNE_FORWARD_CUTOFF,
    K_VALUES,
    LOGISTIC_C_VALUES,
    MLFLOW_DIR,
    MLFLOW_EXPERIMENT,
    MODEL_VERSION,
    PROCESSED_DIR,
    RANDOM_SEED,
    RANDOM_FOREST_ESTIMATORS,
    RAW_DIR,
    SCORES_DIR,
    SUPERVISED_FEATURES,
    TEMPORAL_HOLDOUT_CUTOFF,
    UNSUPERVISED_FEATURES,
)
from evaluate import (
    evaluate_models,
    forward_check,
    ranked_inspection_review,
    select_inspection_candidates,
    split_inspection_labels_by_date,
    temporal_holdout_evaluation,
)
from features import build_features
from models import (
    fit_supervised_models,
    fit_unsupervised_models,
    repeated_oof_supervised,
)


def score_meters(
    features: pd.DataFrame,
    models: Mapping[str, object],
    scored_at: datetime,
) -> pd.DataFrame:
    """Return all meter scores in the required CSV schema.

    ``models`` must contain the fitted unsupervised scores, full-label
    supervised scores, selected blend weight, MLflow run ID, and model version.
    """
    if scored_at.tzinfo is None or scored_at.utcoffset() is None:
        raise ValueError("scored_at must be timezone-aware")
    if "meter_id" not in features or features["meter_id"].astype(str).duplicated().any():
        raise ValueError("features must contain one row per meter_id")
    unsupervised = models.get("unsupervised_scores")
    supervised = models.get("supervised_scores")
    run_id = models.get("run_id")
    model_version = models.get("model_version")
    weight = models.get("supervised_weight")
    if not isinstance(unsupervised, pd.DataFrame) or not isinstance(supervised, pd.DataFrame):
        raise TypeError("models must contain unsupervised_scores and supervised_scores DataFrames")
    if not isinstance(run_id, str) or not isinstance(model_version, str):
        raise TypeError("models must contain string run_id and model_version values")
    if not isinstance(weight, (int, float)):
        raise TypeError("models must contain a numeric supervised_weight")
    expected_ids = set(features["meter_id"].astype(str))
    if (
        set(unsupervised["meter_id"].astype(str)) != expected_ids
        or set(supervised["meter_id"].astype(str)) != expected_ids
    ):
        raise ValueError("model scores must cover exactly the feature-table meters")
    ranked = blend_scores(unsupervised, supervised, weight=float(weight))
    result = ranked[["meter_id", "score", "rank", "baseline_reasons"]].rename(
        columns={"baseline_reasons": "reasons"}
    )
    result["reasons"] = result["reasons"].fillna("")
    result["run_id"] = run_id
    result["model_version"] = model_version
    result["scored_at"] = scored_at.astimezone(timezone.utc).isoformat()
    result["rank"] = result["rank"].astype(int)
    return result[
        [
            "meter_id",
            "run_id",
            "score",
            "rank",
            "reasons",
            "model_version",
            "scored_at",
        ]
    ]


def _read_inputs(
    prep: Path = PROCESSED_DIR / "prep",
    raw: Path = RAW_DIR,
    *,
    include_labels: bool = True,
    include_readings: bool = True,
) -> dict[str, pd.DataFrame]:
    paths = {
        "meters": raw / "meters.csv",
        "feeders": raw / "feeders.csv",
        "feeder_load": prep / "clean_load.csv",
        "weather": prep / "clean_weather.csv",
        "outages": prep / "feeder_outage_mask.csv",
        "holidays": prep / "holidays.csv",
    }
    if include_labels:
        paths["labels"] = prep / "inspection_labels.csv"
    if include_readings:
        paths["readings"] = prep / "clean_meter_readings.csv.gz"
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run services/anomaly/src/02_std_cleaning.py and "
            "03_anomaly_prep.py first; missing: " + ", ".join(missing)
        )
    return {name: pd.read_csv(path) for name, path in paths.items()}


def _save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _metric_map(labelled: pd.DataFrame, all600: pd.DataFrame, model: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    labelled_row = labelled.loc[labelled["model"].eq(model)]
    if not labelled_row.empty:
        for column in labelled_row.columns:
            if column.endswith("_mean") or column.endswith("_std"):
                value = labelled_row.iloc[0][column]
                if pd.notna(value):
                    metrics[f"labelled_{column}"] = float(value)
    all_rows = all600.loc[all600["model"].eq(model)]
    for row in all_rows.itertuples(index=False):
        for metric in ("precision_at_k", "recall_at_k", "lift_at_k"):
            for stat in ("mean", "std"):
                column = f"{metric}_{stat}"
                value = getattr(row, column)
                if pd.notna(value):
                    metrics[f"{metric}_{row.k}_{stat}"] = float(value)
    return metrics


def _temporal_holdout(
    inputs: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, float]:
    training_labels, _ = split_inspection_labels_by_date(
        inputs["labels"], TEMPORAL_HOLDOUT_CUTOFF
    )
    train_outcomes = training_labels["outcome"]
    if min(
        int(train_outcomes.eq("confirmed").sum()),
        int(train_outcomes.ne("confirmed").sum()),
    ) < CV_SPLITS:
        raise ValueError(
            "temporal holdout needs at least "
            f"{CV_SPLITS} examples per class before {TEMPORAL_HOLDOUT_CUTOFF}"
        )

    features = build_features(
        inputs["readings"],
        inputs["meters"],
        inputs["feeder_load"],
        inputs["weather"],
        TEMPORAL_HOLDOUT_CUTOFF,
        feeders=inputs["feeders"],
        outage_masks=inputs["outages"],
        holidays=inputs["holidays"],
    )
    unsupervised_scores, _ = fit_unsupervised_models(features)
    training_oof = repeated_oof_supervised(
        features,
        training_labels,
        n_splits=CV_SPLITS,
        n_repeats=1,
        fit_forest=False,
    )
    selection = select_blend_weight(
        training_oof.all_meter_scores,
        training_labels,
        unsupervised_scores,
    )
    supervised_scores, _ = fit_supervised_models(features, training_labels)

    model_scores = unsupervised_scores[
        ["meter_id", "baseline_rank", "iforest_rank", "lof_rank"]
    ].copy()
    supervised = supervised_scores.copy()
    supervised["meter_id"] = supervised["meter_id"].astype(str)
    for source, target in (
        ("logistic_probability", "logistic_rank"),
        ("forest_probability", "forest_rank"),
    ):
        ranks = supervised.groupby("category", sort=False)[source].rank(
            method="average", pct=True
        )
        rank_by_meter = pd.Series(
            ranks.to_numpy(), index=supervised["meter_id"].astype(str)
        )
        model_scores[target] = model_scores["meter_id"].astype(str).map(rank_by_meter)

    blended_scores = blend_scores(
        unsupervised_scores,
        supervised_scores,
        weight=selection.selected_weight,
    )
    model_scores = model_scores.merge(
        blended_scores[["meter_id", "score"]].rename(
            columns={"score": "blend_score"}
        ),
        on="meter_id",
        how="inner",
        validate="one_to_one",
    )
    score_columns = {
        "baseline": "baseline_rank",
        "isolation_forest": "iforest_rank",
        "lof": "lof_rank",
        "logistic": "logistic_rank",
        "random_forest": "forest_rank",
        "blend": "blend_score",
    }
    summary = temporal_holdout_evaluation(
        model_scores,
        inputs["labels"],
        cutoff=TEMPORAL_HOLDOUT_CUTOFF,
        score_columns=score_columns,
        k_values=K_VALUES,
    )
    summary["selected_supervised_weight"] = selection.selected_weight
    return summary, selection.selected_weight


def _log_model_experiments(
    labelled_summary: pd.DataFrame,
    all600_summary: pd.DataFrame,
    final_models: Mapping[str, object],
    parameters: Mapping[str, object],
    selected_supervised_weight: float,
) -> str:
    model_names = (
        "baseline",
        "isolation_forest",
        "lof",
        "logistic",
        "random_forest",
        "blend",
    )
    blend_run_id = ""
    for name in model_names:
        with mlflow.start_run(run_name=name, nested=True) as child:
            mlflow.set_tag("model_name", name)
            mlflow.set_tag("model_version", MODEL_VERSION)
            mlflow.log_params(
                {
                    "seed": RANDOM_SEED,
                    "as_of": AS_OF,
                    "supervised_features": ",".join(SUPERVISED_FEATURES),
                    "blend_weights": ",".join(map(str, BLEND_WEIGHTS)),
                    "selected_supervised_weight": selected_supervised_weight,
                }
            )
            metrics = _metric_map(labelled_summary, all600_summary, name)
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.log_param("parameters", json.dumps(parameters, sort_keys=True))
            if name == "blend":
                blend_run_id = child.info.run_id
    if not blend_run_id:
        raise RuntimeError("MLflow did not create the blend child run")

    with tempfile.TemporaryDirectory(prefix="gridsense-anomaly-models-") as temp_dir:
        model_path = Path(temp_dir) / "final_models.joblib"
        joblib.dump(dict(final_models), model_path, compress=3)
        mlflow.log_artifact(str(model_path), artifact_path="models")
    return blend_run_id


def main() -> None:
    inputs = _read_inputs()
    features = build_features(
        inputs["readings"],
        inputs["meters"],
        inputs["feeder_load"],
        inputs["weather"],
        AS_OF,
        feeders=inputs["feeders"],
        outage_masks=inputs["outages"],
        holidays=inputs["holidays"],
    )
    unsupervised_scores, unsupervised_models = fit_unsupervised_models(features)
    blend_cv = nested_blend_cv(
        features,
        inputs["labels"],
        unsupervised_scores,
    )
    deployment_weight = blend_cv.selected_deployment_weight
    report = evaluate_models(
        features,
        unsupervised_scores,
        blend_cv.supervised_cv.all_meter_scores,
        blend_cv.all_meter_scores,
        inputs["labels"],
    )

    june_features = build_features(
        inputs["readings"],
        inputs["meters"],
        inputs["feeder_load"],
        inputs["weather"],
        JUNE_FORWARD_CUTOFF,
        feeders=inputs["feeders"],
        outage_masks=inputs["outages"],
        holidays=inputs["holidays"],
    )
    june_unsupervised_scores, june_models = fit_unsupervised_models(june_features)
    june_forward = forward_check(
        june_unsupervised_scores,
        inputs["labels"],
        cutoff=JUNE_FORWARD_CUTOFF,
    )
    temporal_summary, temporal_weight = _temporal_holdout(inputs)

    final_supervised_scores, supervised_models = fit_supervised_models(
        features, inputs["labels"]
    )
    final_model_bundle = {
        "unsupervised_models": unsupervised_models,
        "supervised_models": supervised_models,
        "selected_supervised_weight": deployment_weight,
        "model_version": MODEL_VERSION,
        "unsupervised_features": UNSUPERVISED_FEATURES,
        "supervised_features": SUPERVISED_FEATURES,
    }
    parameters = {
        "random_seed": RANDOM_SEED,
        "isolation_forest_seeds": ISOLATION_FOREST_SEEDS,
        "isolation_forest_estimators": ISOLATION_FOREST_ESTIMATORS,
        "random_forest_estimators": RANDOM_FOREST_ESTIMATORS,
        "logistic_c_grid": LOGISTIC_C_VALUES,
        "cv_splits": CV_SPLITS,
        "cv_repeats": CV_REPEATS,
        "k_values": K_VALUES,
        "unsupervised_features": UNSUPERVISED_FEATURES,
        "supervised_features": SUPERVISED_FEATURES,
        "default_supervised_weight": DEFAULT_SUPERVISED_WEIGHT,
        "selected_supervised_weight": deployment_weight,
    }

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = MLFLOW_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    client = mlflow.tracking.MlflowClient()
    if client.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT,
            artifact_location=(MLFLOW_DIR / "artifacts").as_uri(),
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="anomaly-pipeline") as parent:
        mlflow.set_tag("model_version", MODEL_VERSION)
        mlflow.log_params(
            {
                "as_of": AS_OF,
                "random_seed": RANDOM_SEED,
                "cv_splits": CV_SPLITS,
                "cv_repeats": CV_REPEATS,
                "blend_weights": json.dumps(BLEND_WEIGHTS),
                "selected_supervised_weight": deployment_weight,
                "temporal_holdout_cutoff": TEMPORAL_HOLDOUT_CUTOFF,
                "temporal_holdout_supervised_weight": temporal_weight,
                "supervised_features": json.dumps(SUPERVISED_FEATURES),
                "unsupervised_features": json.dumps(UNSUPERVISED_FEATURES),
                "isolation_forest_seeds": json.dumps(ISOLATION_FOREST_SEEDS),
            }
        )
        mlflow.log_metric("feature_rows", len(features))
        mlflow.log_metric("labelled_rows", len(inputs["labels"]))
        mlflow.log_metric("positive_labels", int(inputs["labels"].outcome.eq("confirmed").sum()))
        mlflow.log_metrics(
            {
                "nested_outer_folds": len(blend_cv.weight_selections),
                "feature_count": len(UNSUPERVISED_FEATURES),
                "temporal_training_inspected": float(
                    temporal_summary["training_inspected"].iloc[0]
                ),
                "temporal_training_confirmed": float(
                    temporal_summary["training_confirmed"].iloc[0]
                ),
                "temporal_holdout_inspected": float(
                    temporal_summary["holdout_inspected"].iloc[0]
                ),
                "temporal_holdout_confirmed": float(
                    temporal_summary["holdout_confirmed"].iloc[0]
                ),
            }
        )
        mlflow.log_metrics(
            {
                f"temporal_{row.model}_pr_auc": row.holdout_pr_auc
                for row in temporal_summary.itertuples(index=False)
            }
        )

        model_run_id = _log_model_experiments(
            report.labelled_summary,
            report.all600_summary,
            final_model_bundle,
            parameters,
            deployment_weight,
        )
        score_data = {
            "unsupervised_scores": unsupervised_scores,
            "supervised_scores": final_supervised_scores,
            "supervised_weight": deployment_weight,
            "run_id": model_run_id,
            "model_version": MODEL_VERSION,
        }
        final_scores = score_meters(
            features, score_data, scored_at=datetime.now(timezone.utc)
        )
        inspection_candidates = select_inspection_candidates(final_scores)
        flags = features[
            ["meter_id", "category", "no_consumption", "zero_share", "silent_days"]
        ].copy()
        review = ranked_inspection_review(
            blend_scores(
                unsupervised_scores,
                final_supervised_scores,
                weight=deployment_weight,
            ),
            features,
            inputs["labels"],
        )
        false_positives = review.loc[review["review_status"].eq("verified_false_positive")].head(20)
        unverified_alerts = review.loc[review["review_status"].eq("unverified_alert")].head(20)

        outputs = {
            "final_scores.csv": final_scores,
            "inspection_candidates.csv": inspection_candidates,
            "no_consumption_flags.csv": flags,
            "labelled_cv_summary.csv": report.labelled_summary,
            "labelled_positive_ranks.csv": report.positive_rank_summary,
            "all600_cv_summary.csv": report.all600_summary,
            "blend_weight_selections.csv": blend_cv.weight_selections,
            "blend_weight_summary.csv": blend_cv.weight_summary,
            "forward_check_june30.csv": june_forward,
            "temporal_holdout_summary.csv": temporal_summary,
            "top20_false_positives.csv": false_positives,
            "top20_unverified_alerts.csv": unverified_alerts,
        }
        for name, frame in outputs.items():
            path = SCORES_DIR / name
            _save_csv(frame, path)
            mlflow.log_artifact(str(path), artifact_path="evaluation")

        score_report = SCORES_DIR / "report.json"
        score_report.write_text(
            json.dumps({"run_id": model_run_id, "scoring_as_of": AS_OF}, indent=2) + "\n",
            encoding="utf-8",
        )
        mlflow.log_artifact(str(score_report), artifact_path="evaluation")

        mlflow.log_artifact(str(Path(__file__)))
        mlflow.log_artifact(str(Path(__file__).with_name("features.py")))
        mlflow.log_artifact(str(Path(__file__).with_name("models.py")))
        mlflow.log_artifact(str(Path(__file__).with_name("evaluate.py")))
        print("MLflow parent run:", parent.info.run_id)
        print("MLflow blend run:", model_run_id)

    print("Feature table:", features.shape)
    print("Final score rows:", len(final_scores))
    print("Final score columns:", final_scores.columns.tolist())
    print("\nLabelled-only mean/std:")
    print(report.labelled_summary.round(4).to_string(index=False))
    print("\nAll-600 mean/std:")
    print(report.all600_summary.round(4).to_string(index=False))
    print("\nConfirmed ranks among inspected meters:")
    print(
        report.positive_rank_summary.pivot(
            index="meter_id", columns="model", values="rank_mean"
        ).round(1).to_string()
    )
    print("\nTop 20 alerts with verified negative inspections:")
    print(
        false_positives.to_string(index=False)
        .encode("ascii", errors="backslashreplace")
        .decode("ascii")
    )
    print("\nJune 30 forward check:")
    print(june_forward.to_string(index=False))
    print("\nDate-aware temporal holdout:")
    print(temporal_summary.round(4).to_string(index=False))
    print("Final output:", SCORES_DIR / "final_scores.csv")


if __name__ == "__main__":
    main()
