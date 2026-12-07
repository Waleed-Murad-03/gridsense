"""Category-specific unsupervised anomaly models and their score utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import StandardScaler

from config import (
    CV_REPEATS,
    CV_SPLITS,
    ISOLATION_FOREST_ESTIMATORS,
    ISOLATION_FOREST_MAX_SAMPLES,
    ISOLATION_FOREST_SEEDS,
    LOG1P_FEATURES,
    LOGISTIC_C_VALUES,
    LOF_NEIGHBORS,
    RANDOM_FOREST_ESTIMATORS,
    RANDOM_FOREST_MAX_DEPTH,
    RANDOM_FOREST_MIN_SAMPLES_LEAF,
    RANDOM_SEED,
    SUPERVISED_FEATURES,
    UNSUPERVISED_FEATURES,
)


@dataclass(frozen=True)
class RobustStats:
    medians: np.ndarray
    scales: np.ndarray


@dataclass
class CategoryTransformer:
    feature_names: tuple[str, ...]
    log1p_features: tuple[str, ...]
    medians: np.ndarray
    scaler: RobustScaler

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = _numeric_matrix(frame, self.feature_names)
        missing = ~np.isfinite(matrix)
        matrix[missing] = np.broadcast_to(self.medians, matrix.shape)[missing]
        return self.scaler.transform(_log_features(matrix, self.feature_names, self.log1p_features))


@dataclass
class IsolationForestCategory:
    transformer: CategoryTransformer
    estimators: tuple[IsolationForest, ...]


@dataclass
class LOFCategory:
    transformer: CategoryTransformer
    detector: LocalOutlierFactor
    meter_ids: tuple[str, ...]
    training_scores: np.ndarray


@dataclass
class SupervisedCVResult:
    all_meter_scores: pd.DataFrame
    labelled_oof_scores: pd.DataFrame
    outer_fold_scores: pd.DataFrame
    selected_c: pd.DataFrame


def _validate_features(features: pd.DataFrame, feature_names: Sequence[str]) -> None:
    required = {"meter_id", "category", *feature_names}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"features are missing columns: {sorted(missing)}")
    if features["meter_id"].astype(str).duplicated().any():
        raise ValueError("features must have one row per meter_id")
    if features["category"].isna().any():
        raise ValueError("features contains a missing category")


def _numeric_matrix(frame: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    columns = [
        pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        for name in feature_names
    ]
    matrix = np.column_stack(columns)
    matrix[~np.isfinite(matrix)] = np.nan
    return matrix


def _log_features(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    log1p_features: Sequence[str],
) -> np.ndarray:
    transformed = matrix.copy()
    for name in log1p_features:
        if name not in feature_names:
            continue
        column = feature_names.index(name)
        values = transformed[:, column]
        if np.any(values < 0):
            raise ValueError(f"log1p feature {name} must be non-negative")
        transformed[:, column] = np.log1p(values)
    return transformed


def _fit_transformer(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    log1p_features: tuple[str, ...],
) -> tuple[CategoryTransformer, np.ndarray]:
    matrix = _numeric_matrix(frame, feature_names)
    medians = np.nanmedian(matrix, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    missing = ~np.isfinite(matrix)
    matrix[missing] = np.broadcast_to(medians, matrix.shape)[missing]
    transformed = _log_features(matrix, feature_names, log1p_features)
    scaler = RobustScaler()
    scaled = scaler.fit_transform(transformed)
    return CategoryTransformer(feature_names, log1p_features, medians, scaler), scaled


def _category_percentiles(
    frame: pd.DataFrame, score_column: str, *, output_column: str
) -> pd.Series:
    percentiles = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, indices in frame.groupby("category", sort=False).groups.items():
        scores = frame.loc[indices, score_column]
        percentiles.loc[indices] = scores.rank(method="average", pct=True)
    percentiles.name = output_column
    return percentiles


def _baseline_stats(values: np.ndarray) -> RobustStats:
    medians = np.nanmedian(values, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    mad = np.nanmedian(np.abs(values - medians), axis=0)
    scales = 1.4826 * mad
    q25 = np.nanquantile(values, 0.25, axis=0)
    q75 = np.nanquantile(values, 0.75, axis=0)
    scales = np.where(scales > 1e-9, scales, (q75 - q25) / 1.349)
    scales = np.where(scales > 1e-9, scales, 1e-9)
    return RobustStats(medians=medians, scales=scales)


def robust_peer_baseline(
    features: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] = UNSUPERVISED_FEATURES,
) -> tuple[pd.DataFrame, dict[str, RobustStats]]:
    """Score each meter by its top-three clipped robust deviations in-category.

    For each category, feature z-scores use median and 1.4826×MAD; zero MAD
    falls back to IQR/1.349 and then epsilon. Reasons name the two largest
    absolute z-scores. No labels are accepted or used.
    """
    _validate_features(features, feature_names)
    scores = pd.Series(np.nan, index=features.index, dtype=float)
    reasons = pd.Series("", index=features.index, dtype=object)
    stats: dict[str, RobustStats] = {}
    for category, indices in features.groupby("category", sort=False).groups.items():
        group = features.loc[indices]
        matrix = _numeric_matrix(group, feature_names)
        state = _baseline_stats(matrix)
        stats[str(category)] = state
        z_scores = np.clip((matrix - state.medians) / state.scales, -10.0, 10.0)
        valid = np.isfinite(matrix)
        absolute = np.where(valid, np.abs(z_scores), -np.inf)
        top = np.sort(absolute, axis=1)[:, ::-1][:, :3]
        top = np.where(np.isfinite(top), top, 0.0)
        count = np.minimum(valid.sum(axis=1), 3)
        row_scores = np.divide(
            top.sum(axis=1),
            count,
            out=np.full(len(group), np.nan),
            where=count > 0,
        )
        scores.loc[indices] = row_scores
        for row_idx, z_row, valid_row in zip(indices, z_scores, valid, strict=True):
            top_indices = np.argsort(np.where(valid_row, np.abs(z_row), -np.inf))[::-1][:2]
            reasons.loc[row_idx] = "; ".join(
                f"{feature_names[i]}:{z_row[i]:+.1f}σ"
                for i in top_indices
                if valid_row[i]
            )

    result = features[["meter_id", "category"]].copy()
    result["baseline_score"] = scores
    result["baseline_rank"] = _category_percentiles(
        result.assign(_score=scores), "_score", output_column="baseline_rank"
    )
    result["baseline_reasons"] = reasons
    return result.reset_index(drop=True), stats


def fit_isolation_forest(
    features: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] = UNSUPERVISED_FEATURES,
    log1p_features: tuple[str, ...] = LOG1P_FEATURES,
    seeds: tuple[int, ...] = ISOLATION_FOREST_SEEDS,
    n_estimators: int = ISOLATION_FOREST_ESTIMATORS,
) -> tuple[pd.DataFrame, dict[str, IsolationForestCategory]]:
    """Fit ten category-scoped Isolation Forests and average anomaly scores."""
    _validate_features(features, feature_names)
    if not seeds or n_estimators < 1:
        raise ValueError("seeds must be non-empty and n_estimators must be positive")
    scores = pd.Series(np.nan, index=features.index, dtype=float)
    models: dict[str, IsolationForestCategory] = {}
    for category, indices in features.groupby("category", sort=False).groups.items():
        group = features.loc[indices]
        transformer, matrix = _fit_transformer(group, feature_names, log1p_features)
        estimators = []
        seed_scores = []
        max_samples = min(ISOLATION_FOREST_MAX_SAMPLES, len(group))
        for seed in seeds:
            model = IsolationForest(
                n_estimators=n_estimators,
                max_samples=max_samples,
                contamination="auto",
                random_state=seed,
                n_jobs=1,
            )
            model.fit(matrix)
            estimators.append(model)
            seed_scores.append(-model.decision_function(matrix))
        scores.loc[indices] = np.mean(seed_scores, axis=0)
        models[str(category)] = IsolationForestCategory(transformer, tuple(estimators))

    result = features[["meter_id", "category"]].copy()
    result["iforest_score"] = scores
    result["iforest_rank"] = _category_percentiles(
        result.assign(_score=scores), "_score", output_column="iforest_rank"
    )
    return result.reset_index(drop=True), models


def fit_lof(
    features: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] = UNSUPERVISED_FEATURES,
    log1p_features: tuple[str, ...] = LOG1P_FEATURES,
    neighbors: dict[str, int] = LOF_NEIGHBORS,
) -> tuple[pd.DataFrame, dict[str, LOFCategory]]:
    """Fit category-scoped LOF with novelty disabled on its training meters."""
    _validate_features(features, feature_names)
    scores = pd.Series(np.nan, index=features.index, dtype=float)
    models: dict[str, LOFCategory] = {}
    for category, indices in features.groupby("category", sort=False).groups.items():
        group = features.loc[indices]
        if len(group) < 3:
            continue
        transformer, matrix = _fit_transformer(group, feature_names, log1p_features)
        n_neighbors = min(neighbors.get(str(category), 15), len(group) - 1)
        detector = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=False)
        detector.fit(matrix)
        train_scores = -detector.negative_outlier_factor_
        scores.loc[indices] = train_scores
        models[str(category)] = LOFCategory(
            transformer,
            detector,
            tuple(group["meter_id"].astype(str)),
            train_scores,
        )

    result = features[["meter_id", "category"]].copy()
    result["lof_score"] = scores
    result["lof_rank"] = _category_percentiles(
        result.assign(_score=scores), "_score", output_column="lof_rank"
    )
    return result.reset_index(drop=True), models


def fit_unsupervised_models(
    features: pd.DataFrame,
    *,
    iforest_seeds: tuple[int, ...] = ISOLATION_FOREST_SEEDS,
    iforest_estimators: int = ISOLATION_FOREST_ESTIMATORS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit baseline, Isolation Forest, and LOF using features only."""
    baseline, baseline_stats = robust_peer_baseline(features)
    forest, forest_models = fit_isolation_forest(
        features, seeds=iforest_seeds, n_estimators=iforest_estimators
    )
    lof, lof_models = fit_lof(features)
    scores = baseline.merge(forest, on=["meter_id", "category"], validate="one_to_one")
    scores = scores.merge(lof, on=["meter_id", "category"], validate="one_to_one")
    artifacts: dict[str, object] = {
        "baseline": baseline_stats,
        "isolation_forest": forest_models,
        "lof": lof_models,
    }
    return scores, artifacts


def _label_table(labels: pd.DataFrame) -> pd.DataFrame:
    if "meter_id" not in labels:
        raise ValueError("labels must contain meter_id")
    if "outcome" in labels:
        outcomes = labels["outcome"].astype(str)
        allowed = {"confirmed", "no_issue", "false_positive"}
        if not outcomes.isin(allowed).all():
            raise ValueError("labels contains an unknown inspection outcome")
        target = outcomes.eq("confirmed").astype(int)
    elif "label" in labels:
        target = pd.to_numeric(labels["label"], errors="coerce")
        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError("label must contain only 0 and 1")
        target = target.astype(int)
    else:
        raise ValueError("labels must contain outcome or binary label")
    result = pd.DataFrame({"meter_id": labels["meter_id"].astype(str), "label": target})
    if result["meter_id"].duplicated().any():
        raise ValueError("labels must have one row per meter_id")
    return result


def _logistic_search(seed: int, inner_splits: int) -> GridSearchCV:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=seed,
                ),
            ),
        ]
    )
    inner_cv = StratifiedKFold(
        n_splits=inner_splits, shuffle=True, random_state=seed
    )
    return GridSearchCV(
        pipeline,
        param_grid={"classifier__C": LOGISTIC_C_VALUES},
        scoring="roc_auc",
        cv=inner_cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )


def _random_forest_pipeline(seed: int, n_estimators: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=RANDOM_FOREST_MAX_DEPTH,
                    min_samples_leaf=RANDOM_FOREST_MIN_SAMPLES_LEAF,
                    max_features="sqrt",
                    max_samples=0.8,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def repeated_oof_supervised(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    n_splits: int = CV_SPLITS,
    n_repeats: int = CV_REPEATS,
    seed: int = RANDOM_SEED,
    forest_estimators: int = RANDOM_FOREST_ESTIMATORS,
    fit_forest: bool = True,
) -> SupervisedCVResult:
    """Create repeated nested-CV scores for all meters and strict label OOFs.

    Logistic-regression C is selected by ROC-AUC only inside each outer
    training fold. Both supervised models fit only outer-training labels. For
    each repeat, unlabelled meters receive the mean of the five fold-model
    probabilities; every labelled meter receives only its held-out fold
    probability.
    """
    _validate_features(features, SUPERVISED_FEATURES)
    if n_splits < 2 or n_repeats < 1 or (fit_forest and forest_estimators < 1):
        raise ValueError("n_splits, n_repeats, and forest_estimators must be positive")
    label_frame = _label_table(labels)
    label_frame = label_frame.merge(
        features[["meter_id", "category"]],
        on="meter_id",
        how="inner",
        validate="one_to_one",
    )
    if len(label_frame) != len(labels):
        raise ValueError("some labelled meter_ids are absent from features")
    if label_frame["label"].nunique() != 2:
        raise ValueError("supervised training requires both label classes")
    all_features = features.reset_index(drop=True)
    all_ids = all_features["meter_id"].astype(str).to_numpy()
    id_to_feature_index = {meter_id: i for i, meter_id in enumerate(all_ids)}
    labelled_ids = label_frame["meter_id"].to_numpy()
    labelled_feature_indices = np.asarray(
        [id_to_feature_index[meter_id] for meter_id in labelled_ids], dtype=int
    )
    x_all = all_features.loc[:, SUPERVISED_FEATURES]
    x_labelled = x_all.iloc[labelled_feature_indices].reset_index(drop=True)
    y = label_frame["label"].to_numpy(dtype=int)
    if np.bincount(y, minlength=2).min() < n_splits:
        raise ValueError("each label class must have at least n_splits samples")

    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=seed
    )
    all_rows: list[pd.DataFrame] = []
    oof_rows: list[pd.DataFrame] = []
    outer_fold_rows: list[pd.DataFrame] = []
    c_rows: list[dict[str, object]] = []
    fold_predictions: dict[int, list[np.ndarray]] = {
        repeat: [] for repeat in range(n_repeats)
    }
    oof_predictions = {
        repeat: np.full((len(label_frame), 2), np.nan) for repeat in range(n_repeats)
    }
    oof_counts = {
        repeat: np.zeros(len(label_frame), dtype=np.int8) for repeat in range(n_repeats)
    }
    oof_folds = {
        repeat: np.full(len(label_frame), -1, dtype=np.int8) for repeat in range(n_repeats)
    }

    for split_number, (train_idx, test_idx) in enumerate(splitter.split(x_labelled, y)):
        repeat = split_number // n_splits
        y_train = y[train_idx]
        inner_splits = min(3, int(np.bincount(y_train, minlength=2).min()))
        if inner_splits < 2:
            raise ValueError("outer training fold lacks positives for inner C selection")

        logistic = _logistic_search(seed, inner_splits)
        logistic.fit(x_labelled.iloc[train_idx], y_train)
        if fit_forest:
            forest = _random_forest_pipeline(seed, forest_estimators)
            forest.fit(x_labelled.iloc[train_idx], y_train)
            forest_probability = forest.predict_proba(x_all)[:, 1]
        else:
            forest_probability = np.full(len(x_all), np.nan)

        fold_scores = np.column_stack(
            [
                logistic.predict_proba(x_all)[:, 1],
                forest_probability,
            ]
        )
        fold_predictions[repeat].append(fold_scores)
        test_feature_indices = labelled_feature_indices[test_idx]
        test_positions = np.asarray(
            [id_to_feature_index[all_ids[i]] for i in test_feature_indices], dtype=int
        )
        oof_predictions[repeat][test_idx] = fold_scores[test_positions]
        oof_counts[repeat][test_idx] += 1
        fold = split_number % n_splits
        oof_folds[repeat][test_idx] = fold
        outer_fold_rows.append(
            pd.DataFrame(
                {
                    "meter_id": all_ids,
                    "category": all_features["category"].to_numpy(),
                    "repeat": repeat,
                    "fold": fold,
                    "logistic_probability": fold_scores[:, 0],
                    "forest_probability": fold_scores[:, 1],
                }
            )
        )
        c_rows.append(
            {
                "repeat": repeat,
                "fold": fold,
                "selected_c": float(logistic.best_params_["classifier__C"]),
                "inner_roc_auc": float(logistic.best_score_),
            }
        )

    for repeat in range(n_repeats):
        if not np.all(oof_counts[repeat] == 1):
            raise RuntimeError("each labelled meter must receive exactly one OOF score per repeat")
        if fit_forest:
            all_score = np.mean(fold_predictions[repeat], axis=0)
        else:
            all_score = np.column_stack(
                [
                    np.mean([fold[:, 0] for fold in fold_predictions[repeat]], axis=0),
                    np.full(len(all_ids), np.nan),
                ]
            )
        all_score[labelled_feature_indices] = oof_predictions[repeat]
        all_rows.append(
            pd.DataFrame(
                {
                    "meter_id": all_ids,
                    "category": all_features["category"].to_numpy(),
                    "repeat": repeat,
                    "logistic_probability": all_score[:, 0],
                    "forest_probability": all_score[:, 1],
                    "is_labelled_oof": np.isin(all_ids, labelled_ids),
                }
            )
        )
        oof_rows.append(
            pd.DataFrame(
                {
                    "meter_id": labelled_ids,
                    "category": label_frame["category"].to_numpy(),
                    "repeat": repeat,
                    "fold": oof_folds[repeat],
                    "label": y,
                    "logistic_probability": oof_predictions[repeat][:, 0],
                    "forest_probability": oof_predictions[repeat][:, 1],
                }
            )
        )

    return SupervisedCVResult(
        all_meter_scores=pd.concat(all_rows, ignore_index=True),
        labelled_oof_scores=pd.concat(oof_rows, ignore_index=True),
        outer_fold_scores=pd.concat(outer_fold_rows, ignore_index=True),
        selected_c=pd.DataFrame(c_rows),
    )


def fit_supervised_models(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    training_features: pd.DataFrame | None = None,
    seed: int = RANDOM_SEED,
    forest_estimators: int = RANDOM_FOREST_ESTIMATORS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit on labelled feature rows and score the supplied population.

    Pass separate training features for point-in-time snapshots or an
    evaluation in which labelled training meters are held out of scoring.
    """
    _validate_features(features, SUPERVISED_FEATURES)
    training = features if training_features is None else training_features
    _validate_features(training, SUPERVISED_FEATURES)
    label_frame = _label_table(labels).merge(
        training[["meter_id", *SUPERVISED_FEATURES]].assign(
            meter_id=training["meter_id"].astype(str)
        ),
        on="meter_id",
        how="inner",
        validate="one_to_one",
    )
    if len(label_frame) != len(labels):
        raise ValueError("some labelled meter_ids are absent from features")
    x_all = features.loc[:, SUPERVISED_FEATURES]
    x_labelled = label_frame.loc[:, SUPERVISED_FEATURES]
    y = label_frame["label"].to_numpy(dtype=int)
    if np.bincount(y, minlength=2).min() < 5:
        raise ValueError("final C search requires at least five examples per class")
    logistic = _logistic_search(seed, 5)
    logistic.fit(x_labelled, y)
    forest = _random_forest_pipeline(seed, forest_estimators)
    forest.fit(x_labelled, y)
    result = features[["meter_id", "category"]].copy()
    result["logistic_probability"] = logistic.predict_proba(x_all)[:, 1]
    result["forest_probability"] = forest.predict_proba(x_all)[:, 1]
    return result, {"logistic": logistic, "forest": forest}


def fit_inspection_models(
    features: pd.DataFrame,
    inspections: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
    forest_estimators: int = RANDOM_FOREST_ESTIMATORS,
    fit_forest: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit eligible inspection snapshots, grouping repeats of a meter in tuning."""
    _validate_features(features, SUPERVISED_FEATURES)
    x = inspections.loc[:, SUPERVISED_FEATURES]
    labels = pd.to_numeric(inspections["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("inspection labels must be 0 or 1")
    y = labels.to_numpy(dtype=int)
    groups = inspections["meter_id"].to_numpy()
    meter_counts = inspections["meter_id"].value_counts()
    sample_weight = inspections["meter_id"].map(meter_counts).rdiv(1).to_numpy()
    distinct = inspections.groupby(labels)["meter_id"].nunique().reindex([0, 1], fill_value=0)
    if distinct.min() < 5:
        raise ValueError("inspection fitting requires five distinct meters per class")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pairs = [
        (train, test) for train, test in cv.split(x, y, groups)
        if len(np.unique(y[train])) == 2 and len(np.unique(y[test])) == 2
    ]
    search = _logistic_search(seed, 5)
    logistic = (
        search.set_params(cv=pairs) if len(pairs) >= 2
        else search.estimator.set_params(classifier__C=1.0)
    )
    x_all = features.loc[:, SUPERVISED_FEATURES]
    logistic.fit(x, y, classifier__sample_weight=sample_weight)
    result = features[["meter_id", "category"]].assign(
        logistic_probability=logistic.predict_proba(x_all)[:, 1],
    )
    models = {"logistic": logistic}
    if fit_forest:
        forest = _random_forest_pipeline(seed, forest_estimators).fit(
            x, y, classifier__sample_weight=sample_weight
        )
        result["forest_probability"] = forest.predict_proba(x_all)[:, 1]
        models["forest"] = forest
    return result, models
