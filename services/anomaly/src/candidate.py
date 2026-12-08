"""Train a challenger from inspection feedback and evaluate a frozen ranking."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from app.core.settings import Settings
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from app.services.training_dataset_service import (
    TRAINING_COLUMNS,
    TrainingDatasetService,
    align_feature_snapshots,
)
from blend import _paired_bootstrap_standard_error, average_unsupervised_ranks, blend_scores
from config import (
    AS_OF, BLEND_WEIGHTS, DEFAULT_TRACKING_URI, PROCESSED_DIR, RANDOM_SEED, RAW_DIR, TEMPORAL_HOLDOUT_CUTOFF,
)
from daily_history import build_daily_history
from evaluate import inspection_review_status
from features import IST, build_features
from models import fit_inspection_models, fit_unsupervised_models
from monthly_readings import reading_files
from retraining_schedule import label_trigger, other_triggers, run_monthly
from temporal_blend import BlendFold, CHALLENGER_K_VALUES, DEFAULT_INSPECTION_CAPACITY, select_temporal_blend
from train import _read_inputs, score_meters


def prepare_observed_hours(readings: pd.DataFrame) -> pd.DataFrame:
    """Align standardized readings without a full-period statistical filter."""
    timestamps = pd.to_datetime(readings["ts_start"], utc=True, format="ISO8601")
    hours = timestamps.dt.tz_convert(IST).dt.floor("h").dt.tz_convert("UTC")
    return (
        readings.assign(ts_start=hours, on_hour=timestamps.eq(hours))
        .sort_values("on_hour", kind="stable")
        .drop_duplicates(["meter_id", "ts_start"], keep="last")
        .drop(columns="on_hour")
    )


def _inspection_events(records: list[dict[str, Any]], as_of: date) -> pd.DataFrame:
    labels = pd.DataFrame(records, columns=TRAINING_COLUMNS)
    labels["inspected_on"] = pd.to_datetime(labels["inspected_on"]).dt.date
    labels = labels.loc[labels["inspected_on"].le(as_of) & _recorded_by(labels, as_of)]
    if labels.empty:
        return labels
    by_day = labels.groupby(["meter_id", "inspected_on"])["label"]
    return (
        labels.loc[by_day.transform("nunique").eq(1)]
        .sort_values(["inspected_on", "created_at", "inspection_id"], na_position="first")
        .drop_duplicates(["meter_id", "inspected_on"], keep="first")
    )


def _recorded_by(labels: pd.DataFrame, cutoff: date) -> pd.Series:
    recorded = pd.to_datetime(labels["created_at"], utc=True, format="mixed")
    end = pd.Timestamp(cutoff, tz=IST) + pd.Timedelta(days=1)
    return recorded.lt(end) | (recorded.isna() & labels["source"].eq("legacy_csv"))


def _split_events(labels: pd.DataFrame, cutoff: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """As-of training with meter groups disjoint from the evaluation window."""
    future = labels.loc[labels["inspected_on"].gt(cutoff)].drop_duplicates("meter_id", keep="first")
    past = labels.loc[
        labels["inspected_on"].le(cutoff) & _recorded_by(labels, cutoff)
        & ~labels["meter_id"].isin(future["meter_id"])
    ]
    return past, future


def inspection_cohorts(
    records: list[dict[str, Any]], as_of: date, cutoff: date
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = _inspection_events(records, as_of)
    past, future = _split_events(labels, cutoff)
    return labels, past, future


def point_in_time_rows(
    labels: pd.DataFrame, snapshot: Callable[[date, tuple[str, ...]], pd.DataFrame], first_day: date
) -> pd.DataFrame:
    """Use the preceding Sunday, with one feature calculation per week."""
    if labels.empty:
        return labels
    days = labels["inspected_on"].map(lambda day: day - timedelta(days=day.weekday() + 1))
    eligible = labels.loc[days.ge(first_day)]
    tables = []
    for day, group in eligible.groupby(days.loc[eligible.index], sort=True):
        meters = tuple(sorted(group["meter_id"].unique()))
        features = snapshot(day, meters)
        tables.append(features.loc[features["mean_kwh"].notna()].assign(feature_as_of=day.isoformat()))
    if not tables:
        return labels.iloc[:0]
    return align_feature_snapshots(
        labels.to_dict("records"), pd.concat(tables, ignore_index=True)
    ).records


def evaluate_rankings(
    scores: pd.DataFrame, holdout: pd.DataFrame, training_meter_ids: set[str],
    capacities: tuple[int, ...] = CHALLENGER_K_VALUES,
) -> dict[str, Any]:
    """Count observed hits in the full queue and AP on inspected meters."""
    if training_meter_ids.intersection(holdout["meter_id"]):
        raise ValueError("evaluation training and holdout meters must be disjoint")
    inspected = holdout[["meter_id", "label"]].merge(
        scores, on="meter_id", validate="one_to_one"
    )
    confirmed = set(holdout.loc[holdout["label"].eq(1), "meter_id"])
    outcomes = inspected["label"].to_numpy()
    cohort_rate = float(outcomes.mean()) if len(outcomes) else None
    groups = [np.flatnonzero(outcomes == label) for label in (0, 1)]
    draws = None
    if all(len(group) for group in groups):
        rng = np.random.default_rng(RANDOM_SEED)
        draws = np.concatenate([rng.choice(group, (1000, len(group))) for group in groups], axis=1)
    metrics = {}
    for name in scores.columns.drop("meter_id"):
        order = scores.sort_values([name, "meter_id"], ascending=[False, True])
        top_k = {}
        for k in capacities:
            selected = order.head(k)["meter_id"]
            if len(selected) != k:
                continue
            hits = len(confirmed.intersection(selected))
            inspected_count = int(inspected["meter_id"].isin(selected).sum())
            precision = hits / inspected_count if inspected_count else None
            top_k[k] = {
                "confirmed_hits": hits,
                "verified_false_positives": inspected_count - hits,
                "unverified_alerts": k - inspected_count,
                "precision_among_inspected": precision,
                "inspected_queue_coverage": inspected_count / k,
                "observed_precision_lower_bound": hits / k,
                "recall_of_confirmed_holdout": hits / len(confirmed) if confirmed else None,
                "recall_of_confirmed_holdout_ci95": _wilson_interval(hits, len(confirmed)),
                "lift_among_inspected": precision / cohort_rate if precision is not None and cohort_rate else None,
                "full_roster_lift": None,
            }
        ap = None
        ap_interval = None
        if draws is not None:
            values = inspected[name].to_numpy()
            ap = float(average_precision_score(outcomes, values))
            boot = [average_precision_score(outcomes[draw], values[draw]) for draw in draws]
            ap_interval = np.quantile(boot, [0.025, 0.975]).tolist()
        metrics[name] = {"average_precision": ap, "average_precision_ci95": ap_interval, "top_k": top_k}
    return {
        "inspected_meters": len(inspected),
        "confirmed_meters": len(confirmed),
        "unscored_inspected_meters": len(holdout) - len(inspected),
        "ranked_meters": len(scores),
        "inspected_cohort_base_rate": cohort_rate,
        "metrics": metrics,
    }


def _wilson_interval(successes: int, count: int) -> list[float] | None:
    if not count:
        return None
    z = 1.96
    proportion = successes / count
    center = proportion + z**2 / (2 * count)
    radius = z * (proportion * (1 - proportion) / count + z**2 / (4 * count**2)) ** 0.5
    scale = 1 + z**2 / count
    return [max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)]


def _promotion_evidence(ranking, holdout, scores, evaluation, cutoff, capacity, champion_version, provenance):
    inspected = holdout.merge(ranking, on="meter_id", validate="one_to_one")
    cohort_columns = ["meter_id", "label", "inspected_on"]
    split_payload = inspected[cohort_columns].sort_values("meter_id").to_csv(index=False)
    split = f"forward-ist-v1:{cutoff}:{capacity}:{sha256(split_payload.encode()).hexdigest()}"
    data_version = sha256(json.dumps(provenance["input_sha256"], sort_keys=True).encode()).hexdigest()[:12]
    candidate_column = "blend" if "blend" in ranking else "unsupervised_score"

    def measures(column):
        top = ranking.sort_values([column, "meter_id"], ascending=[False, True]).head(capacity)
        positives = inspected.loc[inspected["label"].eq(1)]
        by_category = {
            category: float(rows["meter_id"].isin(top["meter_id"]).mean())
            for category, rows in positives.groupby("category")
        }
        return {
            "average_precision": evaluation["metrics"][column]["average_precision"],
            "eval_split": split, "data_version": data_version, "category_recall": by_category,
        }

    # Category belongs to the frozen roster and is not a score column.
    candidate = measures(candidate_column)
    candidate.update({
        "n_rows": len(scores), "n_null_scores": int(scores["score"].isna().sum()),
        "score_min": float(scores["score"].min()), "score_max": float(scores["score"].max()),
        "rank_unique": bool(scores["rank"].is_unique),
    })
    champion = None
    if champion_version is not None:
        champion = measures("prior_champion")
        labels = inspected["label"].to_numpy()
        if min(np.count_nonzero(labels == label) for label in (0, 1)) >= 5:
            candidate["paired_ap_se"] = _paired_bootstrap_standard_error(
                labels, inspected[candidate_column].to_numpy(),
                inspected["prior_champion"].to_numpy(), samples=1000, seed=RANDOM_SEED,
            )
    return {
        "candidate": candidate, "champion": champion, "baseline": measures("baseline_rank"),
        "compared_champion_version": champion_version,
    }


def _can_fit(training: pd.DataFrame) -> bool:
    return not training.empty and bool(
        training.groupby("label")["meter_id"].nunique().reindex([0, 1], fill_value=0).min() >= 5
    )


def _fit_at(features: pd.DataFrame, training: pd.DataFrame, weight: float):
    unsupervised, unsupervised_models = fit_unsupervised_models(features)
    supervised = features[["meter_id", "category"]].assign(logistic_probability=0.0)
    supervised_models = {}
    if _can_fit(training):
        supervised, supervised_models = fit_inspection_models(features, training)
    return unsupervised, supervised, {
        "unsupervised": unsupervised_models, "supervised": supervised_models,
        "weight": weight if supervised_models else 0.0,
    }


def _rolling_folds(
    events: pd.DataFrame, aligned: pd.DataFrame, snapshot: Callable[[date], pd.DataFrame], as_of: date
) -> list[BlendFold]:
    folds = []
    # Each meter has one validation window. Reserve future validation groups
    # from all earlier fits, including the fits used to tune later weights.
    validation = events.drop_duplicates("meter_id", keep="last")
    months = sorted({pd.Period(day, freq="M") for day in validation["inspected_on"]})
    for month in months:
        cutoff = month.start_time.date() - timedelta(days=1)
        end = min(as_of, month.end_time.date())
        future_meters = validation.loc[validation["inspected_on"].gt(cutoff), "meter_id"]
        holdout = validation.loc[
            validation["inspected_on"].gt(cutoff) & validation["inspected_on"].le(end)
        ]
        earlier, _ = _split_events(
            events.loc[events["inspected_on"].le(cutoff) & ~events["meter_id"].isin(future_meters)],
            cutoff,
        )
        training = aligned.loc[aligned["inspection_id"].isin(earlier["inspection_id"])]
        if holdout.empty or not _can_fit(training):
            continue
        features = snapshot(cutoff)
        unsupervised, _ = fit_unsupervised_models(features)
        supervised, _ = fit_inspection_models(features, training, fit_forest=False)
        scores = {
            weight: blend_scores(unsupervised, supervised, weight=weight).set_index("meter_id")["score"]
            for weight in BLEND_WEIGHTS
        }
        folds.append(BlendFold(cutoff, end, pd.DataFrame(scores).sort_index(), holdout))
    return folds


def _recipe_hashes():
    source = Path(__file__).parent
    return {
        name: sha256((source / name).read_bytes()).hexdigest()
        for name in ("features.py", "models.py", "blend.py", "config.py")
    }


def _provenance(args: argparse.Namespace) -> dict:
    files = {
        **{f"readings/{path.name}": path for path in reading_files(args.standard_readings, args.as_of)},
        "meters": args.metadata_dir / "meters.csv",
        "feeders": args.metadata_dir / "feeders.csv",
        **{name: args.prep_dir / name for name in (
            "clean_load.csv", "clean_weather.csv", "feeder_outage_mask.csv", "holidays.csv",
        )},
    }
    if args.build_history:
        files["prepared_history_readings"] = args.prep_dir / "clean_meter_readings.csv.gz"
    labels_file = args.legacy_labels or args.prep_dir / "inspection_labels.csv"
    if labels_file.is_file():
        files["legacy_inspections"] = labels_file
    digests = {}
    for name, path in files.items():
        with path.open("rb") as source:
            digests[name] = file_digest(source, "sha256").hexdigest()
    source_dir = Path(__file__).parent
    source_hashes = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in (
            *(source_dir / name for name in (
                "candidate.py", "temporal_blend.py", "retraining_schedule.py", "features.py",
                "models.py", "blend.py", "train.py", "daily_history.py", "monthly_readings.py", "config.py",
            )),
            source_dir.parent / "app/services/training_dataset_service.py",
        )
    }
    commit = os.getenv("GITHUB_SHA")
    dirty = None
    try:
        if not commit:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "."], cwd=source_dir.parent,
            stderr=subprocess.DEVNULL, text=True,
        )
        dirty = bool(changes.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "input_sha256": digests, "source_sha256": source_hashes,
        "code_commit": commit, "git_dirty": dirty, "seed": RANDOM_SEED,
    }


def run_candidate(
    args: argparse.Namespace,
    settings: Settings,
    *,
    previous_check: dict | None = None,
    monthly_check: str | None = None,
) -> dict[str, Any]:
    if args.min_new_labels < 1 or args.min_new_confirmed < 1:
        raise ValueError("new label and confirmed thresholds must be positive")
    uri = args.tracking_uri or DEFAULT_TRACKING_URI
    inputs = _read_inputs(
        args.prep_dir, args.metadata_dir, include_labels=False, include_readings=False,
    )
    readings = prepare_observed_hours(pd.concat(
        [pd.read_csv(path) for path in reading_files(args.standard_readings, args.as_of)],
        ignore_index=True,
    ))
    local = readings["ts_start"].dt.tz_convert(IST)
    if readings.empty or not local.min().date() <= args.cutoff < args.as_of <= local.max().date():
        raise ValueError("cutoff and scoring date must fall inside the reading coverage")
    first_day = local.min().date()

    @lru_cache(maxsize=None)
    def snapshot(day: date, meter_ids: tuple[str, ...] = ()) -> pd.DataFrame:
        end = pd.Timestamp(day, tz=IST) + pd.Timedelta(days=1)
        return build_features(
            readings.loc[readings["ts_start"].lt(end)],
            inputs["meters"], inputs["feeder_load"], inputs["weather"], day,
            feeders=inputs["feeders"], outage_masks=inputs["outages"], holidays=inputs["holidays"],
            target_meter_ids=set(meter_ids) if meter_ids else None,
        )

    dataset = TrainingDatasetService(
        SQLiteFeedbackRepository(settings.feedback_db_path),
        args.legacy_labels or args.prep_dir / "inspection_labels.csv",
    ).generate(recorded_before=(pd.Timestamp(args.as_of, tz=IST) + pd.Timedelta(days=1)).to_pydatetime())
    candidate, past, future = inspection_cohorts(dataset.records, args.as_of, args.cutoff)
    known_ids = set(inputs["meters"]["meter_id"])
    candidate = candidate.loc[candidate["meter_id"].isin(known_ids)]
    previous_ids = None
    previous = {}
    previous_report = (
        Path(previous_check["output"]) / "report.json" if previous_check else args.previous_report
    )
    if previous_report:
        previous = json.loads(previous_report.read_text(encoding="utf-8"))
        previous_ids = set(previous["training_inspection_ids"])
    elif monthly_check:
        previous_ids = set(candidate.loc[candidate["source"].eq("legacy_csv"), "inspection_id"])
    evidence = json.loads(args.trigger_evidence.read_text(encoding="utf-8")) if args.trigger_evidence else {}
    completed_changes = set((previous_check or previous).get("completed_process_changes", []))
    change_id = evidence.get("process_change_id")
    if change_id is not None and not isinstance(change_id, str):
        raise ValueError("process_change_id must be a string")
    if change_id in completed_changes:
        evidence.pop("process_change_id")

    def triggers(rows):
        new = rows.loc[~rows["inspection_id"].isin(previous_ids or set())]
        count, confirmed = len(new), int(new["label"].eq(1).sum())
        reasons = other_triggers(evidence, args.as_of, count) if monthly_check else []
        if label_trigger(count, confirmed, args.min_new_labels, args.min_new_confirmed):
            reasons.append("new_inspection_labels")
        if not monthly_check and previous_ids is None:
            reasons.append("manual_run")
        return reasons, {"new_labels": count, "new_confirmed": confirmed}

    preliminary, counts = triggers(candidate)
    if not preliminary:
        return {"status": "skipped", "reason": "no_trigger", **counts}
    training = point_in_time_rows(candidate, snapshot, first_day)
    if training.empty:
        training = candidate.iloc[:0]
    ids = set(training["inspection_id"]) if not training.empty else set()
    reasons, counts = triggers(training)
    if not reasons or (monthly_check and not _can_fit(training)):
        return {"status": "skipped", "reason": "insufficient_eligible_training_data", **counts}
    if "process_change" in reasons:
        completed_changes.add(change_id)

    champion_report = None
    if args.compare_champion:
        from src.registry import connect, training_report

        champion_report = training_report(connect(uri), args.compare_champion)
        if date.fromisoformat(champion_report["scoring_as_of"]) > args.cutoff:
            raise ValueError("choose an evaluation cutoff on or after the champion training date")

    past_training = training.loc[training["inspection_id"].isin(past["inspection_id"])]
    folds = _rolling_folds(candidate, training, snapshot, args.as_of)
    selection = select_temporal_blend(folds, args.as_of, inspection_capacity=args.inspection_capacity)
    forward_selection = select_temporal_blend(folds, args.cutoff, inspection_capacity=args.inspection_capacity)
    cutoff_features = snapshot(args.cutoff)
    unsupervised, supervised, eval_models = _fit_at(
        cutoff_features, past_training, forward_selection["selected_weight"]
    )
    unsupervised_evaluation_reasons = unsupervised[["meter_id", "baseline_reasons"]]
    ranking = average_unsupervised_ranks(unsupervised)[["meter_id", "unsupervised_score"]]
    ranking = ranking.merge(
        unsupervised[["meter_id", "baseline_rank", "iforest_rank", "lof_rank"]],
        on="meter_id", validate="one_to_one",
    )
    if eval_models["supervised"]:
        ranking = ranking.merge(
            supervised[["meter_id", "logistic_probability", "forest_probability"]],
            on="meter_id", validate="one_to_one",
        )
        blend = blend_scores(unsupervised, supervised, weight=eval_models["weight"])
        ranking = ranking.merge(
            blend[["meter_id", "score"]].rename(columns={"score": "blend"}),
            on="meter_id", validate="one_to_one",
        )
    provenance = _provenance(args)
    if champion_report is not None:
        recipe_paths = ("models.py", "features.py", "blend.py", "config.py")
        if any(
            champion_report["provenance"]["source_sha256"].get(path) != provenance["source_sha256"][path]
            for path in recipe_paths
        ):
            raise ValueError("champion recipe differs; obtain a separately evaluated champion reference")
        old_ids = champion_report["training_inspection_ids"]
        old_training = past_training.loc[past_training["inspection_id"].isin(old_ids)]
        old_weight = champion_report["supervised_weight"]
        if old_weight and not _can_fit(old_training):
            raise ValueError("insufficient disjoint labels to reproduce the champion's supervised recipe")
        old_scores = cutoff_features[["meter_id", "category"]].assign(logistic_probability=0.0)
        if old_weight:
            old_scores, _ = fit_inspection_models(cutoff_features, old_training, fit_forest=False)
        champion_rank = blend_scores(unsupervised, old_scores, weight=old_weight)
        ranking = ranking.merge(
            champion_rank[["meter_id", "score"]].rename(columns={"score": "prior_champion"}),
            on="meter_id", validate="one_to_one",
        )
    capacities = tuple(sorted(set(CHALLENGER_K_VALUES) | {args.inspection_capacity}))
    evaluation = evaluate_rankings(ranking, future, set(past_training.get("meter_id", [])), capacities)
    evaluation["training_meters"] = past_training["meter_id"].nunique()
    evaluation["supervised_evaluated"] = bool(eval_models["supervised"])

    features = snapshot(args.as_of)
    unsupervised, supervised, models = _fit_at(features, training, selection["selected_weight"])
    history = None
    if args.build_history:
        history_readings = pd.read_csv(args.prep_dir / "clean_meter_readings.csv.gz")
        history_dates = pd.to_datetime(history_readings["ts_start"], utc=True, format="ISO8601").dt.tz_convert(IST)
        history = build_daily_history(
            history_readings.loc[history_dates.dt.date.le(args.as_of)], inputs["meters"], inputs["outages"]
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("gridsense-anomaly")
    with mlflow.start_run(run_name="inspection-feedback-challenger") as run:
        run_id = run.info.run_id
        output = args.output_dir / run_id
        staging = output.with_name(f"{run_id}.pending")
        staging.mkdir()
        version = f"challenger-{run_id[:12]}"
        finished_at = datetime.now(timezone.utc).isoformat()
        report = {
            "status": "candidate_ready",
            "run_id": run_id,
            "model_version": version,
            "dataset_id": dataset.metadata["dataset_id"],
            "eligible_labels_sha256": sha256(
                candidate[["inspection_id", "meter_id", "label", "inspected_on", "created_at"]]
                .to_csv(index=False).encode("utf-8")
            ).hexdigest(),
            "training_inspection_ids": sorted(ids),
            "training_meters": training["meter_id"].nunique(),
            "training_inspections": len(training),
            "excluded_without_snapshot": len(candidate) - len(training),
            "supervised_trained": bool(models["supervised"]),
            "supervised_weight": models["weight"],
            "scoring_as_of": args.as_of.isoformat(),
            "holdout_cutoff": args.cutoff.isoformat(),
            "inspection_capacity": args.inspection_capacity,
            "evaluation": evaluation,
            "blend_selection": selection,
            "forward_holdout_blend_selection": forward_selection,
            "triggers": reasons,
            "monthly_check": monthly_check,
            "schedule_state": str(args.schedule_state.resolve()) if monthly_check else None,
            "finished_at": finished_at,
            "completed_process_changes": sorted(completed_changes),
            "provenance": provenance,
            **counts,
        }
        mlflow.log_params({key: report[key] for key in (
            "dataset_id", "eligible_labels_sha256", "scoring_as_of", "holdout_cutoff",
            "supervised_weight", "inspection_capacity",
        )})
        mlflow.log_param("seed", RANDOM_SEED)
        if report["provenance"]["code_commit"]:
            mlflow.set_tag("code_commit", report["provenance"]["code_commit"])
        for trial in selection["trials"]:
            prefix = f"rolling_weight_{trial['weight']:g}"
            if trial["average_precision"] is not None:
                mlflow.log_metric(f"{prefix}_ap", trial["average_precision"])
            for k, hits in trial["confirmed_hits"].items():
                mlflow.log_metric(f"{prefix}_top{k}_hits", hits)
        for name, metrics in evaluation["metrics"].items():
            if metrics["average_precision"] is not None:
                mlflow.log_metric(f"holdout_{name}_ap", metrics["average_precision"])
            for k, measures in metrics["top_k"].items():
                for metric in ("observed_precision_lower_bound", "recall_of_confirmed_holdout", "inspected_queue_coverage", "lift_among_inspected"):
                    if measures[metric] is not None:
                        mlflow.log_metric(f"holdout_{name}_{metric}_k{k}", measures[metric])
        scores = score_meters(features, {
            "unsupervised_scores": unsupervised, "supervised_scores": supervised,
            "supervised_weight": models["weight"], "run_id": run_id, "model_version": version,
        }, datetime.now(timezone.utc))
        scores.to_csv(staging / "candidate_scores.csv", index=False)
        features.assign(feature_as_of=args.as_of.isoformat()).to_csv(staging / "meter_features.csv", index=False)
        evidence = _promotion_evidence(
            ranking, future.merge(cutoff_features[["meter_id", "category"]], on="meter_id"),
            scores, evaluation, args.cutoff, args.inspection_capacity, args.compare_champion, provenance,
        )
        report["promotion_evidence"] = evidence
        mlflow.set_tags({
            "git_commit": provenance["code_commit"] or "",
            "git_dirty": str(provenance["git_dirty"]).lower(),
            "data_version": evidence["candidate"]["data_version"],
            "eval_split": evidence["candidate"]["eval_split"],
            "stage": "blend",
        })
        queue = ranking[["meter_id", "blend" if "blend" in ranking else "unsupervised_score"]]
        queue = queue.rename(columns={queue.columns[1]: "score"}).sort_values(
            ["score", "meter_id"], ascending=[False, True]
        ).head(max(capacities))
        queue.insert(1, "rank", range(1, len(queue) + 1))
        queue = queue.merge(
            cutoff_features[["meter_id", "category", "feeder_id", "valid_hours"]],
            validate="one_to_one",
        ).merge(unsupervised_evaluation_reasons, validate="one_to_one")
        reviewed = queue.merge(
            future[["meter_id", "outcome", "inspected_on"]], on="meter_id", how="left", validate="one_to_one"
        )
        reviewed["review_status"] = inspection_review_status(reviewed["outcome"])
        reviewed["outcome"] = reviewed["outcome"].fillna("not_in_holdout")
        reviewed.to_csv(staging / "holdout_queue.csv", index=False)
        reviewed.loc[reviewed["review_status"].eq("verified_false_positive")].to_csv(
            staging / "verified_false_positives.csv", index=False
        )
        features[["meter_id", "category", "no_consumption", "zero_share", "silent_days"]].to_csv(
            staging / "no_consumption_flags.csv", index=False
        )
        joblib.dump(models, staging / "candidate_models.joblib", compress=3)
        if history is not None:
            history.to_csv(staging / "daily_meter_history.csv.gz", index=False)
        (staging / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(staging))
    staging.rename(output)
    return {
        "status": report["status"], "output": str(output.resolve()), "run_id": run_id,
        "finished_at": finished_at, "triggers": reasons,
        "completed_process_changes": sorted(completed_changes), **counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--cutoff", type=date.fromisoformat)
    parser.add_argument("--standard-readings", type=Path, default=PROCESSED_DIR / "std/clean_meter_readings.csv.gz")
    parser.add_argument("--prep-dir", type=Path, default=PROCESSED_DIR / "prep")
    parser.add_argument("--metadata-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--legacy-labels", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI"))
    parser.add_argument("--compare-champion", help="Registered champion version for a paired comparison")
    parser.add_argument("--shadow-db", type=Path, help="Register completed runs and enroll a pinned shadow pair")
    parser.add_argument("--previous-report", type=Path)
    parser.add_argument("--min-new-labels", type=int, default=20)
    parser.add_argument("--min-new-confirmed", type=int, default=5)
    parser.add_argument("--scheduled", action="store_true")
    parser.add_argument("--schedule-state", type=Path)
    parser.add_argument("--trigger-evidence", type=Path)
    parser.add_argument("--build-history", action="store_true")
    parser.add_argument("--inspection-capacity", type=int, default=DEFAULT_INSPECTION_CAPACITY)
    args = parser.parse_args()
    if not 1 <= args.inspection_capacity <= 200:
        parser.error("--inspection-capacity must be between 1 and 200")
    if args.scheduled and args.as_of is None:
        parser.error("--scheduled requires the completed monthly load date in --as-of")
    if args.trigger_evidence and not args.scheduled:
        parser.error("--trigger-evidence is for a scheduled check")
    args.as_of = args.as_of or date.fromisoformat(AS_OF)
    args.schedule_state = args.schedule_state or args.output_dir / "monthly-checks.sqlite3"
    settings = Settings.from_env()
    shadow_client = None
    if args.shadow_db:
        from src.registry import CHAMPION, alias, connect, training_report

        shadow_client = connect(args.tracking_uri)
        champion = alias(shadow_client, CHAMPION)
        if champion and args.compare_champion is None:
            args.compare_champion = str(champion.version)
        if args.compare_champion and args.cutoff is None:
            args.cutoff = date.fromisoformat(training_report(shadow_client, args.compare_champion)["scoring_as_of"])
    args.cutoff = args.cutoff or TEMPORAL_HOLDOUT_CUTOFF
    if args.legacy_labels is None and os.getenv("ANOMALY_LEGACY_INSPECTIONS_CSV"):
        args.legacy_labels = settings.legacy_inspections_csv_path
    if args.scheduled:
        previous_finished_at = None
        if args.previous_report is not None:
            previous = json.loads(args.previous_report.read_text(encoding="utf-8"))
            if previous.get("finished_at"):
                previous_finished_at = datetime.fromisoformat(previous["finished_at"])
        result = run_monthly(
            args.as_of, args.schedule_state, args.output_dir,
            lambda last, month: run_candidate(args, settings, previous_check=last, monthly_check=month),
            previous_finished_at=previous_finished_at,
        )
    else:
        result = run_candidate(args, settings)
    completed = result.get("previous_check", result)
    same_month = not args.scheduled or completed.get("month") == args.as_of.strftime("%Y-%m")
    if shadow_client and same_month and completed.get("status") == "candidate_ready":
        from src.registry import CHAMPION, MODEL, alias, register_challenger
        from src.shadow import IST as SHADOW_IST, active_period, cancel, start

        today = datetime.now(SHADOW_IST).date()
        pinned = active_period(args.shadow_db, today)
        active = alias(shadow_client, CHAMPION)
        if pinned and (active is None or pinned["champion"] != str(active.version)):
            cancel(args.shadow_db, pinned, "The serving champion changed during the period.")
            pinned = None
        version = register_challenger(shadow_client, completed["run_id"], activate=pinned is None)
        result["registered_version"] = str(version)
        if active:
            registered = shadow_client.get_model_version(MODEL, str(version))
            if str(active.version) == str(version) or registered.tags.get("rolled_back_at"):
                print(json.dumps(result, indent=2))
                return
            if pinned is None:
                pinned = start(args.shadow_db, str(active.version), str(version), args.inspection_capacity, today)
            shadow_client.set_registered_model_tag(MODEL, "shadow_policy", "required")
            shadow_client.set_model_version_tag(MODEL, version, "shadow_required", "true")
            result["shadow_period"] = pinned
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
