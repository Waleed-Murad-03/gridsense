"""Prospective Anomaly comparison with pinned versions and durable inspection assignments."""

import argparse
import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from app.core.settings import Settings
from app.repositories.feedback_repository import SQLiteFeedbackRepository
from .registry import CHALLENGER, CHAMPION, MODEL, alias, connect, training_report

IST = ZoneInfo("Asia/Kolkata")
WINDOW_DAYS = 90
MIN_PER_CLASS = 5
MIN_PER_CHANNEL = 5
LABEL = {"confirmed": 1, "false_positive": 0, "no_issue": 0}
CHANNELS = ("champion", "challenger", "random")


@contextmanager
def _state(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS shadow_periods (
                start TEXT PRIMARY KEY, finish TEXT NOT NULL, champion TEXT NOT NULL,
                challenger TEXT NOT NULL, capacity INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_batches (
                period TEXT NOT NULL, scored_on TEXT NOT NULL, captured_at TEXT NOT NULL,
                scores TEXT NOT NULL, assignments TEXT NOT NULL, PRIMARY KEY (period, scored_on)
            );
            CREATE TABLE IF NOT EXISTS shadow_cancellations (
                period TEXT PRIMARY KEY, reason TEXT NOT NULL
            );
        """)
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
    finally:
        connection.close()


def start(path, champion, challenger, capacity, today):
    if not 3 <= capacity <= 200 or champion == challenger:
        raise ValueError("shadow requires distinct versions and capacity between 3 and 200")
    end = today + timedelta(days=WINDOW_DAYS)
    with _state(path) as db:
        last = db.execute("SELECT * FROM shadow_periods ORDER BY start DESC LIMIT 1").fetchone()
        if last and today.isoformat() < last["finish"]:
            cancelled = db.execute(
                "SELECT 1 FROM shadow_cancellations WHERE period = ?", (last["start"],)
            ).fetchone()
            if not cancelled:
                if (last["champion"], last["challenger"], last["capacity"]) == (champion, challenger, capacity):
                    return dict(last)
                raise ValueError("an existing shadow period still pins another model pair or capacity")
            if last["start"] == today.isoformat():
                raise ValueError("start the replacement shadow period on the next IST date")
        db.execute(
            "INSERT INTO shadow_periods VALUES (?, ?, ?, ?, ?)",
            (today.isoformat(), end.isoformat(), champion, challenger, capacity),
        )
    return period(path)


def period(path, start_date=None):
    with _state(path) as db:
        if start_date:
            row = db.execute("SELECT * FROM shadow_periods WHERE start = ?", (start_date,)).fetchone()
        else:
            row = db.execute("SELECT * FROM shadow_periods ORDER BY start DESC LIMIT 1").fetchone()
    if row is None:
        raise ValueError("no matching shadow period")
    return dict(row)


def active_period(path, today):
    if not Path(path).is_file():
        return None
    with _state(path) as db:
        row = db.execute(
            """SELECT * FROM shadow_periods WHERE start <= ? AND finish > ?
               AND start NOT IN (SELECT period FROM shadow_cancellations)
               ORDER BY start DESC LIMIT 1""",
            (today.isoformat(), today.isoformat()),
        ).fetchone()
    return dict(row) if row else None


def cancel(path, pinned, reason):
    with _state(path) as db:
        db.execute("INSERT OR IGNORE INTO shadow_cancellations VALUES (?, ?)", (pinned["start"], reason))


def record(path, pinned, scored_on, scores, now):
    day = scored_on.isoformat()
    captured = now.astimezone(IST).date().isoformat()
    if not day <= captured or not pinned["start"] <= captured < pinned["finish"]:
        raise ValueError("capture must be prospective and within the shadow period")
    if (
        scores.empty or scores["meter_id"].isna().any() or scores["meter_id"].duplicated().any()
        or not scores[["champion", "challenger"]].apply(lambda v: v.between(0, 1)).all().all()
    ):
        raise ValueError("scores require one paired, finite [0, 1] row per meter")
    scores = scores[["meter_id", "champion", "challenger"]].sort_values("meter_id").copy()
    for name in CHANNELS[:2]:
        ordered = scores.sort_values([name, "meter_id"], ascending=[False, True])
        scores[f"{name}_rank"] = pd.Series(range(1, len(ordered) + 1), index=ordered.index)
    payload = scores.to_json(orient="records", double_precision=15)
    capacity = pinned["capacity"]
    with _state(path) as db:
        if db.execute("SELECT 1 FROM shadow_cancellations WHERE period = ?", (pinned["start"],)).fetchone():
            raise ValueError("this shadow period has been cancelled")
        existing = db.execute(
            "SELECT scores, assignments FROM shadow_batches WHERE period = ? AND scored_on = ?",
            (pinned["start"], day),
        ).fetchone()
        if existing:
            if existing["scores"] != payload:
                raise ValueError("the prospective ranking is already frozen for this date")
            return json.loads(existing["assignments"])
        earlier = db.execute("SELECT assignments FROM shadow_batches WHERE period = ?", (pinned["start"],))
        used = {item["meter_id"] for row in earlier for item in json.loads(row["assignments"])}
        available = scores.loc[~scores["meter_id"].isin(used)]
        audit = available.loc[
            available["champion_rank"].gt(capacity) & available["challenger_rank"].gt(capacity)
        ]
        random_ids = audit.sample(n=min(5, capacity // 3, len(audit)), random_state=2024 + scored_on.toordinal())["meter_id"].tolist()
        challenger_ids = (
            available.loc[available["champion_rank"].gt(capacity) & available["challenger_rank"].le(capacity)]
            .sort_values("challenger_rank").head((capacity - len(random_ids)) // 2)["meter_id"].tolist()
        )
        champion_ids = (
            available.loc[available["champion_rank"].le(capacity)]
            .sort_values("champion_rank").head(capacity - len(random_ids) - len(challenger_ids))["meter_id"].tolist()
        )
        assignments = [
            {"meter_id": meter, "channel": channel, "scored_on": day}
            for channel, ids in zip(CHANNELS, (champion_ids, challenger_ids, random_ids))
            for meter in ids
        ]
        db.execute("INSERT INTO shadow_batches VALUES (?, ?, ?, ?, ?)", (
            pinned["start"], day, now.isoformat(), payload, json.dumps(assignments),
        ))
    return assignments


def evaluate(path, pinned, feedback, now):
    ending = date.fromisoformat(pinned["finish"])
    with _state(path) as db:
        cancelled = db.execute("SELECT reason FROM shadow_cancellations WHERE period = ?", (pinned["start"],)).fetchone()
        batches = db.execute(
            "SELECT * FROM shadow_batches WHERE period = ? ORDER BY scored_on", (pinned["start"],)
        ).fetchall()
    labels = {}
    for entry in feedback:
        if entry["outcome"] not in LABEL or not entry.get("created_at"):
            continue
        day = date.fromisoformat(entry["inspected_on"])
        submitted = datetime.fromisoformat(entry["created_at"].replace("Z", "+00:00"))
        if day < ending and submitted <= now and submitted.astimezone(IST).date() >= day:
            labels.setdefault(entry["meter_id"], []).append((day, submitted, LABEL[entry["outcome"]]))
    examples = []
    assigned = dict.fromkeys(CHANNELS, 0)
    for batch in batches:
        timestamp = datetime.fromisoformat(batch["captured_at"])
        ranks = {row["meter_id"]: row for row in json.loads(batch["scores"])}
        for assignment in json.loads(batch["assignments"]):
            meter, channel = assignment["meter_id"], assignment["channel"]
            assigned[channel] += 1
            # Feedback carries a date without a time. Require a later calendar day.
            observed = [
                label for day, submitted, label in labels.get(meter, ())
                if day > timestamp.astimezone(IST).date() and submitted > timestamp
            ]
            if len(set(observed)) == 1:
                examples.append({**ranks[meter], "label": observed[0], "channel": channel})
    counts = {name: sum(row["channel"] == name for row in examples) for name in CHANNELS}
    report = {
        **pinned, "evaluated_at": now.isoformat(), "scored_batches": len(batches),
        "assigned": assigned, "completed": counts, "confirmed": sum(row["label"] for row in examples),
        "status": "pending", "reasons": [],
    }
    if cancelled:
        report.update(status="cancelled", reasons=[cancelled["reason"]])
        return report
    if now.astimezone(IST).date() < ending:
        report["reasons"].append("The 90-day period has not ended.")
        return report
    y = np.asarray([row["label"] for row in examples])
    if min(report["confirmed"], len(y) - report["confirmed"]) < MIN_PER_CLASS:
        report["reasons"].append("Need at least five confirmed and five negative inspected meters.")
    if min(counts.values()) < MIN_PER_CHANNEL:
        report["reasons"].append("Need at least five resolved inspections in every channel.")
    if report["reasons"]:
        report["status"] = "inconclusive"
        return report
    candidate = np.asarray([row["challenger"] for row in examples])
    champion = np.asarray([row["champion"] for row in examples])
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(42)
    draws = np.concatenate([rng.choice(groupset, (1000, len(groupset))) for groupset in groups], axis=1)
    differences = [average_precision_score(y[i], candidate[i]) - average_precision_score(y[i], champion[i]) for i in draws]
    low, high = np.quantile(differences, [0.025, 0.975])
    ap_delta = float(average_precision_score(y, candidate) - average_precision_score(y, champion))
    hits = {
        name: sum(row["label"] and row[f"{name}_rank"] <= pinned["capacity"] for row in examples)
        for name in CHANNELS[:2]
    }
    from .gate import GATE_MARGIN

    report.update(ap_gain=ap_delta, confidence_interval=[float(low), float(high)], top_k_confirmed=hits)
    if ap_delta < GATE_MARGIN or low <= 0 or hits["challenger"] < hits["champion"]:
        report.update(status="inconclusive", reasons=["The paired AP and top-K evidence does not support promotion."])
    else:
        report["status"] = "pass"
    return report


def score_versions(client, pinned, features):
    """Replay the shared unsupervised recipe and apply each pinned supervised fit."""
    from blend import blend_scores
    from config import SUPERVISED_FEATURES
    from models import fit_unsupervised_models
    from .candidate import _recipe_hashes

    bundles = {}
    for name in CHANNELS[:2]:
        version = client.get_model_version(MODEL, pinned[name])
        source = training_report(client, pinned[name])["provenance"]["source_sha256"]
        if source is None or any(source.get(key) != value for key, value in _recipe_hashes().items()):
            raise ValueError("shadow recipe differs from the registered version")
        bundles[name] = joblib.load(client.download_artifacts(
            version.tags["training_run_id"], "candidate_models.joblib"
        ))
    unsupervised, _ = fit_unsupervised_models(features)
    result = features[["meter_id"]].copy()
    for name, bundle in bundles.items():
        supervised = features[["meter_id", "category"]].assign(logistic_probability=0.0)
        if bundle["weight"]:
            supervised["logistic_probability"] = bundle["supervised"]["logistic"].predict_proba(
                features.loc[:, SUPERVISED_FEATURES]
            )[:, 1]
        scores = blend_scores(unsupervised, supervised, weight=bundle["weight"])
        result = result.merge(scores[["meter_id", "score"]].rename(columns={"score": name}), on="meter_id")
    return result


def monthly_features(as_of, readings_path, prep_dir, metadata_dir):
    from features import build_features
    from monthly_readings import reading_files
    from train import _read_inputs
    from .candidate import prepare_observed_hours

    inputs = _read_inputs(prep_dir, metadata_dir, include_labels=False, include_readings=False)
    readings = prepare_observed_hours(pd.concat(
        [pd.read_csv(path) for path in reading_files(readings_path, as_of)], ignore_index=True,
    ))
    if readings["ts_start"].max().tz_convert(IST).date() < as_of:
        raise ValueError("meter readings do not cover the requested scoring date")
    return build_features(
        readings, inputs["meters"], inputs["feeder_load"], inputs["weather"], as_of,
        feeders=inputs["feeders"], outage_masks=inputs["outages"], holidays=inputs["holidays"],
    )


def rollback_signal(feedback, model_version, since, through, reference_rate, margin):
    if not 0 <= margin <= reference_rate <= 1 or since > through:
        raise ValueError("invalid monitoring dates or confirmed-rate thresholds")
    latest = {}
    for item in sorted(feedback, key=lambda row: (row["inspected_on"], row.get("created_at") or "")):
        if item["model_version"] != model_version or item["outcome"] not in LABEL:
            continue
        if since <= date.fromisoformat(item["inspected_on"]) <= through:
            latest[item["meter_id"]] = LABEL[item["outcome"]]
    count, confirmed = len(latest), sum(latest.values())
    rate = confirmed / count if count else None
    status = "insufficient_data" if count < 30 else (
        "review_rollback" if rate < reference_rate - margin else "within_threshold"
    )
    return {
        "model_version": model_version, "since": since.isoformat(), "through": through.isoformat(),
        "completed": count, "confirmed": confirmed, "observed_rate": rate,
        "reference_rate": reference_rate, "margin": margin, "status": status,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--tracking-uri")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("start").add_argument("--capacity", type=int, default=20)
    scoring = actions.add_parser("score")
    scoring.add_argument("--scored-on", required=True, type=date.fromisoformat)
    source = scoring.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path, help="Point-in-time meter feature CSV")
    source.add_argument("--standard-readings", type=Path, help="Standardized CSV or monthly directory")
    from .config import PROCESSED_DIR, RAW_DIR
    scoring.add_argument("--prep-dir", type=Path, default=PROCESSED_DIR / "prep")
    scoring.add_argument("--metadata-dir", type=Path, default=RAW_DIR)
    report = actions.add_parser("evaluate")
    report.add_argument("--start")
    monitor = actions.add_parser("monitor")
    monitor.add_argument("--since", type=date.fromisoformat, required=True)
    monitor.add_argument("--reference-rate", type=float, required=True)
    monitor.add_argument("--margin", type=float, default=0.05)
    actions.add_parser("status")
    args = parser.parse_args()
    client = connect(args.tracking_uri)
    now = datetime.now(timezone.utc)
    try:
        if args.action == "start":
            champion, challenger = alias(client, CHAMPION), alias(client, CHALLENGER)
            if not champion or not challenger:
                raise ValueError("initialize the champion and register a challenger first")
            result = start(args.db, str(champion.version), str(challenger.version), args.capacity, now.astimezone(IST).date())
            client.set_registered_model_tag(MODEL, "shadow_policy", "required")
            client.set_model_version_tag(MODEL, challenger.version, "shadow_required", "true")
        elif args.action == "score":
            pinned = period(args.db)
            active = alias(client, CHAMPION)
            if not active or str(active.version) != pinned["champion"]:
                cancel(args.db, pinned, "The serving champion changed during the period.")
                raise ValueError("the serving champion changed; this pair cannot collect new evidence")
            if args.features:
                features = pd.read_csv(args.features)
                if set(features.pop("feature_as_of")) != {args.scored_on.isoformat()}:
                    raise ValueError("features must all carry the declared feature_as_of date")
            else:
                features = monthly_features(args.scored_on, args.standard_readings, args.prep_dir, args.metadata_dir)
            paired_scores = score_versions(client, pinned, features)
            result = record(args.db, pinned, args.scored_on, paired_scores, datetime.now(timezone.utc))
            active_candidate = client.get_model_version(MODEL, pinned["challenger"])
            client.log_dict(
                active_candidate.tags["training_run_id"], {"assignments": result, "pair": pinned},
                f"shadow/{pinned['start']}/batches/{args.scored_on.isoformat()}.json",
            )
        elif args.action == "evaluate":
            pinned = period(args.db, args.start)
            feedback = SQLiteFeedbackRepository(Settings.from_env().feedback_db_path).list_feedback()
            result = evaluate(args.db, pinned, feedback, now)
            candidate = client.get_model_version(MODEL, pinned["challenger"])
            client.log_dict(candidate.tags["training_run_id"], result, f"shadow/{pinned['start']}/{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
        elif args.action == "monitor":
            champion = alias(client, CHAMPION)
            if champion is None:
                raise ValueError("no champion to monitor")
            feedback = SQLiteFeedbackRepository(Settings.from_env().feedback_db_path).list_feedback()
            result = rollback_signal(
                feedback, f"{MODEL}/{champion.version}", args.since,
                now.astimezone(IST).date(), args.reference_rate, args.margin,
            )
            client.log_dict(champion.tags["training_run_id"], result, f"monitor/{now.strftime('%Y%m%dT%H%M%S%fZ')}.json")
        else:
            result = period(args.db)
        print(json.dumps(result, indent=2))
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
