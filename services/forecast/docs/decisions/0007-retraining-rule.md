# 0007: When to retrain, and the quality gate before a new model is used

**Status:** proposed rule (not automated yet) · **Owner:** Diya · **Source:** `MODEL_CARD.md` (section 12), `reports/rolling_origin.md`

## Context
Load patterns drift and new months of data arrive. The production model (`lstm-v1-full`) was trained on data up to 29 Sep 2024, so it needs a clear rule for when to retrain and how to check a new model before it replaces the old one.

## Options
- **Retrain on a fixed timetable only** (for example monthly).
- **Retrain only when accuracy drops** (a WAPE threshold).
- **Both, plus a quality gate** that a new model must pass before it is used.

## Decision
- **Monitor daily:** compare yesterday's forecasts with actuals (outage hours excluded) and keep a **rolling 14-day WAPE**, overall and per feeder.
- **Retrain when:** the 14-day WAPE stays above **4.5%** overall, or above **7%** for one feeder, for **3 days in a row**; at least **once a month** on all data up to yesterday; or when cleaning rules, data contracts or feeders change (added or re-rated).
- **How:** same settings, a fixed **36** epochs, the same leak test; label clearly (e.g. `lstm-v1-full-2024-11-01`). A new `v2` label only for changed settings or features, evaluated again like `lstm-v1`.
- **Quality gate before promotion:** tests pass (`test_no_leakage.py`, `test_predict.py`); a hold-back check (retrain without the last **4** weeks and score them) must beat Ridge and not be worse than the current model; logged in MLflow. Keep the previous version for rollback.

## Why and trade-off
- In testing, the 4-week WAPE never went above **3.5%**, and **4.5%** is about Ridge's level, so crossing it means the model has lost its advantage. Three days in a row avoids reacting to one bad day.
- The monthly retrain keeps recent months in the model; a full retrain takes about **18.7 min** on this laptop, so the cost is small.
- **Given up:** a WAPE threshold alone must never swap in a new model without the gate, so promotion is slower. None of this is automated yet.
