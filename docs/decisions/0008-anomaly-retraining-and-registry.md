# 0008: When to refit and promote the anomaly ranking

**Status:** implemented locally · **Owner:** Anomaly Intelligence · **Source:** `services/anomaly/MODEL_CARD.md`

## Context

Each scoring date produces a fresh feature table with one row per meter. The detectors use these rows and the classifiers learn from labelled inspections. The limited, selectively inspected holdout often cannot distinguish two rankings.

## Options

- Retrain both components on a fixed calendar.
- Schedule independent supervised and unsupervised jobs.
- Check monthly for evidence and build one challenger with the existing recipe.

## Decision

- Standardize the incoming reading shard, replace its IST month partition on correction, and calculate fresh features across the available history. Keep the existing feature recipe and supervised input policy.
- After each successful monthly load, check for **20 new eligible labels with five confirmed cases**, reviewed input drift or declining top-K yield, or an explicit process change. Allow at least **four weeks** between successful scheduled fits. The thresholds limit small updates and tie evaluation to the inspection workload.
- Register the fitted bundle and versioned ranking snapshot under `gridsense-anomaly` (Forecast naming convention) with `challenger` and `champion` aliases. Promotion checks complete coverage of the 600-meter roster, bounded scores, unique ranks, and AP above the peer baseline. Against an existing champion, require identical frozen data and cohort identity, an AP gain of at least **0.02** and more than one paired standard error, and at most **10% relative recall loss** in any category with confirmed holdout cases. Too few positives leave the standard error unavailable and block promotion against an existing champion. A first model must still beat the baseline and pass score checks.
- Store the previous champion version on promotion. Rollback restores that version by moving the alias.

## Why and trade-off

A single job simplifies operating the refits. A paired comparison using one frozen cohort avoids comparing metrics from different datasets. The prior recipe is evaluated with its prior eligible fitting labels and blend weight, and the evaluator refuses to reproduce a changed algorithm with the current recipe. The API continues to serve its configured score bundle. Platform owns the production release and reload.

Shadow scoring, separate inspection channels, a 90-day bootstrap decision, and a rollback signals report are design ideas for a later phase.
