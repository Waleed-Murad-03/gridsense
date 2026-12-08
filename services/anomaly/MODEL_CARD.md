# Anomaly Intelligence model card

The model ranks meters for an inspection queue. It uses hourly energy,
meter category and feeder, feeder load, weather, and inspection outcomes.
The [source data card](../../data/DATA_CARD.md) describes the synthetic
relationships, data quality, and held-back review period.

The baseline measures robust feature deviations within category. Isolation
Forest and LOF provide complementary unsupervised ranks. The supervised
comparisons use class-weighted logistic regression and Random Forest.
Scores include a model version, run ID, rank, and peer-deviation reasons.
The reason chips summarize peer signals. Operators use inspections to
determine causes, including vacancies, meter failures, and possible tampering.

The saved August evaluation has 26 inspected meters and four positives.
See the [evaluation report](docs/evaluation.md) for measured results and
limits. Outages, short history, incomplete coverage, and inspection
selection can affect the results.

Check once per successful monthly load. Retrain with at least 20 new eligible
inspections including five confirmed, or when reviewed evidence supports a
drift, performance, or process-change trigger. A successful scheduled
retrain starts a four-week cooldown. Pool eligible historical and new
inspections. Re-test supervised weights of 0, 0.25, 0.5 and 0.75 on every
run and keep zero without a supported improvement. Use a separate frozen
forward check alongside the rolling evaluation. Platform makes the
promotion decision.

The local registry supports a versioned ranking bundle and alias rollback.
The offline gate compares same-cohort average precision against the peer
baseline and, when available, a reproduced champion recipe. See the
[registry and retraining decision](../../docs/decisions/0008-anomaly-retraining-and-registry.md).

The [shadow workflow](README.md#90-day-shadow-period) now implements that
later phase. It preserves prospective scores for a fixed pair, tracks
champion-ranked, challenger-only and random-audit inspections, and requires
both offline and 90-day evidence before promoting an enrolled challenger.
