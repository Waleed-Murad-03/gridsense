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

Load readings and feedback throughout the quarter. At each calendar
quarter-end, train, evaluate and register one candidate. Estimate the
supervised blend weight on earlier windows, reserving the later inspection
holdout from both fitting and weight selection. Record the offline gate in
the same run. Platform makes the promotion decision, and insufficient
holdout evidence leaves the champion in place.

The local registry supports a versioned ranking bundle and alias rollback.
The offline gate compares same-cohort average precision against the peer
baseline and, when available, a reproduced champion recipe. See the
[registry and retraining decision](../../docs/decisions/0008-anomaly-retraining-and-registry.md).

The [optional shadow workflow](README.md#90-day-shadow-period-optional)
preserves prospective scores for a fixed pair and tracks champion-ranked,
challenger-only and random-audit inspections. Routine promotion uses the
quarterly offline gate.
