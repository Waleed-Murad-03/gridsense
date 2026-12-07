# Anomaly evaluation report

The existing August 10 cutoff used 58 training inspections with six
confirmed cases and 26 later inspections with four confirmed cases.
Saved average precision is 0.775 for the baseline, 0.917 for Isolation
Forest and 0.793 for the blend. The baseline and blend recover three of
the four confirmed holdout meters at K=20. The separate nested experiment
selected a zero supervised weight. These results use a small, selected,
synthetic cohort. Training features computed at the common cutoff can
include observations after an earlier inspection.
[Holdout results](../../../data/processed/anomaly/scores/temporal_holdout_summary.csv) ·
[Blend results](../../../data/processed/anomaly/scores/blend_weight_summary.csv)

The challenger freezes the ranking at the cutoff and keeps supervised
training and holdout meters disjoint. Category statistics can still use
historic, unlabelled readings from the known meter population. The report
records average precision on the inspected cohort, observed Precision@K
as a lower bound, and Recall@K for confirmed holdout meters. It reports
unscored observations and unavailable metrics. At K=12, 20 and 25 the report
also gives counts of confirmed hits, verified false positives and unverified
alerts. Precision among inspected meters divides confirmed hits by all
verified outcomes in the queue. It reflects inspection selection and may
differ from precision on the full ranked roster. Review `review_status` in
`holdout_queue.csv` for the outcome attributed to each ranked meter.
Use the same evaluation on the supplied trainer holdout once it is released.

The checked-in historical `top20_false_positives.csv` includes never-inspected
meters. Use its `label_status` column when reading that historical file. New
runs of the legacy reproduction report verified negative outcomes in
`top20_false_positives.csv` and unknown outcomes in `top20_unverified_alerts.csv`.

## Candidate verification on the supplied data

MLflow run `f4e76b363d0e41b4a4643cd80d9db4d4` produced 600 scores as of
September 30, 2024, using 84 historical labels (10 confirmed). An isolated,
empty feedback store made the run reproducible from the supplied labels.
For the August 10 forward check, 58 earlier training meters were disjoint
from the 26 later inspected meters, including four confirmed cases. The
fixed-cutoff ranking used the same cohort for every method. K=20 is a
provisional evaluation capacity until the trainers confirm the operational K.

| Method | Inspected PR-AUC (AP) [95% interval] | Observed Precision@20 lower bound | Recall@20 of known positives | Verified coverage @20 | Lift among inspected @20 |
|---|---:|---:|---:|---:|---:|
| Robust peer baseline | 0.775 [0.500, 1.000] | 15% | 75% | 6/20 | 3.25 |
| Isolation Forest | 0.917 [0.722, 1.000] | 15% | 75% | 3/20 | 6.50 |
| Local Outlier Factor | 0.451 [0.300, 1.000] | 10% | 50% | 5/20 | 2.60 |
| Logistic Regression | 0.523 [0.245, 1.000] | 15% | 75% | 4/20 | 4.88 |
| Random Forest | 0.258 [0.142, 0.652] | 5% | 25% | 2/20 | 3.25 |
| Blend (supervised weight 0.0) | 0.793 [0.515, 1.000] | 15% | 75% | 6/20 | 3.25 |

PR-AUC is reported as average precision. The intervals use 1,000 paired,
label-stratified meter resamples with seed 42. The blend found three of
four known positives at K=20, with a Wilson 95% interval of 30% to 95%.
These intervals reflect variation within the observed cohort. The
26 inspected meters cover 4.3% of the roster and were selectively
inspected. Lift divides precision among verified top-K cases by 4/26,
the prevalence within the inspected holdout. Full-roster lift is unavailable.
The precision lower bound counts only confirmed hits over all K slots.

The blend had one usable rolling window and selected zero supervised weight.
Isolation Forest had the highest holdout AP and recovered the same number
of confirmed cases at K=20 as the peer baseline and the blend. The small,
selectively inspected cohort leaves the ranking comparison uncertain.
The published ranking continues to serve. The held-back October–December
2024 data and final review labels are required for an independent check
when the trainers release them.

### Verified false-positive cases

| Meter and rank | Peer deviations shown for the alert | Inspection result |
|---|---|---|
| M000521 at 12 | Upward consumption step and low load factor relative to household peers | Verified false positive on September 12 |
| M000284 at 13 | Upward step and low load factor | Verified false positive on August 30 |
| M000130 at 20 | Downward step and low load factor | Verified false positive on September 18 |

The labels contain outcomes and dates. The underlying causes of these
consumption patterns are unavailable. The candidate saved all three in
`verified_false_positives.csv`. The 14 unverified alerts in its first 20
remain separate in `holdout_queue.csv`.

### Reproduce and trace the run

Use the command in the [README](../README.md#feedback-challenger) with
`--inspection-capacity 20 --build-history` and an isolated
`ANOMALY_FEEDBACK_DB` with no additional records. The MLflow report logs
input and source hashes, seed, label IDs, and the eligible label digest
`fc60365cc151b63d43b35ab013e98ce7226cee269cbe06fe834d650047fdad27`.
The run used local source edits on base commit `2a3cf4e`. Its source hashes
identify the files used by the run.
