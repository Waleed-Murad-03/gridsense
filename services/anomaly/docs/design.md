# Anomaly design decisions

```mermaid
flowchart LR
    Readings[Standardized hourly readings] --> Features[Features by scoring date]
    Inbox[Anomaly Inbox] --> API[Anomaly API]
    API --> Labels[(Inspection feedback)]
    Labels --> Snapshots[Pre-inspection weekly snapshots]
    Features --> Snapshots
    Snapshots --> Candidate[Candidate MLflow run]
    Candidate --> Gate[Platform gate]
    Published[(Published scores and history)] --> API
```

The candidate uses the Sunday strictly before each inspection. Weekly
snapshots reuse feature calculations, with up to a week of lag. The
standardized stream avoids a spike threshold fitted across the full
historical period. The current mean kWh must have observed data.

Pool all eligible inspection dates, preserving repeat inspections while
excluding duplicate or conflicting same-day outcomes. Keep each meter's
snapshots together when tuning the supervised classifier. Weight each
inspection inversely by its meter's observation count before the
class weighting. In the rolling
evaluation, reserve each meter for one validation window and exclude its
group from earlier fits. Only feedback recorded by the cutoff enters
evaluation training. Legacy inspection dates are the earliest known
availability.

Use earlier windows to choose a weight for each outer window. The final
weight must show improvement over zero with paired resampling by meter and
must preserve the number of confirmed cases found at the configured inspection
capacity (default K=20). The separate
forward check selects its weight using only windows that ended by its
cutoff. Release decisions stay with the Platform gate.

## Decision 1 — Use separate inputs for feature snapshots and chart totals

- **Context:** Fitting a spike threshold on the full period reveals future readings to historical scoring. The chart also needs the agreed preparation rules for valid consumption.
- **Options considered:** Feed both paths from the prepared stream, feed both from standardized readings, or select the input separately.
- **Decision:** Build historical model features from the standardized stream truncated at each scoring cutoff. Build chart totals from prepared readings after quarantine and estimated-hour marking.
- **Consequences:** Scoring and chart history use different input files. A quarantined or estimated hour creates a chart gap and removes that meter from the day's peer band.

A new meter with zero observed hours has undefined consumption, peer
deviation, and silence duration. A long gap can make week-change and
step features unavailable while older observed consumption remains
usable. Feeder energy balance uses only complete feeder-hours. Isolation
Forest and LOF impute missing model inputs from the category median.
Consequently, a new meter can receive a roster rank with limited evidence.
The supervised training builder excludes inspections whose feature
snapshot has no observed consumption.

## Decision 2 — Evaluate new supervised weights on later meters and dates

- **Context:** Repeat inspections and the small number of confirmed cases can make estimates unstable.
- **Options considered:** Random cross-validation, a fixed supervised weight, and rolling grouped validation with a separate forward check.
- **Decision:** Use rolling grouped validation for weight choice and a frozen forward check for reporting. Restrict persisted labels to the records available by the scoring date.
- **Consequences:** Small cohorts can leave the supervised weight at zero. A local candidate run still records its fitted classifiers and evaluation evidence for Platform.

## Decision 3 — Keep the operational queue and model evaluation distinct

- **Context:** Most inspection labels come from an earlier selection process. Operators need a capacity-limited queue and some audit coverage.
- **Options considered:** Use ranked picks only, randomly sample the whole queue, or reserve up to five audit slots when capacity reaches 20.
- **Decision:** Preserve raw ranked top K for evaluation. Apply the audit slots only in Inbox queue mode.
- **Consequences:** The displayed queue can contain lower-ranked meters, which are marked as audit picks. A real operating capacity and representative outcomes are needed for a reliable field-performance estimate.
