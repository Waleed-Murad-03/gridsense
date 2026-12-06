# Outage rule for the forecast service

**Decision (Diya, 2026-12-06):** keep outage hours in the data, mark them, and leave them out of training and scoring.

## The rule

Outage hours are **masked**: when a training or evaluation window has target hours that are outage hours, those target hours are **excluded from the training loss and from all scoring** (WAPE, RMSE, baselines, charts of error). The load values themselves are kept unchanged.

**Why:** during an outage the feeder delivers no power (159 hours are exactly 0 kW). That is real, but it is not demand. A model trained on those zeros would learn random drops it cannot predict, and scoring on them would punish the model for outages it was never meant to forecast.

## How outage hours are marked

`data/processed/forecast/clean_load.csv` has two extra columns:

| Column | Meaning |
|---|---|
| `is_outage` | True for every hour inside an outage in `outage_events.csv`, **including the final partial hour** |
| `is_planned_outage` | True when that outage is planned maintenance (`planned = 1`) |

Outage times in `outage_events.csv` are Indian time; they are converted to UTC before matching `ts_start`. An hour counts as an outage hour if any part of it is inside the outage (start hour rounded down to the whole hour, end time exclusive).

## Size

- 59 outages → **218 feeder-hours flagged**, **about 0.1%** (0.118%) of the 184,032 feeder-hours. 40 of them are planned.
- All 159 zero loads fall inside outages; none outside.
- The other 59 outage hours have normal or partly reduced load (power returned during the hour), plus 1 hour that was missing in the raw file and was interpolated (`is_estimated = True`).

| Feeder | F01 | F02 | F03 | F04 | F05 | F06 | F07 | F08 | F09 | F10 | F11 | F12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Outage hours | 18 | 19 | 12 | 19 | 10 | 21 | 18 | 17 | 15 | 16 | 28 | 25 |
| of which planned | 2 | 0 | 3 | 9 | 0 | 3 | 0 | 0 | 7 | 3 | 11 | 2 |
| Zero-load hours | 12 | 14 | 8 | 13 | 7 | 16 | 14 | 12 | 11 | 12 | 22 | 18 |

## Notes

- Outage hours can still be used as **input history** (the model sees them in its look-back window, with `is_outage` as a feature if useful). Only the **targets** are masked.
- The hidden review period (Oct–Dec 2024) has no outage list, so the model cannot know about future outages. Masking keeps the score about demand, not outages.
- No team document covers outages yet; this note should be shared with the team.
