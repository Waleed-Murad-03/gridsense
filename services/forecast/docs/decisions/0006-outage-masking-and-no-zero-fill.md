# 0006: Mask outage hours from the loss; never fill missing load with zero

**Status:** decided (outage rule approved 2026-12-06) · **Owner:** Diya · **Sources:** `reports/outage_rule.md`, `reports/error_analysis.md` (section 2), `MODEL_CARD.md` (section 3), `reports/data_preparation.md`, `docs/data-rules.md`

## Context
**59** outages cover **218** feeder-hours (about **0.1%**); **159** of them are exactly 0 kW. That load is real, but it is not demand, and outages cannot be forecast.
Some hours are also simply missing from the raw data. The team rule (`docs/data-rules.md`) is: never fill missing values with zero.

## Options
- **Outages:** delete the hours; keep them as normal targets; or keep them, flag them and leave them out of the loss and scores.
- **Missing hours:** fill with zero; interpolate every gap; or interpolate only short gaps and leave long ones empty.

## Decision
- **Outage hours are kept and flagged** (`is_outage`, `is_planned_outage`). As **targets** they are **masked** out of the training loss and every score. As **past input** they stay, with the flag.
- **Gaps of 1–2 hours** are interpolated and marked `is_estimated = True` (**2,110** load hours). **Longer gaps stay empty** (**121** load hours; longest **120 h**, F10, 10–14 Nov 2023). Nothing is ever set to zero.
- A window, or a live forecast, that needs an empty hour is **skipped or refused**, never guessed.

## Why and trade-off
- Training on outage zeros would teach the model random drops it cannot predict, and scoring on them would punish it for outages it was never meant to forecast. With the flag, an outage in the look-back week barely matters (**3.42%** vs **3.39%** WAPE).
- A zero would look like a real 0 kW reading and pull the forecast down; an empty hour is honest. Short gaps are safe to interpolate; a long gap is not.
- **Given up:** **12** F10 training windows were skipped, and because the F10 gap covers Diwali (12 Nov 2023), the model has never seen F10's Diwali load. A feeder with a long gap gets no forecast until it has a full week again. Outages themselves are not forecast.
