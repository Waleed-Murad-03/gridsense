# 0001: Look back 168 hours (one week)

**Status:** decided · **Owner:** Diya · **Sources:** `reports/eda_notes.md` (section 6), `reports/data_preparation.md`, `MODEL_CARD.md` (sections 2, 4 and 11)

## Context
Each forecast is made at 00:00 India time for the next 24 hours. The model needs some past load as input, so I had to choose how many past hours it sees.
Longer history gives the model more to learn from, but each window needs every one of those hours to be present.

## Options
- **24 hours (one day):** the shortest look-back, but "yesterday" is often a different kind of day (Friday before Saturday).
- **168 hours (one week):** every weekday and the weekend once, including the same hour last week.
- **336 hours (two weeks) or more:** more history, but each window needs more complete data.

## Decision
The model looks back **168 hours** (one week) before the forecast time, with 10 inputs per hour (`X_past` is 168 × 10).
The decoder also gets the load at the same hour yesterday and the same hour last week, both taken from this window.

## Why and trade-off
- In the training-period EDA, load correlates **0.90** with 24 hours earlier, **0.94** with one week earlier, and **0.94** with two weeks earlier. One week repeats better than one day, and two weeks adds nothing more.
- Copying the same hour last week alone gives **7.0%** WAPE in the EDA (copying yesterday: 10.2%), so a week of history already holds most of the pattern.
- **Given up:** the first 6 days (2–7 Jan 2023) cannot be used as targets (**72** windows skipped), and a forecast is refused when any load hour in the past week is empty, so a long data gap blocks a feeder until a full week is back.
