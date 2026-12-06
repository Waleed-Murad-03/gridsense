# 0004: Scale load by each feeder's rated_kw; fit the temperature scaler on training data only

**Status:** decided · **Owner:** Diya · **Sources:** `reports/data_preparation.md` (Scaling), `reports/eda_notes.md` (section 5), `MODEL_CARD.md` (sections 5 and 6)

## Context
Feeders range from **65 to 339 kW** rated, and one model is trained on all 12. Neural networks learn best when inputs are on a similar small scale.
Any scaler that is fitted on data must not see validation or test data, or the scores would be too good to be true.

## Options
- **One global scaler** for all load values.
- **A fitted scaler per feeder** (mean and std of each feeder's load).
- **Divide by `rated_kw`**, a fixed feeder property from `feeders.csv`.

## Decision
- **Load ÷ the feeder's `rated_kw`**, per feeder. To get kW back, multiply by `rated_kw`. The loss is weighted by `rated_kw`, so it matches WAPE in kW.
- **Temperature** is standardised with the mean and std of the **training period only** (2 Jan 2023 – 31 Mar 2024): **26.52 °C** and **4.23 °C**.
- Both model versions use this same scaler (`scaler.json`).

## Why and trade-off
- A global scaler would let the big Industrial feeders dominate the training loss. As a share of `rated_kw`, all feeders sit in the same range (average **36–44%**, peak about **74%**), so one shared model can learn from all 12.
- `rated_kw` needs no fitting, so it cannot leak anything from validation or test. The temperature mean equals the training mean; validation (**27.80 °C**) and test (**24.15 °C**) were not used. The leak check (`tests/test_no_leakage.py`) checks the scaler.
- **Given up:** if a feeder is re-rated, its inputs change meaning, so the model must be retrained (this is a retrain trigger in 0007). `lstm-v1-full` keeps the old temperature scaler rather than refitting on newer data, so both versions read inputs the same way.
