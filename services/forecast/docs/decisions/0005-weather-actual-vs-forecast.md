# 0005: Train on actual weather; measure what forecast weather would cost

**Status:** decided, with a known limit · **Owner:** Diya · **Sources:** `reports/error_analysis.md` (section 4), `reports/data_preparation.md`, `MODEL_CARD.md` (sections 10 and 13), `app/repositories/forecast_data.py`

## Context
Temperature for the 24 target hours is a key input: hotter days use more electricity (correlation **0.71–0.90** by zone in the EDA).
At midnight, tomorrow's temperature is not measured yet; in real use it has to come from a **weather forecast**, which has errors. The data only has measured temperature, with no archived weather forecasts.

## Options
- **Train and test on actual (measured) temperature**, and measure separately how much forecast errors would hurt.
- **Train on temperature with added noise**, so the model gets used to imperfect weather.
- **Leave target-hour temperature out**, and use only past weather.

## Decision
Training and testing use the **actual measured temperature** for the 24 target hours. A **sensitivity test** adds random errors to that temperature (10 repeats each) and scores the LSTM and Ridge again.
Today the service also reads the measured temperature from the cleaned data table; a real weather forecast feed is not built yet.

## Why and trade-off
- **Result:** no error **3.39%** (Ridge **4.56%**); ±1 °C **3.46–3.48%** (Ridge **4.59%**); ±2 °C **3.65–3.71%** (Ridge **4.68%**). Even with a 2 °C error all day the LSTM (**3.7%**) beats Ridge with perfect weather (**4.6%**).
- The LSTM leans on temperature about twice as much as Ridge, so it loses more when the temperature is wrong, but it stays ahead. Dropping temperature would throw away what moves the day-to-day level.
- **Known limit:** the reported **3.39%** is with perfect weather; **expect about 3.5–3.7%** in real use. Training with noisy temperature or archived forecasts is listed as an improvement, not done.
