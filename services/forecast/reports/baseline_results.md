# Baseline results

Code: `src/baselines.py` (models) and `src/evaluation.py` (shared scoring). Tables: `reports/results/*.csv`. Every run is logged in MLflow (experiment `gridsense-forecast`, local store `services/forecast/mlflow.db`).

## Test setup (the same for every model, including the LSTM later)

- **Windows:** `data/processed/forecast/windows/{validation,test}.npz`, 1,092 windows each (12 feeders × 91 days). One forecast per feeder per day, made at 00:00 IST for the 24 hours of that day, using the 168 hours before.
- **Units:** predictions and actuals are converted to **kW** (scaled load × rated_kw).
- **Outage hours excluded** with the mask (10 hours in validation, 34 in test). **Estimated hours kept.**
- **Metrics,** pooled over all feeders and hours: **WAPE** (headline) = total absolute error ÷ total actual load; **MAE** (average error in kW); **RMSE** (like MAE but punishes big misses more).
- **Breakdowns:** WAPE per feeder, per hour of day (IST), and holiday vs non-holiday days.

## The three baselines

1. **Same hour yesterday:** copy the load 24 hours earlier.
2. **Same hour last week:** copy the load 168 hours earlier.
3. **Ridge regression:** a linear model on:
   - lag loads (same hour yesterday and last week), last hour, 24-hour and 168-hour averages
   - known-future temperature (and its square), hour of day, weekday, weekend, holiday, feeder
   - day-type and outage flags of the copied hours, plus a few combinations (e.g. holiday × last week's load)

   Fitted on training windows only (outage targets left out). The regularisation strength was chosen on validation only (see below).

## Overall scores

| Model | Validation WAPE | Validation MAE (kW) | Validation RMSE (kW) | **Test WAPE** | Test MAE (kW) | Test RMSE (kW) |
|---|---|---|---|---|---|---|
| Same hour yesterday | 11.15% | 7.67 | 14.47 | 10.64% | 7.10 | 13.15 |
| Same hour last week | 7.57% | 5.21 | 11.68 | 6.54% | 4.36 | 9.17 |
| **Ridge** | **4.73%** | **3.26** | **5.02** | **4.56%** | **3.05** | **4.58** |

**Best baseline: Ridge.** Compared with the next best (last week):
- **Validation:** WAPE drops by 2.8 points (7.57% → 4.73%), **37% less error**.
- **Test:** WAPE drops by 2.0 points (6.54% → 4.56%), **30% less error**.
- RMSE is halved, because Ridge avoids the big misses on holidays.

## Holidays vs normal days (WAPE)

| Split | Day type | Yesterday | Last week | Ridge |
|---|---|---|---|---|
| Validation | Holiday (2 days) | 83.8% | 82.7% | **19.4%** |
| Validation | Normal | 10.2% | 6.6% | **4.5%** |
| Test | Holiday (2 days) | 82.4% | 68.1% | **16.0%** |
| Test | Normal | 9.7% | 5.7% | **4.4%** |

The copy baselines fail badly on holidays: they copy a normal day, while holiday load is about 40% lower. Ridge knows tomorrow is a holiday, so it cuts the error by about four-fifths. Holiday results rest on only 2 days per split (24 windows), so they are noisy.

## Per feeder (test WAPE)

| Model | F01 | F02 | F03 | F04 | F05 | F06 | F07 | F08 | F09 | F10 | F11 | F12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Yesterday | 7.3 | 11.7 | 9.7 | 8.1 | 6.9 | 4.1 | 12.0 | 11.7 | 11.0 | 12.0 | 11.4 | 11.3 |
| Last week | 5.5 | 8.7 | 6.2 | 7.3 | 5.1 | **3.7** | 6.1 | 6.8 | 6.7 | 6.8 | 6.1 | 6.4 |
| Ridge | **4.3** | **5.7** | **3.9** | **5.9** | **4.5** | 5.7 | **4.5** | **4.4** | **4.4** | **4.8** | **3.8** | **4.2** |

Ridge wins on 11 of 12 feeders. The exception is **F06**, the Hills feeder with an unusual evening-peak shape: Ridge uses one shared daily shape for all feeders, which does not fit F06, while "last week" copies F06's own shape. The same happens on validation (6.4% vs 5.3%). A model with a **feeder embedding** (the LSTM) should handle this.

## By hour of day

- The copy baselines are worst in the **daytime (09:00–15:00)**, where load changes most from day to day.
- Ridge's weakest hours are **night hours (around 03:00)**, at about 5.3–5.6%: load is small then, so the same kW error is a bigger percentage.
- Full tables: `reports/results/by_hour.csv`.

## Regularisation (Ridge)

**In simple words:** a linear model gives each input a weight. With many related inputs (yesterday's load, last week's load, averages…) it can start giving some of them extreme weights that fit training data perfectly but swing wildly on new data. **Regularisation adds a penalty for large weights**, so the model prefers small, sensible weights unless the data really needs a big one. The strength `alpha` sets how strong that penalty is: 0 means none, very large means all weights squeezed toward zero.

**How alpha was chosen (validation only):** 11 values from 0.01 to 10,000 were tried, each fitted on train and scored on validation (`reports/results/ridge_alpha_search.csv`). Validation WAPE is flat at 4.73% from 0.01 to 30, then gets worse (5.16% at 10,000). With 128,850 training rows (window-hours, outage targets left out) and 89 inputs there is plenty of data, so little regularisation is needed. Among the near-ties, the **strongest** one (**alpha = 30**) was chosen, the safer choice when scores are equal. Test was not used for this choice.

## In plain words

Copying yesterday is the weakest guess (about 11% error) because yesterday is often a different kind of day, like Sunday before a Monday. Copying the same hour last week is much better (about 7%) because it compares like with like, but it still fails badly on holidays and when the weather changes. Ridge combines both copies with knowledge of what kind of day tomorrow is, the temperature and recent load, and learns how much to trust each. That brings the error down to about 4.6% on unseen test data, and cuts holiday errors from about 70–80% to under 20%. **4.56% test WAPE is the number the LSTM has to beat.** The places with the most room to improve are holidays and feeders with an unusual shape, like F06.

## Notes and limits

- Actual weather is used for the target hours. With real weather forecasts, errors would be somewhat higher for Ridge (and the LSTM), not for the copy baselines.
- The copy baselines sometimes copy an outage hour (zero load) into a normal day. Ridge has flags for this.
- Holiday results rest on very few days.
