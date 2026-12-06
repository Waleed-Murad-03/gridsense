# Evaluation depth: leak check, rolling-origin evaluation, skill and speed

Code: `tests/test_no_leakage.py`, `src/rolling_origin.py`. Tables: `reports/results/rolling_origin*.csv`, `reports/results/speed.csv`. Chart: `reports/figures/11_rolling_origin.png`. All runs are logged in MLflow (`gridsense-forecast`: `rolling_<cutoff>`, `rolling_summary`, `speed`).

## a) Leak check

`python tests/test_no_leakage.py` (4 checks, all pass; exits with an error if any fails):

1. **Poisoning test**
   - **Setup:** for 10 forecast days spread over train, validation and test (119 windows), every load, outage and estimate value **at or after midnight** is overwritten with absurd numbers. So is every feature beyond the 24 target hours. Then the windows are rebuilt with the real code.
   - **Check:** the model inputs (past window and known-future features) and a model's predictions must be **identical**, while the targets must change (proving the poison landed).
2. **Decoder lags:** the "same hour yesterday" and "same hour last week" values the decoder receives come from hours −24…−1 and −168…−145 before midnight, never later.
3. **Known-future features** are only temperature and calendar (no load, outage or estimate flags).
4. **The scaler** was fitted only on data before the first forecast.

**The test can catch a leak:** with a deliberately planted 1-hour leak (past window shifted to include midnight), the poisoning test fails immediately.

## b) Rolling-origin evaluation

At 6 cut-off dates (all Mondays), each model was retrained on **all data strictly before the cut-off** (from 2 Jan 2023) and forecast the **next 4 full weeks** (28 midnight forecasts × 12 feeders = 336 forecasts per cut-off).

**Same settings everywhere, no re-tuning:**
- **LSTM:** hidden 64, 1 layer, dropout 0.1, learning rate 0.003, training windows every 6 h, seed 42. Trained for a fixed 36 epochs (the chosen run's best epoch), because at the cut-offs there is no later data to early-stop on.
- **Ridge:** alpha 30, same features.
- **Scaler:** the one fitted on 2 Jan 2023 – 31 Mar 2024, which is before every cut-off.

**Checks:**
- In code, every training target ends before its cut-off.
- At the 1 Apr cut-off the retrained LSTM reproduced the chosen model's predictions exactly (largest difference 0.0).

| Cut-off | Period | Forecasts | LSTM train windows | LSTM train time |
|---|---|---|---|---|
| Mon 1 Apr 2024 | validation | 1–28 Apr (Ugadi, Eid) | 21,465 | 14.4 min |
| Mon 29 Apr 2024 | validation | 29 Apr – 26 May | 22,809 | 12.3 min |
| Mon 27 May 2024 | validation | 27 May – 23 Jun | 24,153 | 12.8 min |
| Mon 1 Jul 2024 | test | 1–28 Jul | 25,833 | 18.2 min |
| Mon 29 Jul 2024 | test | 29 Jul – 25 Aug (Independence Day) | 27,177 | 18.4 min |
| Mon 26 Aug 2024 | test | 26 Aug – 22 Sep (Ganesh Chaturthi) | 28,521 | 20.2 min |

Total run time: about 98 minutes, one cut-off after another. Estimated beforehand: 75 minutes; epochs turned out slower than the quick timing suggested.

**Honest note:** the 3 validation-period cut-offs are **slightly optimistic**, because the settings (and the 36 epochs) were chosen by looking at validation data. The 3 test-period cut-offs are the fair ones, and the LSTM is just as good there.

## c) WAPE and MAE per cut-off

| Cut-off | Yesterday WAPE | Last week WAPE | Ridge WAPE | **LSTM WAPE** | Yesterday MAE | Last week MAE | Ridge MAE | **LSTM MAE** (kW) |
|---|---|---|---|---|---|---|---|---|
| 1 Apr (val) | 15.65% | 12.90% | 5.79% | **3.30%** | 10.62 | 8.76 | 3.93 | **2.24** |
| 29 Apr (val) | 9.53% | 5.28% | 4.35% | **3.45%** | 6.66 | 3.69 | 3.04 | **2.41** |
| 27 May (val) | 9.06% | 5.28% | 4.25% | **3.27%** | 6.28 | 3.66 | 2.95 | **2.27** |
| 1 Jul (test) | 8.92% | 4.78% | 4.29% | **3.48%** | 6.02 | 3.22 | 2.90 | **2.35** |
| 29 Jul (test) | 12.24% | 8.23% | 4.85% | **3.38%** | 8.27 | 5.56 | 3.28 | **2.29** |
| 26 Aug (test) | 11.19% | 7.01% | 4.58% | **3.38%** | 7.20 | 4.51 | 2.95 | **2.17** |

(Exact values: `reports/results/rolling_origin.csv`.)

**Across the 6 cut-offs**

| Model | WAPE mean | min | max | std | MAE mean (kW) | min | max | std |
|---|---|---|---|---|---|---|---|---|
| Same hour yesterday | 11.10% | 8.92% | 15.65% | 2.58 | 7.51 | 6.02 | 10.62 | 1.70 |
| Same hour last week | 7.25% | 4.78% | 12.90% | 3.06 | 4.90 | 3.23 | 8.76 | 2.05 |
| Ridge | 4.69% | 4.25% | 5.79% | 0.59 | 3.17 | 2.90 | 3.93 | 0.38 |
| **LSTM** | **3.38%** | **3.27%** | **3.48%** | **0.08** | **2.29** | **2.23** | **2.40** | **0.07** |

- **The LSTM beats Ridge in 6 of 6 cut-offs** (3 of 3 in the test period).
- The LSTM is also **very steady**: its WAPE moves by only ±0.1 points, while Ridge and the copy baselines jump in 4-week blocks with holidays (1 Apr: Ugadi and Eid; 29 Jul: Independence Day).
- The single-split test result (3.39%) matches the rolling average (3.38%), so it was not a lucky split.

## d) Skill score (1 − LSTM MAE ÷ baseline MAE)

1.0 would be perfect; 0 means no better than the baseline.

| Cut-off | vs Ridge | vs same hour last week |
|---|---|---|
| 1 Apr (val) | 0.43 | 0.74 |
| 29 Apr (val) | 0.21 | 0.35 |
| 27 May (val) | 0.23 | 0.38 |
| 1 Jul (test) | 0.19 | 0.27 |
| 29 Jul (test) | 0.30 | 0.59 |
| 26 Aug (test) | 0.26 | 0.52 |
| **Mean of cut-offs** | **0.27** | **0.48** |
| Pooled over all hours | 0.28 | 0.53 |

So the LSTM removes about **27% of Ridge's error** and about **half of the "copy last week" error**. The smallest gain (0.19) is in the quietest block (July, no holidays); the biggest gains are in blocks with holidays.

## e) Speed (this laptop, CPU, 4 threads)

| What | Time |
|---|---|
| One forecast, all 12 feeders × 24 h (model only) | **3.4 ms** median (95th percentile 4.3 ms) |
| Same, including loading the data table and building the windows | 0.7 s |
| Full LSTM retrain (36 epochs, 21k–29k windows) | **12–20 min** |
| Full Ridge retrain | ≤ 10 s |

Forecasting is effectively instant. Retraining fits easily into a nightly or weekly job.
