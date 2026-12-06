# Error analysis: chosen LSTM on the test period (1 Jul – 29 Sep 2024)

Code: `src/error_analysis.py`. Tables: `reports/results/error_*.csv`. Charts: `reports/figures/08_lstm_error_breakdowns.png`, `09_lstm_worst_days.png`, `10_weather_sensitivity.png`. Logged in MLflow as the run `error_analysis`.

**Scope**
- **Model:** `lstm_h64_l1_stride6`.
- **Forecasts:** 1,092 (91 days × 12 feeders × 24 h).
- **Scoring:** outage hours are excluded; estimated hours are kept.
- **Check:** the overall test WAPE was reproduced at **3.39%**.

## 1. Where the errors are (chart 08)

| Breakdown | Result |
|---|---|
| **Hour of day** | **Night and early morning (00–06 IST) are worst, 3.6–3.8%**. Evening (18–20 h) is best, 2.9–3.0%. In kW the night errors are small, but they look larger as a percentage because load is low then. |
| **Weekday** | Flat: 3.2% (Sun) to 3.6% (Thu). No weekday is a problem. |
| **Holiday vs normal** | Holiday 3.2%, normal 3.4%. **This rests on only 2 holiday days** (15 Aug Independence Day, 7 Sep Ganesh Chaturthi), so it is a hint, not proof. |
| **Feeder** | F07 2.5%, **F06 2.6%**, F11 2.8% are best. **F02 4.6% and F04 4.3% are worst.** |
| **Temperature band** (training tertiles) | Cool (< 24.6 °C) 3.6%, mild 3.3%, hot (> 28.5 °C) 3.3%. Cool hours are slightly worse. Most are at night and in the monsoon, which overlaps with the night effect above. |

**Why F02 and F04 are hardest**
- These feeders simply jump around more.
- On average, F02's daily energy differs from the same day last week by 7.8%, the most of any feeder. F04 is at 6.5%.
- F06, the easiest feeder, differs by only 3.2%.
- Part of each day's change cannot be predicted from the past or from the temperature, so any model makes larger errors there.

## 2. Hours next to outages

| Group | WAPE | Hours |
|---|---|---|
| 1–3 h **before** an outage | 3.27% | 30 |
| 1–3 h **after** an outage | 3.00% | 30 |
| Not near an outage | 3.39% | 26,114 |
| Window whose 7-day look-back contains an outage | 3.42% | 1,577 |
| Window with no outage in its look-back | 3.39% | 24,597 |

**Outages do not hurt the forecast.**
- Hours just before and after outages are no worse than usual.
- An outage inside the look-back week barely matters (+0.03 points): the model gets the `is_outage` flag, so it learned to ignore those hours.

**Caveat:** only 30 hours fall on each side of an outage in the test period, so the first two rows are rough.

## 3. The 10 worst forecast days (chart 09)

The median day is 2.9% WAPE, the 90th percentile 5.2% and the 99th 8.3%. The days below are the extreme tail.

**What all 10 have in common**
- None is a holiday, the day after a holiday, or a day with an outage.
- On every day, the load level was unusually different from the same weekday one week earlier. The model leans heavily on "last week" and "yesterday", so it carried the old level forward.
- The **daily shape** is right on all 10 days (morning ramp, midday dip, evening fall). **The level is wrong.**

| # | Feeder, day | WAPE | Error | Plain explanation |
|---|---|---|---|---|
| 1 | F02, Thu 18 Jul | 14.5% | +11 kW too high | The day used only 82% of last Thursday's energy. The temperature was normal (+0.8 °C vs last week), so there was no warning sign. The model expected a normal day. |
| 2 | F08, Wed 14 Aug | 11.7% | +8 kW too high | This was the day before Independence Day, and load was 10% below last week. The model has no "day before a holiday" feature. This is the only day in the list with a likely cause. |
| 3 | F02, Sun 1 Sep | 10.9% | +7 kW too high | It was 2.9 °C cooler than last Sunday, and load fell 9%. The model lowered its forecast, but not enough. |
| 4 | F02, Tue 10 Sep | 9.9% | −9 kW too low | Load was 5% above last week with almost the same temperature. The model did not see the jump coming. |
| 5 | F02, Wed 31 Jul | 9.8% | +8 kW too high | It was 2.9 °C cooler than last week (monsoon), and load fell 12%. Same story as #3. |
| 6 | F09, Thu 8 Aug | 9.6% | +5 kW too high | Load was 5% below last week with no temperature change. |
| 7 | F10, Thu 12 Sep | 9.6% | +12 kW too high | Load was 10% below last week with no temperature change. F10 is the largest feeder, so the kW error is big. |
| 8 | F10, Fri 30 Aug | 9.4% | +12 kW too high | It was 1.9 °C warmer than last week, yet load did not rise. The model expected more cooling load. |
| 9 | F03, Mon 26 Aug | 8.9% | −8 kW too low | Load was 7% above last Monday even though it was 1.2 °C cooler. The model was low all day. |
| 10 | F04, Sat 21 Sep | 8.4% | −3 kW too low | Load was 13% above last Saturday. F04 is a small feeder (around 40 kW peak), so a small kW miss is a big percentage. |

- **F02 appears 4 times**, which fits its being the most changeable feeder.
- **7 of the 10 days are over-forecasts.** The model is slower to believe a sudden drop than a rise.

## 4. Weather sensitivity (chart 10)

The test uses the **actual** measured temperature for the 24 target hours. In real use it would be a **weather forecast**, which has errors. To mimic that, random noise was added to the target-hour temperature (10 repeats each), and both models were scored again. Ridge used its usual settings (alpha 30, retrained on the training data).

| Temperature error | LSTM WAPE | Rise | Ridge WAPE | Rise |
|---|---|---|---|---|
| None (actual weather) | 3.39% | – | 4.56% | – |
| ±1 °C, random each hour | 3.46% | +0.07 | 4.59% | +0.03 |
| ±2 °C, random each hour | 3.65% | +0.26 | 4.68% | +0.12 |
| ±1 °C, same error all day | 3.48% | +0.09 | 4.59% | +0.03 |
| ±2 °C, same error all day | 3.71% | +0.32 | 4.68% | +0.12 |

(The run-to-run spread across the 10 repeats is under 0.02 points, so these rises are real.)

- **The LSTM leans on temperature about twice as much as Ridge**, so it loses more when the temperature is wrong.
- **It still stays well ahead.** Even with a 2 °C error all day (a poor weather forecast), the LSTM at 3.7% beats Ridge with *perfect* weather at 4.6%.
- An error lasting **the whole day** hurts a bit more than random hourly errors, because it pushes the whole day the same way.
- **Real-world expectation:** a typical day-ahead forecast is off by about 1–2 °C, so expect roughly **3.5–3.7% WAPE**, not 3.4%.

## 5. Failures and limits in plain language

**What it does well**
- It gets the daily shape right almost every day.
- It handles outages in the look-back week.
- It does not fall apart on weekends or the two test holidays.
- Its error is steady across time (rolling-origin std 0.08 points).

**Where it fails**
1. **Sudden level changes with no visible cause.** When a feeder's whole day is 10–15% lower or higher than last week, and the temperature does not explain it, the model misses by 8–15%. This is the main failure. Nothing in the inputs warns about it.
2. **Drops more than rises.** It tends to forecast too high when demand suddenly falls (7 of the 10 worst days).
3. **Volatile feeders.** F02 (4.6%) and F04 (4.3%, small loads so percentages swell) are the weakest.
4. **Night hours** have the highest percentage error, but a low error in kW.
5. **No "day before or after a holiday" feature.** Worst day #2 is likely an example. This would be an easy feature to add later.

**Limits of this evaluation**
- **Holidays:** the holiday result rests on **only 2 days** in validation (Ugadi, Eid) and **2 days** in test (Independence Day, Ganesh Chaturthi). That is far too few to claim the model is good on holidays in general, and the big festivals (Diwali, Holi) are not in validation or test at all.
- **F10 has no Diwali in training.** F10 has a 120-hour data gap from 10 to 14 Nov 2023, and that gap covers Diwali (12 Nov). So the model has never seen Diwali load for F10. Its first Diwali forecast for F10 should be treated with caution.
- **Weather:** the scores use actual weather, not forecasts (see section 4).
- **Single seed:** the model was trained with one random seed. A different seed could move the result by a few hundredths of a point. The rolling-origin spread suggests that is small, but it was not measured directly.
- **Synthetic data:** the dataset is generated. Real feeders will have effects (new customers, faults, tariff changes) that this data does not contain.
- **Small samples:** the samples next to outages are small (30 hours each side).
