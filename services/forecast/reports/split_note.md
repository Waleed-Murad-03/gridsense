# Train / validation / test split

**Approved by Diya on 2026-12-06.** Dates are Indian local dates, inclusive. Code: `src/split_config.py`.

| Period | Dates (IST) | Weeks | Hours per feeder | Feeder-hours | Holidays | Outage hours |
|---|---|---|---|---|---|---|
| Look-back only | Sun 1 Jan 2023 | 1 day | 24 | 288 | New Year | 0 |
| **Train** | Mon 2 Jan 2023 → Sun 31 Mar 2024 | 65 | 10,920 | 131,040 | 14 | 174 |
| **Validation** | Mon 1 Apr → Sun 30 Jun 2024 | 13 | 2,184 | 26,208 | Ugadi, Eid-ul-Fitr | 10 |
| **Test** | Mon 1 Jul → Sun 29 Sep 2024 | 13 | 2,184 | 26,208 | Independence Day, Ganesh Chaturthi | 34 |
| Unused | Mon 30 Sep 2024 | 1 day | 24 | 288 | — | 0 |

The periods add up to all 15,336 hours per feeder.

## Why these dates

- **Time order, no shuffling.** Train is oldest, then validation, then test. The model is always judged on data that comes after what it learned from, as at the review on the hidden Oct–Dec 2024 data.
- **Full weeks (Monday to Sunday).** Every period has the same mix of weekdays and weekends, so error scores are comparable.
- **Train covers more than a full year**, so it sees every season once (summer, monsoon, Diwali).
- **Validation and test are 13 weeks each**, about 3 months, the same length as the hidden review period. Test is the newest data, closest to what the trainers will run.
- **Holidays in validation and test** (2 each) let us check how the model handles holidays it has not trained on.
- **1 Jan 2023** is a Sunday before the first full week. It is used only as history for the first windows. **30 Sep 2024** is a lone Monday after the last full week and is not used.

## Rules when building windows

- A validation or test window may use the hours **just before** its period as look-back history, but its target hours must stay **inside** its period.
- Scalers and any other statistics are fitted on the **training period only**.

## Things to keep in mind

- **F10 has a 120-hour gap from 10 Nov 00:00 to 14 Nov 23:00, 2023 (IST)**, inside train. It covers **Diwali (12 Nov 2023)**, so F10 has no Diwali data. Windows that need those hours are skipped.
- Validation is summer (Apr–Jun) and test is monsoon (Jul–Sep). Train contains both seasons from 2023.
- Validation and test have no empty load hours; 1.2–1.4% of their hours are interpolated (`load_is_estimated`).
