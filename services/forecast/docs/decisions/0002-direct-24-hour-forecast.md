# 0002: Forecast all 24 hours in one go (direct), not one hour at a time

**Status:** decided · **Owner:** Diya · **Sources:** `MODEL_CARD.md` (section 6), `reports/lstm_results.md` ("The model"), `src/model.py`

## Context
The service must give 24 hourly values for the coming day. A model can produce them all at once, or produce one hour and then feed that guess back in to make the next hour.
I had to choose how the 24 hours are produced.

## Options
- **Recursive:** predict hour 1, put that prediction into the input, predict hour 2, and so on for 24 steps.
- **Direct, one model per hour:** 24 separate models, one for each hour ahead.
- **Direct, one model for all 24 hours:** a decoder that steps through the 24 target hours using only known inputs.

## Decision
One model outputs **all 24 hours in one pass**. The decoder steps through the target hours, and at each hour it gets only known values: the weather and calendar for that hour, the load at the same hour yesterday and last week (from the past window), and the feeder embedding.
Its own predictions are **never fed back in**.

## Why and trade-off
- In the recursive way, hour 2 is built on the guess for hour 1, hour 3 on the guesses for hours 1 and 2, and so on. A small mistake early on becomes part of the input, so errors pile up and the last hours of the day are the least reliable.
- The direct way has no such chain: a miss at 08:00 does not change the input for 09:00. One shared model also keeps a single set of weights instead of 24 models.
- **Given up:** the model cannot correct itself during the day from its own earlier hours; the hours are only linked through the decoder's memory. I did not train a recursive version, so there is no measured comparison in the reports.
