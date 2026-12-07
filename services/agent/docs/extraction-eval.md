# Operations Agent: complaint extraction evaluation

Script: `explore/evaluate_extraction.py`. Code: `app/services/extractor.py`.
Model: `gpt-6-luna` through LangChain (`with_structured_output`).
Data: the 40 labelled examples in `complaints_labelled_examples.csv`.
All data is synthetic. Results describe this data only.

## What is measured

| Measure             | Definition                                                                         |
| ------------------- | ---------------------------------------------------------------------------------- |
| Schema validity     | Answers that pass the Pydantic checks in `ComplaintExtraction`, without retry      |
| Category accuracy   | Valid answers whose category matches the label                                     |
| Hazard recall       | Real hazards (label hazard = 1) that the model flagged as hazards                  |
| Hazard false alarms | Non-hazards that the model flagged as hazards                                      |
| Feeder accuracy     | Complaints whose feeder, found by the code lookup from the area, matches the label |

The feeder is decided by code (`app/services/feeder_lookup.py`), not by the
model. It is measured here to confirm the lookup on labelled data.

## Results

| Run | Prompt     | Validity | Category | Hazard recall | False alarms | Feeder |
| --- | ---------- | -------- | -------- | ------------- | ------------ | ------ |
| 1   | extract-v1 | 40/40    | 38/40    | 2/2           | 0            | 40/40  |
| 2   | extract-v2 | 40/40    | 40/40    | 2/2           | 0            | 40/40  |

## What changed between runs

Run 1 missed two complaints, both labelled `outage_feeder`:

- C00052: "No electricity at my house in Highway Service Road for the past 17 minutes."
- C00524: "No electricity at my house in Harbour Road for the past 64 minutes."

The model read "at my house" as "only my house" and chose `no_power_single`.
The customer did not say whether neighbours had supply. The prompt was changed
to a general rule: use `no_power_single` only when the customer clearly says
neighbours or the rest of the street still have supply; otherwise use
`outage_feeder`. This is a rule about meaning, not a rule written for these
two complaints.

## Limits

1. **The prompt was improved on the same 40 examples used to measure it.**
   The 40/40 result is therefore optimistic. A fair measure needs complaints
   the prompt has never seen. The scenario test suite (30 or more new cases,
   including multilingual and hostile ones) will provide this.
2. **The sample is small.** 40 examples, with only 2 hazards. One extra
   mistake changes accuracy by 2.5 percentage points, and hazard recall rests
   on two cases.
3. **Text alone cannot always separate one house from a whole feeder.** The
   agent does not rely on the category alone: the SOP-01 rule in code (5 or
   more customers on one feeder within 20 minutes) decides a probable feeder
   outage from evidence.
4. **Results can vary between runs.** Language models are not fully
   deterministic. The scenario suite will run each case several times.
5. **No hostile complaints were tested yet.** Prompt-injection cases will be
   written and tested in the scenario suite.
