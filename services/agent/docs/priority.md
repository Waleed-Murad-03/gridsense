# Operations Agent: priority function

Code: `app/services/priority.py`. Tests: `tests/test_priority.py`.

The priority of a complaint is computed by a deterministic Python function,
not by the language model. The same inputs always give the same score, every
term is visible to the operator, and a reviewer can change a weight and re-run
the tests to see which cases move.

## Formula

    priority = 1.0 x ln(1 + customers)
             + 3.0 x critical_facility
             + 20.0 x safety_hazard
             + 0.5 x outage_hours

`customers` is capped at 1,000 and `outage_hours` at 6.

## Why each weight

| Term               | Weight              | Reason                                                                                                                                                                                                                                                                                                                                                             |
| ------------------ | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Customers affected | 1.0, on a log scale | More customers means more harm, but each extra customer matters less than the one before. Going from 1 to 10 customers is a big change in impact; going from 100 to 110 is not. The log scale captures this and stops large feeders from drowning out everything else. Each feeder in the supplied data serves about 50 metered customers, which scores about 3.9. |
| Critical facility  | 3.0                 | A hospital or water works affects many people who are not on the meter list. 3.0 is roughly the score of 20 extra customers (ln 21 is about 3.0), so a critical facility can lift a medium outage into band P2 without outranking a hazard.                                                                                                                        |
| Safety hazard      | 20.0                | Risk to life comes first (SOP-03). The weight is chosen to be larger than the highest possible score without a hazard (6.91 + 3.0 + 3.0 = 12.91), so any hazard always ranks above any non-hazard case. This is tested in `test_hazard_beats_the_worst_case_without_hazard`.                                                                                       |
| Outage hours       | 0.5 per hour        | Longer outages cause more harm, so the score rises over time. Half a point per hour means a 50-customer outage moves from P3 to P2 after about 2 hours.                                                                                                                                                                                                            |

## Why the caps

| Cap          | Value | Reason                                                                                                                                   |
| ------------ | ----- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Customers    | 1,000 | Keeps the safety rule true for any input. A feeder in this network serves about 50 customers, so the cap is never reached in normal use. |
| Outage hours | 6     | Keeps the safety rule true, and stops a forgotten old outage from outranking a new, larger one.                                          |

## Bands

| Band | Score         | Meaning                                                          |
| ---- | ------------- | ---------------------------------------------------------------- |
| P1   | 20 or more    | Hazard. Always goes to a human first.                            |
| P2   | 5 to under 20 | Large or long outage, or an outage affecting a critical facility |
| P3   | 2 to under 5  | Typical feeder outage                                            |
| P4   | under 2       | Single connection or minor issue                                 |

## Worked examples

| Case                        | Customers | Facility | Hazard | Hours | Score | Band |
| --------------------------- | --------- | -------- | ------ | ----- | ----- | ---- |
| One house                   | 1         | No       | No     | 0.5   | 0.94  | P4   |
| Feeder outage               | 50        | No       | No     | 1     | 4.43  | P3   |
| Feeder outage, longer       | 50        | No       | No     | 3     | 5.43  | P2   |
| Feeder outage with hospital | 50        | Yes      | No     | 1     | 7.43  | P2   |
| Sparks at a junction box    | 0         | No       | Yes    | 0     | 20.00 | P1   |

## Limits

1. The weights are reasoned design choices, not values learned from data. The
   supplied data has no record of how operators actually ranked complaints, so
   there is nothing to fit them to.
2. No file lists critical facilities, so this term is currently always false.
   The word "hospital" in a complaint is not used, because all 20 such
   complaints come from the area Hospital Road (see `data-notes.md`).
3. The weights will be reviewed against the scenario test suite. If a case
   lands in a band that an operator would disagree with, the weight change and
   its reason will be recorded here.
