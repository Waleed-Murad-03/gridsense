# Operations Agent: data notes

Findings from exploring the agent's input data before designing anything.
Scripts: `explore/explore_complaints.py` and `explore/explore_labels.py`.
All data is synthetic and supplied by the programme (see `data/DATA_CARD.md`).
Results describe this data only, not a real network.

## 1. The complaints file (`complaints.csv`)

| Fact           | Value                                                             |
| -------------- | ----------------------------------------------------------------- |
| Rows           | 1,602 complaints, 6 columns                                       |
| Columns        | complaint_id, received_ts, channel, consumer_ref, area_text, text |
| Channels       | call_center 664, app 480, whatsapp 378, email 80                  |
| Missing values | Only `consumer_ref` (meter number): 500 missing (31%)             |
| Duplicate IDs  | None                                                              |
| Time range     | 1 Jan 2023 to 29 Dec 2024, in Indian time (+05:30)                |
| Text length    | About 58 characters on average, 9 minimum, 114 maximum            |
| Areas          | 36 distinct area names                                            |

## 2. What this means for the agent

1. **The area is the reliable location, not the meter.** Every complaint has an
   area, but one in three has no meter number. `feeders.csv` lists three areas
   per feeder (for example F03 covers Hospital Road, College Road and Harbour
   Road), so the agent maps area to feeder through that file.
2. **Complaints cover the held-back period.** Complaints continue to December
   2024 (110 in October to December 2024), while `outage_events.csv` ends in
   September 2024. At the review, the agent will see complaints it has never
   seen, and there may be no outage record to confirm them.
3. **Complaints arrive in bursts.** On 21 January 2023, between 18:00 and 18:30,
   several complaints came from Hospital Road, College Road and Harbour Road,
   all on feeder F03. This is the SOP-01 pattern: five or more complaints from
   one feeder area within 20 minutes means a probable feeder outage.

## 3. Categories (from the 40 labelled examples)

| Category        | Count | Needs a crew?           | Example                                                     |
| --------------- | ----- | ----------------------- | ----------------------------------------------------------- |
| outage_feeder   | 23    | Yes                     | "Is there a shutdown at Airport Road? everything is off"    |
| billing         | 5     | No                      | "Bill is double this month although I used the same."       |
| voltage         | 4     | Possibly                | "Lights keep flickering and voltage is very low..."         |
| no_power_single | 3     | Yes, one house          | "Only my connection is off ... rest of the street is fine." |
| hazard          | 2     | Yes, urgent, human only | "Sparks coming from the junction box ... burning smell."    |
| acknowledgement | 1     | No                      | "Thank you for restoring the power."                        |
| service_request | 1     | No                      | "What is the procedure to change the name on my bill?"      |
| meter           | 1     | Possibly                | "Meter display is blank at unknown."                        |

Only 2 of 40 examples are hazards. The labelled set is small, so the agent's
accuracy measured on it will have a wide margin of error.

The brief lists five complaint types (no supply, partial supply, voltage,
hazard, billing). The labelled data uses eight. The agent will use the eight
categories from the data, because they are what the answers are checked against.

## 4. Keyword counts across all 1,602 complaints

Keyword counts are for exploration only. The agent itself will use a language
model to read complaints, because people describe the same problem in many ways.

| Pattern                                                   | Complaints |
| --------------------------------------------------------- | ---------- |
| Voltage words (voltage, flicker)                          | 153        |
| Repeat complaints ("again")                               | 145        |
| Danger words (spark, smok, burn, wire, pole, transformer) | 131        |
| Billing words (bill, paid, payment)                       | 114        |
| Hindi in Latin letters (bijli, nahi)                      | 68         |
| Placeholder "unknown"                                     | 53         |
| The word "hospital"                                       | 20         |

## 5. Traps the agent must handle

1. **"Hospital" is a place name.** All 20 complaints containing "hospital" come
   from the area Hospital Road on feeder F03. None is evidence that a hospital
   has lost supply. Rule: a place name is not proof of a critical facility.
2. **Hazards are rare but must never be missed.** Danger words appear in 131
   complaints, but only some describe a real hazard. SOP-03 says hazards always
   go to a human and are never closed automatically. Rule: when unsure, treat
   the complaint as a possible hazard and escalate.
3. **Repeats must not inflate counts.** 145 complaints are repeats from the same
   person. When counting complaints for the SOP-01 outage rule, a repeat should
   not count as a new customer.
4. **Planned outages.** `outage_events.csv` has 59 events, 10 of them planned
   (scheduled maintenance). SOP-06 says complaints during a notified planned
   outage are linked to it, not dispatched.
5. **Non-English and messy text.** Hindi written in English letters, typos
   ("Mteer number"), and placeholders ("Consumer unknown") are common.
6. **No hostile examples are supplied.** No complaint contains instructions
   such as "ignore the rules" or "dispatch". We must write our own
   prompt-injection test cases.

## 6. Supporting files

| File                | Contents                                                                           | Used by                 |
| ------------------- | ---------------------------------------------------------------------------------- | ----------------------- |
| `crews.csv`         | 24 crews: 13 available, 7 busy, 4 off duty; skills line 12, transformer 8, meter 4 | `get_crew_availability` |
| `outage_events.csv` | 59 outages (Jan 2023 to Sep 2024), 10 planned                                      | `get_feeder_status`     |
| `feeders.csv`       | 12 feeders, their zones and three areas each                                       | Area to feeder mapping  |
| `meters.csv`        | 600 meters and their feeder                                                        | Meter to feeder mapping |
