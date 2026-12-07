# Operations Agent: tool plan

A tool is a typed Python function the agent may call to gather evidence.
The language model can only request tools on the allow-list below. Code
validates every argument, applies a timeout, and records every call in the
audit trail.

## Allow-list

| Tool                  | Question it answers                                              | Input                                        | Backed by           | Side effect |
| --------------------- | ---------------------------------------------------------------- | -------------------------------------------- | ------------------- | ----------- |
| get_feeder_status     | Is this feeder down, and is the outage planned?                  | feeder_id                                    | outage events table | None        |
| get_nearby_complaints | How many different customers on this feeder complained recently? | feeder_id, time, window (default 20 minutes) | complaints table    | None        |
| get_forecast          | What load is expected on this feeder?                            | feeder_id                                    | Forecast API        | None        |
| get_anomaly_flags     | Are any meters on this feeder flagged as suspicious?             | feeder_id                                    | Anomaly API         | None        |
| ask_knowledge         | What does the procedure say?                                     | question text                                | Knowledge API       | None        |
| get_crew_availability | Which crews are free in this zone, with the right skill?         | zone, skill                                  | crews table         | None        |
| draft_ticket          | Record the proposed plan for a human to review                   | run_id, plan fields                          | tickets table       | Draft only  |

## Not available to the model

| Tool             | Why                                                                                                                                                                  |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| request_dispatch | Sends a real crew. Only the approval endpoint calls it, after a named human approves. It uses an idempotency key, so the same approval twice never dispatches twice. |

## Decided by code, not by the model

| Decision               | How                                                                                       |
| ---------------------- | ----------------------------------------------------------------------------------------- |
| Area to feeder         | Lookup in `feeders.csv` (three areas per feeder)                                          |
| Priority score         | A tested Python function with a visible breakdown                                         |
| Probable feeder outage | SOP-01 rule: 5 or more different customers on one feeder within 20 minutes                |
| Planned outage         | SOP-06 rule: complaints during a notified planned outage are linked to it, not dispatched |
| Hazard handling        | SOP-03 rule: hazards always go to a human and are never closed automatically              |

## Limits

| Limit                | Value                     | Reason                                                                                                           |
| -------------------- | ------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Step budget          | 8 tool calls per run      | A typical path needs about 4 (feeder, nearby complaints, procedure, crews). To be checked against measured runs. |
| Timeout per tool     | 5 seconds                 | One slow service must not hang the run                                                                           |
| Invalid model output | 2 attempts, then escalate | The brief's failure rule                                                                                         |

## If a tool fails (degraded mode)

| Unavailable                                          | What the agent does                                                           |
| ---------------------------------------------------- | ----------------------------------------------------------------------------- |
| Forecast API                                         | Continues, states that no forecast was available, does not guess demand       |
| Anomaly API                                          | Continues, leaves out anomaly context, notes the gap in the trace             |
| Knowledge API                                        | Continues, marks the procedure as unverified, recommends manual lookup        |
| Language model                                       | Falls back to a safe template path, or queues the complaint for manual triage |
| Operations tables (feeder status, complaints, crews) | Stops and escalates to a human; never guesses feeder status                   |
