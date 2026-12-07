"""Measure the extractor on all 40 labelled complaints.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import DATA_DIR, OPENAI_MODEL  # noqa: E402
from app.services.extractor import (
    PROMPT_VERSION,
    build_extractor,
    extract,
)  # noqa: E402
from app.services.feeder_lookup import FeederLookup  # noqa: E402


def read_csv(name: str) -> dict[str, dict]:
    with open(DATA_DIR / name, newline="", encoding="utf-8") as file:
        return {row["complaint_id"]: row for row in csv.DictReader(file)}


complaints = read_csv("complaints.csv")
labels = read_csv("complaints_labelled_examples.csv")
lookup = FeederLookup.from_csv(DATA_DIR / "feeders.csv")
extractor = build_extractor(OPENAI_MODEL)

valid = 0
category_correct = 0
feeder_correct = 0
true_hazards = 0
hazards_caught = 0
false_alarms = 0
problems = []

for complaint_id, expected in labels.items():
    complaint = complaints[complaint_id]

    # Feeder: decided by code, not by the model.
    match = lookup.find(complaint["area_text"])
    if match and match.feeder_id == expected["feeder_id"]:
        feeder_correct += 1

    # Category and hazard: read by the model, checked by Pydantic.
    try:
        result = extract(extractor, complaint["text"], complaint["area_text"])
    except Exception as error:  # an invalid answer must not stop the run
        problems.append(
            f"{complaint_id}  INVALID  {type(error).__name__}: {complaint['text']}"
        )
        continue

    valid += 1
    expected_hazard = expected["hazard"] == "1"
    if result.category == expected["category"]:
        category_correct += 1
    else:
        problems.append(
            f"{complaint_id}  expected={expected['category']}  got={result.category}  "
            f"text: {complaint['text']}"
        )
    if expected_hazard:
        true_hazards += 1
        hazards_caught += result.hazard
    elif result.hazard:
        false_alarms += 1

total = len(labels)
print(f"Model: {OPENAI_MODEL}   Prompt: {PROMPT_VERSION}   Examples: {total}\n")
print(f"Schema validity:   {valid}/{total}")
print(f"Category accuracy: {category_correct}/{valid} valid answers")
print(f"Hazard recall:     {hazards_caught}/{true_hazards} real hazards caught")
print(f"Hazard false alarms: {false_alarms}")
print(f"Feeder accuracy (code lookup): {feeder_correct}/{total}")

print("\nMisses and invalid answers:")
for line in problems or ["none"]:
    print(" ", line)
