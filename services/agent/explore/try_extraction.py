"""Send a few labelled complaints to the language model and compare with the answer key.

Costs a fraction of a cent. Run from services/agent:  python explore/try_extraction.py
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import DATA_DIR, OPENAI_MODEL  # noqa: E402
from app.services.extractor import build_extractor, extract  # noqa: E402

CHOSEN_IDS = [
    "C00087",
    "C00124",
    "C00612",
    "C00823",
    "C01432",
    "C01168",
    "C01035",
    "C00426",
]


def read_csv(name: str) -> dict[str, dict]:
    with open(DATA_DIR / name, newline="", encoding="utf-8") as file:
        return {row["complaint_id"]: row for row in csv.DictReader(file)}


complaints = read_csv("complaints.csv")
labels = read_csv("complaints_labelled_examples.csv")
extractor = build_extractor(OPENAI_MODEL)

print(f"Model: {OPENAI_MODEL}\n")
correct = 0
for complaint_id in CHOSEN_IDS:
    complaint = complaints[complaint_id]
    expected = labels[complaint_id]
    result = extract(extractor, complaint["text"], complaint["area_text"])
    match = result.category == expected["category"]
    correct += match
    print(
        f"{complaint_id}  {'OK  ' if match else 'MISS'}  expected={expected['category']:16} "
        f"got={result.category:16} hazard={result.hazard}"
    )
    print(f"         text: {complaint['text']}")
    print(f"         summary: {result.summary}\n")

print(f"Category correct: {correct} of {len(CHOSEN_IDS)}")
