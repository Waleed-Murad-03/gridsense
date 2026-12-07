from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[3] / "data" / "raw"

complaints = pd.read_csv(DATA / "complaints.csv")

print("=== Size ===")
print(f"{len(complaints)} complaints, {complaints.shape[1]} columns")
print(list(complaints.columns))

print("\n=== First 5 rows ===")
print(complaints.head().to_string())

print("\n=== Channels ===")
print(complaints["channel"].value_counts())

print("\n=== Missing values per column ===")
print(complaints.isna().sum())

print("\n=== Duplicate complaint IDs ===")
print(complaints["complaint_id"].duplicated().sum())

print("\n=== Time range ===")
times = pd.to_datetime(complaints["received_ts"])
print(f"first: {times.min()}   last: {times.max()}")

print("\n=== Top 10 areas ===")
print(complaints["area_text"].value_counts().head(10))

print("\n=== Text length (characters) ===")
print(complaints["text"].str.len().describe().round(1))
