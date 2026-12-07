from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[3] / "data" / "raw"
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)

complaints = pd.read_csv(DATA / "complaints.csv")
labels = pd.read_csv(DATA / "complaints_labelled_examples.csv")

print("=== Labelled examples: categories ===")
print(labels["category"].value_counts())

print("\n=== Labelled examples: hazard (1 = dangerous) ===")
print(labels["hazard"].value_counts())

print("\n=== One example text per category ===")
examples = labels.merge(complaints, on="complaint_id")
for category, group in examples.groupby("category"):
    print(f"{category:16} | {group['text'].iloc[0]}")

print("\n=== Keyword counts in all 1,602 complaints ===")
keywords = {
    "danger words": r"spark|smok|burn|wire|pole|transformer",
    "hindi (bijli, nahi)": r"bijli|nahi",
    "says 'hospital'": r"hospital",
    "repeat ('again')": r"again",
    "billing words": r"bill|paid|payment",
    "voltage words": r"voltage|flicker",
}
text = complaints["text"].str.lower()
for name, pattern in keywords.items():
    print(f"{name:22} {text.str.contains(pattern).sum()}")

print("\n=== Where do complaints that say 'hospital' come from? ===")
says_hospital = complaints[text.str.contains("hospital")]
print(says_hospital["area_text"].value_counts())
