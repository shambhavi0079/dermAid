"""Audit the SCIN dataset: download the two metadata CSVs and print columns and label counts.
Run: python audit_scin.py"""
import pandas as pd

BASE = "https://storage.googleapis.com/dx-scin-public-data/dataset/"

for name in ["scin_cases.csv", "scin_labels.csv"]:
    try:
        df = pd.read_csv(BASE + name)
    except Exception as e:
        print(f"\n{name}: FAILED -> {type(e).__name__}: {e}")
        continue
    df.to_csv(name, index=False)
    print(f"\n=== {name}: {df.shape[0]} rows, {df.shape[1]} columns ===")
    print(list(df.columns))
    for col in df.columns:
        low = col.lower()
        if "fitzpatrick" in low or "condition" in low:
            print(f"\n--- {col} (top 15) ---")
            print(df[col].astype(str).value_counts().head(15).to_string())

print("\nCheck the dataset license and attribution terms at https://github.com/google-research-datasets/scin before using the images.")