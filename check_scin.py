
import pandas as pd
from io import BytesIO
from google.cloud import storage

client = storage.Client.create_anonymous_client()
bucket = client.bucket("dx-scin-public-data")

def load_csv(path):
    data = bucket.blob(path).download_as_bytes()
    return pd.read_csv(BytesIO(data), dtype={"case_id": str})

print("Loading SCIN metadata...")

cases = load_csv("dataset/scin_cases.csv")
labels = load_csv("dataset/scin_labels.csv")

print("\nCASES SHAPE:", cases.shape)
print("LABELS SHAPE:", labels.shape)

df = cases.merge(labels, on="case_id", how="inner")

print("\nMERGED SHAPE:", df.shape)

print("\nRELEVANT COLUMNS:")
for col in df.columns:
    if any(word in col.lower() for word in [
        "condition", "gradable", "fitzpatrick", "image_1"
    ]):
        print(col)

print("\nSAMPLE WEIGHTED LABELS:")
for value in df["weighted_skin_condition_label"].dropna().head(10):
    print(value)

print("\nTOP CONDITION LABELS:")
print(df["dermatologist_skin_condition_on_label_name"]
      .value_counts().head(20))

print("\nGRADABILITY VALUES:")
print(df["dermatologist_gradable_for_skin_condition_1"]
      .value_counts(dropna=False))

print("\nFITZPATRICK LABEL VALUES:")
print(df["dermatologist_fitzpatrick_skin_type_label_1"]
      .value_counts(dropna=False))

print("\nIMAGE PATH SAMPLE:")
print(df["image_1_path"].dropna().head(5).to_string(index=False))

print("\nDIAGNOSTIC COMPLETE")
