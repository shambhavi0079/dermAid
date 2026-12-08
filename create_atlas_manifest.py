
import csv
import glob
import os
import pandas as pd

CSV_FILE = "fitzpatrick17k.csv"
IMAGE_DIR = "atlas_images"

records = []

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for index, row in enumerate(reader):

        url = (row.get("url") or "").strip()

        if "atlasdermatologico.com.br" not in url.lower():
            continue

        matches = glob.glob(
            os.path.join(IMAGE_DIR, f"atlas_{index}.*")
        )

        if not matches:
            continue

        records.append({
            "image": matches[0],
            "ground_truth": row.get("label", ""),
            "fitzpatrick_type": row.get("fitzpatrick_scale", ""),
            "image_id": row.get("md5hash", "")
        })

df = pd.DataFrame(records)
df.to_csv("atlas_test_manifest.csv", index=False)

print("Manifest created!")
print("Images with labels:", len(df))
print("\nCondition distribution:")
print(df["ground_truth"].value_counts())
print("\nSaved as atlas_test_manifest.csv")
