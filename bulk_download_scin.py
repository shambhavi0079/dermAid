
import os
import ast
import pandas as pd
from io import BytesIO
from PIL import Image
from google.cloud import storage

BUCKET_NAME = "dx-scin-public-data"
OUTPUT_DIR = "scin_images"

TARGET_CONDITIONS = {
    "allergic contact dermatitis",
    "urticaria",
    "folliculitis",
    "psoriasis",
    "pityriasis rosea"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

client = storage.Client.create_anonymous_client()
bucket = client.bucket(BUCKET_NAME)

def load_csv(path):
    data = bucket.blob(path).download_as_bytes()
    return pd.read_csv(BytesIO(data), dtype={"case_id": str})

print("Loading SCIN metadata...")

cases = load_csv("dataset/scin_cases.csv")
labels = load_csv("dataset/scin_labels.csv")

df = cases.merge(labels, on="case_id", how="inner")

def parse_weights(value):
    try:
        if isinstance(value, dict):
            return value
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return {}

selected = []
count_weight = 0
count_gradable = 0
count_skin = 0

for _, row in df.iterrows():

    weights = parse_weights(row.get("weighted_skin_condition_label"))

    if not isinstance(weights, dict) or not weights:
        continue

    condition = max(weights, key=weights.get)
    weight = float(weights[condition])

    if condition.strip().lower() not in TARGET_CONDITIONS:
        continue

    if weight < 0.5:
        continue

    count_weight += 1

    gradability = str(
        row.get("dermatologist_gradable_for_skin_condition_1", "")
    ).strip()

    if gradability != "DEFAULT_YES_IMAGE_QUALITY_SUFFICIENT":
        continue

    count_gradable += 1

    skin_type = row.get("dermatologist_fitzpatrick_skin_type_label_1")

    if pd.isna(skin_type):
        continue

    count_skin += 1

    image_path = row.get("image_1_path")

    if pd.isna(image_path):
        continue

    selected.append({
        "case_id": row["case_id"],
        "condition": condition,
        "weight": weight,
        "skin_type": skin_type,
        "image_path": image_path
    })

print("\nFILTERING RESULTS")
print("Matching condition and weight:", count_weight)
print("After gradability filter:", count_gradable)
print("After skin type filter:", count_skin)
print("Images selected:", len(selected))

manifest = []
success = 0
failed = 0

for index, item in enumerate(selected, start=1):

    folder = os.path.join(
        OUTPUT_DIR,
        item["condition"].replace(" ", "_")
    )
    os.makedirs(folder, exist_ok=True)

    save_path = os.path.join(
        folder,
        f"{item['case_id']}.jpg"
    )

    try:
        blob = bucket.blob(item["image_path"])
        image_bytes = blob.download_as_bytes()

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image.save(save_path, "JPEG")

        manifest.append({
            "case_id": item["case_id"],
            "image_path": save_path,
            "ground_truth": item["condition"],
            "skin_type": item["skin_type"],
            "label_weight": item["weight"]
        })

        success += 1
        print(f"[{index}/{len(selected)}] Downloaded")

    except Exception as error:
        failed += 1
        print("Failed:", item["case_id"], error)

pd.DataFrame(manifest).to_csv(
    "scin_test_manifest.csv",
    index=False
)

print("\nDOWNLOAD COMPLETE")
print("Selected:", len(selected))
print("Successful:", success)
print("Failed:", failed)
print("Manifest: scin_test_manifest.csv")
