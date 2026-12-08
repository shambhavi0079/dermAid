"""Prepare SCIN test set: Folliculitis, Psoriasis, Pityriasis rosea.
Counts only:   python scin_prepare.py
Download too:  $env:DOWNLOAD=1; python scin_prepare.py"""
import ast, os, pandas as pd, requests

BASE = "https://storage.googleapis.com/dx-scin-public-data/"
KEEP = ["Folliculitis", "Psoriasis", "Pityriasis rosea", "Urticaria", "Allergic Contact Dermatitis"]

cases = pd.read_csv("scin_cases.csv")
labels = pd.read_csv("scin_labels.csv")
df = cases.merge(labels, on="case_id")

def single_label(s):
    try:
        d = ast.literal_eval(s)
    except Exception:
        return None
    if not d:
        return None
    name, w = max(d.items(), key=lambda kv: kv[1])
    return name if w >= 0.5 else None

df["label"] = df["weighted_skin_condition_label"].map(single_label)
df = df[df.label.notna()]
df = df[~df["dermatologist_gradable_for_skin_condition_1"].str.startswith("NO")]
df = df[df["dermatologist_fitzpatrick_skin_type_label_1"].notna()]

def group(f):
    return {"FST1": "I-II", "FST2": "I-II", "FST3": "III"}.get(f, "IV-VI")
df["tone"] = df["dermatologist_fitzpatrick_skin_type_label_1"].map(group)

df = df[df.label.isin(KEEP)]
counts = df.pivot_table(index="label", columns="tone", values="case_id",
                        aggfunc="count", fill_value=0)
counts["total"] = counts.sum(axis=1)
print(counts.to_string())
print(f"\n{len(df)} cases selected")

if os.environ.get("DOWNLOAD") == "1":
    ok = bad = 0
    total = len(df)
    for i, (_, r) in enumerate(df.iterrows(), 1):
        path = r["image_1_path"]
        if not isinstance(path, str):
            continue
        folder = r.label.replace("/", "_").replace(" ", "_").lower()
        out_dir = os.path.join("scin_images", folder)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"{r.case_id}_{r.tone}.png")
        if os.path.exists(out):
            continue
        try:
            resp = requests.get(BASE + path, timeout=30)
            # the server labels these files application/octet-stream, so check the PNG signature instead
            if resp.status_code == 200 and resp.content[:8] == b"\x89PNG\r\n\x1a\n":
                open(out, "wb").write(resp.content); ok += 1
            else:
                bad += 1
        except Exception:
            bad += 1
        if i % 20 == 0:
            print(f"{i}/{total} processed, {ok} saved, {bad} failed")
    print(f"Downloaded {ok}, failed {bad}")