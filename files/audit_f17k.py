"""Dataset audit of Fitzpatrick17k metadata (no images needed).
Run:  python audit_f17k.py   (needs: pip install pandas)
Downloads the CSV from GitHub if it is not already in the folder."""
import os, urllib.request
import pandas as pd
URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
if not os.path.exists("fitzpatrick17k.csv"):
    urllib.request.urlretrieve(URL, "fitzpatrick17k.csv")
df = pd.read_csv("fitzpatrick17k.csv")
print("Total images:", len(df), "| distinct conditions:", df["label"].nunique())

vc = df["fitzpatrick_scale"].value_counts().sort_index()
lab = df[df.fitzpatrick_scale > 0]
print("\nFitzpatrick scale counts (-1 = not labelled):\n", vc.to_string())
print("\n% of labelled images by type:\n", (lab.fitzpatrick_scale.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
print("Types IV-VI: %d of %d labelled = %.1f%%" % ((lab.fitzpatrick_scale >= 4).sum(), len(lab), 100 * (lab.fitzpatrick_scale >= 4).mean()))

CANDIDATES = {
 "Acne vulgaris": r"^acne", "Eczema": r"^eczema", "Tinea / fungal": r"tinea", "Scabies": r"scabies",
 "Urticaria": r"urticaria", "Psoriasis": r"^psoriasis", "Vitiligo": r"vitiligo", "Impetigo": r"impetigo",
 "Folliculitis": r"folliculitis", "Contact dermatitis": r"contact dermatitis",
 "Seborrheic dermatitis": r"seborrheic dermatitis", "Pityriasis rosea": r"pityriasis rosea",
 "Molluscum contagiosum": r"molluscum", "Warts (verruca)": r"wart|verruca",
 "Suspicious lesion (melanoma/BCC)": r"^melanoma|basal cell carcinoma"}
rows = []
for name, pat in CANDIDATES.items():
    sub = df[df.label.str.contains(pat, case=False, regex=True)]
    l = sub[sub.fitzpatrick_scale > 0]
    rows.append({"candidate class": name, "matched labels": "; ".join(sorted(sub.label.unique())), "total": len(sub),
                 "types I-II": int((l.fitzpatrick_scale <= 2).sum()), "type III": int((l.fitzpatrick_scale == 3).sum()),
                 "types IV-VI": int((l.fitzpatrick_scale >= 4).sum()), "unlabelled": int((sub.fitzpatrick_scale < 0).sum())})
res = pd.DataFrame(rows); res.to_csv("candidate_class_counts.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print("\n", res.drop(columns=["matched labels"]).to_string(index=False))
print("\nMatched labels:\n", res[["candidate class", "matched labels"]].to_string(index=False))
