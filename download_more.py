"""Download extra classes from the atlas host and add them to data/ and manifest.csv.
Run: python download_more.py   (optional: $env:MIN_IMAGES="35")"""
import io, os, hashlib, time, requests, pandas as pd
from PIL import Image
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
MIN = int(os.environ.get("MIN_IMAGES", "35"))
GROUPS = {"melanoma_bcc": ["basal cell carcinoma", "basal cell carcinoma morpheiform", "melanoma", "solid cystic basal cell carcinoma"],
          "seborrheic_dermatitis": ["seborrheic dermatitis"], "vitiligo": ["vitiligo"],
          "contact_dermatitis": ["allergic contact dermatitis"], "urticaria": ["urticaria", "urticaria pigmentosa"]}
df = pd.read_csv("fitzpatrick17k.csv"); df = df[df.fitzpatrick_scale > 0]
df = df[df.url.str.contains("atlasdermatologico", na=False)]
man = pd.read_csv("manifest.csv"); man.to_csv("manifest_backup.csv", index=False)
rows = []
for cls, labs in GROUPS.items():
    g = df[df.label.isin(labs)]
    if len(g) < MIN:
        print(f"skipping {cls}: only {len(g)} images"); continue
    os.makedirs(os.path.join("data", cls), exist_ok=True); ok = bad = 0
    for i, (_, r) in enumerate(g.iterrows(), 1):
        md5 = r["md5hash"] if "md5hash" in df.columns else hashlib.md5(r.url.encode()).hexdigest()
        path = os.path.join("data", cls, md5 + ".jpg"); status = "exists"
        if not os.path.exists(path):
            try:
                resp = requests.get(r.url, headers={"User-Agent": UA}, timeout=30)
                Image.open(io.BytesIO(resp.content)).verify()
                open(path, "wb").write(resp.content); status = "ok"; ok += 1
            except Exception:
                status = "failed"; bad += 1
            time.sleep(0.2)
        rows.append({"class": cls, "md5": md5, "fitzpatrick_scale": r.fitzpatrick_scale, "label": r.label, "url": r.url, "status": status})
        if i % 25 == 0: print(f"{cls}: {i}/{len(g)}", flush=True)
    print(f"{cls}: saved {ok}, failed {bad}")
out = pd.concat([man, pd.DataFrame(rows)]).drop_duplicates(subset=["class", "md5"], keep="first")
out.to_csv("manifest.csv", index=False)
print(out[out.status.isin(["ok", "exists"])].groupby("class").size().to_string())