"""Download a 7-class subset of Fitzpatrick17k images (v2: browser identity, fast-fail on dead links, saves progress).
Run:  python download_f17k_subset.py                 (needs: pip install pandas requests)
Only the working website:   PowerShell:  $env:ONLY_HOST="atlasdermatologico"; python download_f17k_subset.py
Skip tiny classes:          PowerShell:  $env:MIN_CLASS_IMAGES="60"
Output: data/<class>/<md5>.jpg  and  manifest.csv (md5, class, fitzpatrick_scale, status).  Safe to stop (Ctrl+C) and re-run."""
import os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

ONLY_HOST = os.environ.get("ONLY_HOST", "").strip().lower()
MIN_CLASS_IMAGES = int(os.environ.get("MIN_CLASS_IMAGES", "0") or 0)
CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
if not os.path.exists("fitzpatrick17k.csv"): urllib.request.urlretrieve(CSV_URL, "fitzpatrick17k.csv")
df = pd.read_csv("fitzpatrick17k.csv"); df = df[df.fitzpatrick_scale > 0]
CLASSES = {"psoriasis": ["psoriasis"], "scabies": ["scabies"], "acne": ["acne", "acne vulgaris"], "vitiligo": ["vitiligo"],
           "folliculitis": ["folliculitis"], "pityriasis_rosea": ["pityriasis rosea"], "contact_dermatitis": ["allergic contact dermatitis"]}
rows = []
for folder, labels in CLASSES.items():
    sub = df[df.label.isin(labels)]
    if ONLY_HOST: sub = sub[sub.url.str.lower().str.contains(ONLY_HOST)]
    if len(sub) < MIN_CLASS_IMAGES: print(f"skipping {folder}: only {len(sub)} images"); continue
    os.makedirs(f"data/{folder}", exist_ok=True)
    rows += [(r.md5hash, folder, int(r.fitzpatrick_scale), r.url) for _, r in sub.iterrows()]
print("Images to fetch:", len(rows), "| only host:", ONLY_HOST or "all")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
PERMANENT = (400, 401, 403, 404, 406, 410)       # do not retry: the image is not there / refused

def fetch(item):
    md5, folder, fst, url = item; path = f"data/{folder}/{md5}.jpg"
    if os.path.exists(path) and os.path.getsize(path) > 1000: return (md5, folder, fst, "exists")
    status = "error"
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image") and len(resp.content) > 1000:
                with open(path, "wb") as f: f.write(resp.content)
                return (md5, folder, fst, "ok")
            status = f"http_{resp.status_code}"
            if resp.status_code in PERMANENT or resp.status_code == 200: return (md5, folder, fst, status)
        except Exception: status = "error"
        time.sleep(1.5 * (attempt + 1))
    return (md5, folder, fst, status)

results = []
def save_manifest(): pd.DataFrame(results, columns=["md5", "class", "fitzpatrick_scale", "status"]).to_csv("manifest.csv", index=False)
try:
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(fetch, rows), 1):
            results.append(res)
            if i % 100 == 0:
                ok = sum(r[3] in ("ok", "exists") for r in results); print(f"{i}/{len(rows)} processed, {ok} saved, {i - ok} failed", flush=True); save_manifest()
except KeyboardInterrupt:
    print("\nStopped by user - saving progress.")
save_manifest()
m = pd.DataFrame(results, columns=["md5", "class", "fitzpatrick_scale", "status"]); saved = m[m.status.isin(["ok", "exists"])]
print("\nSaved:", len(saved), "of", len(m)); print(saved.groupby("class").size().to_string())
print("\nFailure reasons:\n", m[~m.status.isin(["ok", "exists"])].status.value_counts().to_string())
print("\nSaved images by skin type group:\n", pd.cut(saved.fitzpatrick_scale, [0, 2, 3, 6], labels=["I-II", "III", "IV-VI"]).value_counts().to_string())
