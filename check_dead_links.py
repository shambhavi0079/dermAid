"""How many Fitzpatrick17k image links still work?  Run: python check_dead_links.py   (needs fitzpatrick17k.csv in the folder)
Tests 30 random links per website (about 1-3 minutes) and checks whether the Wayback Machine has copies of dead ones."""
import collections, pandas as pd, requests
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
LABELS = ["psoriasis", "scabies", "acne", "acne vulgaris", "vitiligo", "folliculitis", "pityriasis rosea", "allergic contact dermatitis"]
df = pd.read_csv("fitzpatrick17k.csv"); df = df[(df.fitzpatrick_scale > 0) & df.label.isin(LABELS)]
df["host"] = df.url.str.extract(r"https?://([^/]+)/")[0]
def is_image(r): return r.status_code == 200 and r.headers.get("content-type", "").startswith("image")
for host, g in df.groupby("host"):
    sample = g.url.sample(min(30, len(g)), random_state=1).tolist(); c = collections.Counter(); dead = []
    for u in sample:
        try:
            r = requests.get(u, headers={"User-Agent": UA}, timeout=20)
            if is_image(r): c["image OK"] += 1
            else: c[f"HTTP {r.status_code}"] += 1; dead.append(u)
        except Exception as e:
            c["error " + type(e).__name__] += 1
    print(f"\n{host}: {len(sample)} links tested ->", dict(c))
    if dead and "dermaamin" in host:
        ok = 0
        for u in dead[:8]:
            try:
                r = requests.get("https://web.archive.org/web/2022im_/" + u, timeout=40)
                ok += int(is_image(r))
            except Exception: pass
        print(f"  Wayback Machine has a copy for {ok} of {min(8, len(dead))} dead links tested")
