"""Host share + link test for the 7 classes, saved to link_test_log.txt with the run date.
Run: python link_report.py   (takes a few minutes)"""
import collections, datetime, pandas as pd, requests
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
LABELS = ["psoriasis", "scabies", "acne", "acne vulgaris", "vitiligo", "folliculitis", "pityriasis rosea", "allergic contact dermatitis"]
log = []
def say(s=""):
    print(s); log.append(s)

say(f"Run date: {datetime.date.today()}")
df = pd.read_csv("fitzpatrick17k.csv"); df = df[(df.fitzpatrick_scale > 0) & df.label.isin(LABELS)]
df["host"] = df.url.str.extract(r"https?://([^/]+)/")[0]
say(f"Rows in these classes with a known skin type: {len(df)}")
say("Share of rows by host:"); say((df.host.value_counts(normalize=True) * 100).round(1).to_string())

for host, g in df.groupby("host"):
    sample = g.url.sample(min(30, len(g)), random_state=1).tolist(); c = collections.Counter()
    for u in sample:
        try:
            r = requests.get(u, headers={"User-Agent": UA}, timeout=20)
            ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("image")
            c["image OK" if ok else f"HTTP {r.status_code}"] += 1
        except Exception as e:
            c["error " + type(e).__name__] += 1
    say(f"\n{host}: {len(sample)} of {len(g)} links tested (random sample, seed 1) -> {dict(c)}")
open("link_test_log.txt", "w").write("\n".join(log))