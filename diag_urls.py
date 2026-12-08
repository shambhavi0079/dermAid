"""Find out why image downloads fail. Run:  python diag_urls.py   (needs fitzpatrick17k.csv in the same folder)
Prints, for each image website, what happens with 3 different ways of asking."""
import pandas as pd, requests

df = pd.read_csv("fitzpatrick17k.csv")
df = df[df.label.isin(["psoriasis", "scabies", "acne", "vitiligo", "folliculitis", "pityriasis rosea", "allergic contact dermatitis"])]
df["host"] = df.url.str.extract(r"https?://([^/]+)/")[0]
print("Image hosts in our subset:\n", df.host.value_counts().to_string())

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
for host, g in df.groupby("host"):
    print("\n=== ", host)
    for url in g.url.head(3):
        print(" ", url[:110])
        for name, headers in [("plain python", {}),
                              ("browser User-Agent", {"User-Agent": UA}),
                              ("UA + Referer", {"User-Agent": UA, "Referer": f"https://{host}/"})]:
            try:
                r = requests.get(url, headers=headers, timeout=20)
                print(f"     {name:20s} -> HTTP {r.status_code}, {len(r.content)} bytes, {r.headers.get('content-type')}")
            except Exception as e:
                print(f"     {name:20s} -> ERROR {type(e).__name__}: {str(e)[:130]}")
print("\nAlso testing that your internet works for other sites:")
for u in ["https://www.google.com", "https://raw.githubusercontent.com"]:
    try: print(" ", u, requests.get(u, timeout=15).status_code)
    except Exception as e: print(" ", u, "ERROR", type(e).__name__)
