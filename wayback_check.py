import pandas as pd, requests, time
df = pd.read_csv("fitzpatrick17k.csv"); df = df[df.fitzpatrick_scale > 0]
d = df[df.url.str.contains("dermaamin", na=False)]
sample = d.url.sample(min(60, len(d)), random_state=1).tolist(); have = []
for i, u in enumerate(sample, 1):
    try:
        r = requests.get("https://archive.org/wayback/available", params={"url": u}, timeout=30).json()
        snap = r.get("archived_snapshots", {}).get("closest")
        if snap and snap.get("available"): have.append(u)
    except Exception as e:
        print("error", type(e).__name__)
    time.sleep(1)
    if i % 10 == 0: print(f"{i}/{len(sample)} checked, {len(have)} have a snapshot", flush=True)
ok = 0
for u in have[:10]:
    try:
        r = requests.get("https://web.archive.org/web/2022im_/" + u, timeout=60)
        if r.status_code == 200 and (r.content[:2] == b"\xff\xd8" or r.content[:4] == b"\x89PNG"): ok += 1
    except Exception: pass
    time.sleep(2)
print(f"{len(have)} of {len(sample)} URLs have a snapshot; {ok} of {min(10, len(have))} test downloads returned a real image")