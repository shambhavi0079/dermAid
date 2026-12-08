import pandas as pd, requests
p = pd.read_csv("scin_cases.csv").image_1_path.dropna().iloc[0]
url = "https://storage.googleapis.com/dx-scin-public-data/" + p
print(url)
r = requests.get(url, timeout=30)
print(r.status_code, r.headers.get("content-type"), len(r.content))