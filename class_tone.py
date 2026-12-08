import pandas as pd
m = pd.read_csv("manifest.csv"); m = m[m.status.isin(["ok", "exists"])]
m["group"] = pd.cut(m.fitzpatrick_scale, [0, 2, 3, 6], labels=["I-II", "III", "IV-VI"])
t = m.pivot_table(index="class", columns="group", values="md5", aggfunc="count", fill_value=0, observed=False)
t["total"] = t.sum(axis=1); print(t.to_string()); print((t.div(t.total, axis=0)*100).round(0).to_string())