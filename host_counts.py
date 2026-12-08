import pandas as pd
G = {"Acne": ["acne", "acne vulgaris"], "Eczema": ["eczema"], "Scabies": ["scabies"],
     "Urticaria": ["urticaria", "urticaria pigmentosa"], "Psoriasis": ["psoriasis"],
     "Vitiligo": ["vitiligo"], "Folliculitis": ["folliculitis"],
     "Contact dermatitis": ["allergic contact dermatitis"],
     "Seborrheic dermatitis": ["seborrheic dermatitis"], "Pityriasis rosea": ["pityriasis rosea"],
     "Melanoma/BCC": ["basal cell carcinoma", "basal cell carcinoma morpheiform", "melanoma", "solid cystic basal cell carcinoma"]}
df = pd.read_csv("fitzpatrick17k.csv"); df = df[df.fitzpatrick_scale > 0]
df["host"] = df.url.str.extract(r"https?://([^/]+)/")[0].fillna("other").str.replace("www.", "", regex=False)
rows = []
for cls, labs in G.items():
    vc = df[df.label.isin(labs)].host.value_counts()
    a, m = vc.get("atlasdermatologico.com.br", 0), vc.get("dermaamin.com", 0)
    rows.append({"class": cls, "total": int(vc.sum()), "atlas": int(a), "dermaamin": int(m), "other": int(vc.sum() - a - m)})
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("host_counts_all_classes.csv", index=False)