"""Evaluate the atlas-trained model (best.pth) on SCIN images. Run: python eval_scin.py"""
import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import f1_score, confusion_matrix

CLASSES = ["folliculitis", "pityriasis_rosea", "psoriasis", "scabies"]   # must match training order
IMG = 224
tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.load_state_dict(torch.load("best.pth", map_location="cpu")); model.eval()

rows = []
for c in CLASSES:
    d = os.path.join("scin_images", c)
    if not os.path.isdir(d): continue
    for f in os.listdir(d):
        tone = f.rsplit("_", 1)[1].replace(".png", "")
        rows.append(dict(path=os.path.join(d, f), y=CLASSES.index(c), group=tone))
df = pd.DataFrame(rows); print(len(df), "SCIN images"); print(df.groupby("group").size().to_string())

preds = []
with torch.no_grad():
    for i, p in enumerate(df.path, 1):
        preds.append(model(tf(Image.open(p).convert("RGB")).unsqueeze(0)).argmax(1).item())
        if i % 25 == 0: print(f"{i}/{len(df)}", flush=True)
df["pred"] = preds; df["ok"] = (df.pred == df.y).astype(int)

def boot(v, B=2000):
    rs = np.random.default_rng(0); v = np.asarray(v)
    return np.percentile([rs.choice(v, len(v)).mean() for _ in range(B)], [2.5, 97.5])

rows = [("ALL", len(df), df.ok.mean(), *boot(df.ok))]
for g in ["I-II", "III", "IV-VI"]:
    s = df[df.group == g]
    if len(s): rows.append((g, len(s), s.ok.mean(), *boot(s.ok)))
res = pd.DataFrame(rows, columns=["group", "n", "accuracy", "ci_low", "ci_high"]).round(3)
print("\nSCIN RESULTS\n", res.to_string(index=False))
print("macro-F1 (3 classes present):", round(f1_score(df.y, df.pred, labels=[0, 1, 2], average="macro"), 3))
cm = pd.DataFrame(confusion_matrix(df.y, df.pred, labels=range(4)), index=CLASSES, columns=CLASSES)
print("\nConfusion matrix (rows = true):\n", cm.to_string())
res.to_csv("scin_results_by_group.csv", index=False); cm.to_csv("scin_confusion_matrix.csv")