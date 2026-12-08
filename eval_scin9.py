import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import f1_score, confusion_matrix

CLASSES = sorted(pd.read_csv("split_train.csv")["class"].unique())   # same order as training
FOLDER_TO_CLASS = {"allergic_contact_dermatitis": "contact_dermatitis"}
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.load_state_dict(torch.load("best.pth", map_location="cpu")); model.eval()

rows = []
for folder in os.listdir("scin_images"):
    cls = FOLDER_TO_CLASS.get(folder, folder)
    if cls not in CLASSES: continue
    for f in os.listdir(os.path.join("scin_images", folder)):
        rows.append(dict(path=os.path.join("scin_images", folder, f), y=CLASSES.index(cls),
                         group=f.rsplit("_", 1)[1].replace(".png", "")))
df = pd.DataFrame(rows); print(len(df), "SCIN images"); print(df.groupby("group").size().to_string())
preds = []
with torch.no_grad():
    for i, p in enumerate(df.path, 1):
        preds.append(model(tf(Image.open(p).convert("RGB")).unsqueeze(0)).argmax(1).item())
        if i % 50 == 0: print(f"{i}/{len(df)}", flush=True)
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
present = sorted(df.y.unique())
print("macro-F1 (classes present):", round(f1_score(df.y, df.pred, labels=present, average="macro"), 3))
print("\nRecall per class present:"); print(df.groupby(df.y.map(lambda i: CLASSES[i])).ok.agg(["mean", "size"]).round(3).to_string())
cm = pd.DataFrame(confusion_matrix(df.y, df.pred, labels=range(len(CLASSES))), index=CLASSES, columns=CLASSES)
print("\nConfusion matrix (rows = true):\n", cm.to_string())
res.to_csv("scin9_results_by_group.csv", index=False); cm.to_csv("scin9_confusion_matrix.csv")