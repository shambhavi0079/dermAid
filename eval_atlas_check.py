"""Sanity check: run best.pth on the atlas test split. Should give about 81%. Run: python eval_atlas_check.py"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import f1_score

CLASSES = ["folliculitis", "pityriasis_rosea", "psoriasis", "scabies"]
IMG = 224
tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.load_state_dict(torch.load("best.pth", map_location="cpu")); model.eval()

df = pd.read_csv("split_test.csv")[["path", "y", "group"]]
print(len(df), "atlas test images")

preds = []
with torch.no_grad():
    for p in df.path:
        preds.append(model(tf(Image.open(p).convert("RGB")).unsqueeze(0)).argmax(1).item())
df["pred"] = preds; df["ok"] = (df.pred == df.y).astype(int)

print("accuracy:", round(df.ok.mean(), 3))
print(df.groupby("group").ok.agg(["mean", "size"]).round(3).to_string())
print("macro-F1:", round(f1_score(df.y, df.pred, average="macro"), 3))