import os, shutil, numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

te = pd.read_csv("split_test.csv")
classes = sorted(pd.read_csv("split_train.csv")["class"].unique())
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
def load(path):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(classes))
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m
def probs(m, paths):
    out = []
    with torch.no_grad():
        for p in paths: out.append(torch.softmax(m(tf(Image.open(p).convert("RGB")).unsqueeze(0)), 1)[0].numpy())
    return np.array(out)

P1, P2 = probs(load("best.pth"), te.path), probs(load("best_mixed.pth"), te.path)
te["conf_atlas"], te["conf_mixed"] = P1.max(1), P2.max(1)
te["ok_both"] = (P1.argmax(1) == te.y.values) & (P2.argmax(1) == te.y.values)
good = te[te.ok_both & (te.conf_atlas >= 0.75) & (te.conf_mixed >= 0.75)]
os.makedirs("demo_correct", exist_ok=True)
for c, g in good.groupby("class"):
    for i, (_, r) in enumerate(g.sort_values("conf_atlas", ascending=False).head(2).iterrows()):
        shutil.copy(r.path, f"demo_correct/{c}_{i+1}.jpg")
print("copied", len(os.listdir("demo_correct")), "images to demo_correct")
print(good.groupby("class").size().to_string())