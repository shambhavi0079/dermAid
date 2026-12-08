import os, numpy as np, pandas as pd, torch, torch.nn as nn, random
from torchvision import models, transforms
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

sp = {n: pd.read_csv(f"split_{n}.csv") for n in ["train", "val", "test"]}
classes = sorted(sp["train"]["class"].unique())

# 1) Leakage check
print("== 1. Leakage check ==")
for a, b in [("train", "test"), ("train", "val"), ("val", "test")]:
    print(f"exact md5 overlap {a}/{b}:", len(set(sp[a].md5) & set(sp[b].md5)))
def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()
H = {n: np.array([dhash(p) for p in sp[n].path]) for n in sp}
dist = (H["test"][:, None, :] != H["train"][None, :, :]).sum(2)
near = (dist.min(1) <= 5)
print(f"test images with a near-duplicate in train (hash distance <= 5 of 64): {near.sum()} of {len(near)}")
for i in np.where(near)[0][:5]:
    j = dist[i].argmin(); print("  ", sp["test"].path[i], "<->", sp["train"].path[j], "| classes:", sp["test"]["class"][i], "/", sp["train"]["class"][j])

# 2) Re-score the saved models on the test split
print("\n== 2. Re-score on atlas test split ==")
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
def load(path):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(classes))
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval(); return m
te = sp["test"].copy(); models_ = {}
for path in ["best.pth", "best_mixed.pth"]:
    if not os.path.exists(path): continue
    m = load(path); preds = []
    with torch.no_grad():
        for p in te.path: preds.append(m(tf(Image.open(p).convert("RGB")).unsqueeze(0)).argmax(1).item())
    te[path] = preds; print(path, "accuracy:", round((np.array(preds) == te.y.values).mean(), 3))

# 3) Look at real predictions
print("\n== 3. Saving check_samples.png (6 correct, 6 wrong) ==")
col = "best.pth" if "best.pth" in te else te.columns[-1]
ok = te[te[col] == te.y]; bad = te[te[col] != te.y]
pick = pd.concat([ok.sample(min(6, len(ok)), random_state=1), bad.sample(min(6, len(bad)), random_state=1)])
fig, ax = plt.subplots(3, 4, figsize=(12, 10))
for a, (_, r) in zip(ax.flat, pick.iterrows()):
    a.imshow(Image.open(r.path).convert("RGB")); a.axis("off")
    a.set_title(f"true: {classes[r.y]}\npred: {classes[r[col]]}", fontsize=8, color="green" if r[col] == r.y else "red")
plt.tight_layout(); plt.savefig("check_samples.png", dpi=120); print("saved check_samples.png")