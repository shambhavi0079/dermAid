"""Baseline: fine-tune EfficientNet-B3 on the 7-class Fitzpatrick17k subset and report accuracy overall
and by skin-type group (I-II / III / IV-VI) with bootstrap 95% confidence intervals.

Expects (in the working folder):  data/<class>/<md5>.jpg   and   manifest.csv   (from download_f17k_subset.py)
Run locally:   python train_baseline.py            (full run)
               set QUICK=1 && python train_baseline.py   (Windows CMD: 2-3 minute test on 30 images/class)
               $env:QUICK=1; python train_baseline.py     (PowerShell)
With a GPU it uses EfficientNet-B3 (300px, as in the synopsis); on CPU it automatically uses the lighter
EfficientNet-B0 (224px) so that training finishes in reasonable time. Report which one you used.
NOT TESTED on real data by the author - if something errors, send me the last 10 lines of the error.
"""
import os, random, json, time
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)
QUICK = os.environ.get("QUICK", "").strip() == "1"
GPU = torch.cuda.is_available()
ARCH = "efficientnet_b3" if GPU else "efficientnet_b0"
IMG = 300 if GPU else 224
BATCH = 32 if GPU else 16
EPOCHS_HEAD, EPOCHS_FULL = (1, 1) if QUICK else (3, 9)
NUM_WORKERS = 0 if os.name == "nt" else 2      # Windows needs 0 unless the script has a main-guard
print("architecture:", ARCH, "| image size:", IMG, "| quick test:", QUICK)

# ---- data ----
m = pd.read_csv("manifest.csv")
m = m[m.status.isin(["ok", "exists"])].copy()
m["path"] = "data/" + m["class"] + "/" + m["md5"] + ".jpg"
m = m[m.path.map(os.path.exists)].drop_duplicates("md5")
m["group"] = pd.cut(m.fitzpatrick_scale, [0, 2, 3, 6], labels=["I-II", "III", "IV-VI"]).astype(str)
classes = sorted(m["class"].unique()); cid = {c: i for i, c in enumerate(classes)}; m["y"] = m["class"].map(cid)
if QUICK: m = m.groupby("class", group_keys=False).head(30).copy()
print(len(m), "usable images;", len(classes), "classes"); print(m.groupby("class").size().to_string())
m["strat"] = m["class"] + "_" + m["group"]          # stratify by class AND skin group
vc = m.strat.value_counts(); m.loc[m.strat.map(vc) < 4, "strat"] = m["class"]   # tiny cells: stratify by class only
tr, rest = train_test_split(m, test_size=0.30, stratify=m.strat, random_state=SEED)
rest_strat = rest["class"]
va, te = train_test_split(rest, test_size=0.50, stratify=rest_strat, random_state=SEED)
for n, d in (("train", tr), ("val", va), ("test", te)): d.to_csv(f"split_{n}.csv", index=False)
print("split sizes:", len(tr), len(va), len(te)); print("test images by group:", te.group.value_counts().to_dict())

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
t_train = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15),
                              transforms.ColorJitter(brightness=0.2, contrast=0.2), transforms.ToTensor(), transforms.Normalize(mean, std)])
t_eval = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(mean, std)])
class DS(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r.path).convert("RGB")), int(r.y)
mk = lambda d, tf, sh: DataLoader(DS(d, tf), batch_size=BATCH, shuffle=sh, num_workers=NUM_WORKERS)
L_tr, L_va, L_te = mk(tr, t_train, True), mk(va, t_eval, False), mk(te, t_eval, False)

# ---- model ----
if ARCH == "efficientnet_b3":
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
else:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes)); model = model.to(dev)
w = 1.0 / tr["class"].value_counts().reindex(classes).fillna(1).values; w = torch.tensor(w / w.sum() * len(classes), dtype=torch.float32).to(dev)
crit = nn.CrossEntropyLoss(weight=w)

def run_epoch(loader, opt=None):
    model.train(opt is not None); tot, correct, n = 0, 0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev); out = model(x); loss = crit(out, y)
            if opt: opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
    return tot / n, correct / n

best, hist = 0, []
def fit(epochs, lr):
    global best
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for e in range(epochs):
        t0 = time.time(); trl, tra = run_epoch(L_tr, opt); val, vaa = run_epoch(L_va)
        hist.append(dict(train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa))
        print(f"loss {trl:.3f} acc {tra:.3f} | val loss {val:.3f} acc {vaa:.3f} | {time.time()-t0:.0f}s", flush=True)
        if vaa > best: best = vaa; torch.save(model.state_dict(), "best.pth")
for p in model.features.parameters(): p.requires_grad = False        # stage 1: head only
fit(EPOCHS_HEAD, 1e-3)
for p in model.features.parameters(): p.requires_grad = True         # stage 2: whole network, lower LR
fit(EPOCHS_FULL, 1e-4)
pd.DataFrame(hist).to_csv("training_history.csv", index=False)

# ---- test evaluation ----
model.load_state_dict(torch.load("best.pth", map_location=dev)); model.eval(); preds = []
with torch.no_grad():
    for x, y in L_te: preds += model(x.to(dev)).argmax(1).cpu().tolist()
te = te.reset_index(drop=True); te["pred"] = preds; te["ok"] = (te.pred == te.y).astype(int)
def boot(v, B=2000):
    rs = np.random.default_rng(0); v = np.asarray(v)
    ms = [rs.choice(v, len(v)).mean() for _ in range(B)]; return np.percentile(ms, [2.5, 97.5])
rows = [("ALL", len(te), te.ok.mean(), *boot(te.ok))]
for g in ["I-II", "III", "IV-VI"]:
    s = te[te.group == g]
    if len(s): rows.append((g, len(s), s.ok.mean(), *boot(s.ok)))
res = pd.DataFrame(rows, columns=["group", "n_test", "accuracy", "ci_low", "ci_high"]).round(3)
print("\nTEST RESULTS\n", res.to_string(index=False))
print("macro-F1:", round(f1_score(te.y, te.pred, average="macro"), 3))
res.to_csv("test_results_by_group.csv", index=False)
cm = pd.DataFrame(confusion_matrix(te.y, te.pred, labels=range(len(classes))), index=classes, columns=classes)
cm.to_csv("confusion_matrix.csv"); print("\nConfusion matrix (rows = true):\n", cm.to_string())
te.groupby(["class", "group"]).ok.agg(["mean", "size"]).round(3).to_csv("test_by_class_and_group.csv")
