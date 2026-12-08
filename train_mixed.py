"""Train on atlas + SCIN (5 shared classes), test on held-out atlas AND held-out SCIN images.
Needs: split_train/val/test.csv, scin_images/, best.pth (old model, optional). Run: python train_mixed.py"""
import os, random, time, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
IMG, BATCH, EP_HEAD, EP_FULL = 224, 16, 3, 9
at = {n: pd.read_csv(f"split_{n}.csv") for n in ["train", "val", "test"]}
classes = sorted(at["train"]["class"].unique()); cid = {c: i for i, c in enumerate(classes)}
print("classes:", classes)

# ---- SCIN images (resized copies for speed) ----
MAP = {"allergic_contact_dermatitis": "contact_dermatitis", "folliculitis": "folliculitis",
       "psoriasis": "psoriasis", "pityriasis_rosea": "pityriasis_rosea", "urticaria": "urticaria"}
os.makedirs("scin_small", exist_ok=True); rows = []
for folder, cls in MAP.items():
    src = os.path.join("scin_images", folder)
    if not os.path.isdir(src): continue
    for f in os.listdir(src):
        dst = os.path.join("scin_small", folder + "__" + f.replace(".png", ".jpg"))
        if not os.path.exists(dst):
            im = Image.open(os.path.join(src, f)).convert("RGB"); im.thumbnail((512, 512)); im.save(dst, quality=92)
        rows.append({"path": dst, "class": cls, "y": cid[cls], "group": f.rsplit("_", 1)[1].replace(".png", "")})
sc = pd.DataFrame(rows); print(len(sc), "SCIN images")
s_tr, rest = train_test_split(sc, test_size=0.45, stratify=sc["class"], random_state=SEED)
s_va, s_te = train_test_split(rest, test_size=0.78, stratify=rest["class"], random_state=SEED)
print("SCIN split:", len(s_tr), len(s_va), len(s_te))
cols = ["path", "class", "y", "group"]
tr = pd.concat([at["train"][cols], s_tr[cols]]); va = pd.concat([at["val"][cols], s_va[cols]])
at_te, sc_te = at["test"][cols].reset_index(drop=True), s_te[cols].reset_index(drop=True)
print("train", len(tr), "val", len(va), "atlas test", len(at_te), "SCIN test", len(sc_te))

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
t_train = transforms.Compose([transforms.Resize((256, 256)), transforms.RandomResizedCrop(IMG, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(25),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05), transforms.ToTensor(), transforms.Normalize(mean, std)])
t_eval = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(mean, std)])
class DS(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; return self.tf(Image.open(r.path).convert("RGB")), int(r.y)
mk = lambda d, tf, sh: DataLoader(DS(d, tf), batch_size=BATCH, shuffle=sh, num_workers=0)
L_tr, L_va = mk(tr, t_train, True), mk(va, t_eval, False)

def new_model():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(classes)); return m
model = new_model()
w = 1.0 / tr["class"].value_counts().reindex(classes).fillna(1).values
crit = nn.CrossEntropyLoss(weight=torch.tensor(w / w.sum() * len(classes), dtype=torch.float32))

def run_epoch(loader, opt=None):
    model.train(opt is not None); tot = correct = n = 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            out = model(x); loss = crit(out, y)
            if opt: opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
    return tot / n, correct / n
best = 0
def fit(epochs, lr):
    global best
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for e in range(epochs):
        t0 = time.time(); trl, tra = run_epoch(L_tr, opt); val, vaa = run_epoch(L_va)
        print(f"loss {trl:.3f} acc {tra:.3f} | val loss {val:.3f} acc {vaa:.3f} | {time.time()-t0:.0f}s", flush=True)
        if vaa > best: best = vaa; torch.save(model.state_dict(), "best_mixed.pth")
for p in model.features.parameters(): p.requires_grad = False
fit(EP_HEAD, 1e-3)
for p in model.features.parameters(): p.requires_grad = True
fit(EP_FULL, 1e-4)

# ---- evaluation ----
def predict(m, df):
    m.eval(); out = []
    with torch.no_grad():
        for x, _ in DataLoader(DS(df, t_eval), batch_size=BATCH, num_workers=0): out += m(x).argmax(1).tolist()
    return np.array(out)
def boot(v, B=2000):
    rs = np.random.default_rng(0); v = np.asarray(v); return np.percentile([rs.choice(v, len(v)).mean() for _ in range(B)], [2.5, 97.5])
def report(name, df, pred):
    ok = (pred == df.y.values).astype(int); rows = [("ALL", len(df), ok.mean(), *boot(ok))]
    for g in ["I-II", "III", "IV-VI"]:
        m = (df.group == g).values
        if m.sum(): rows.append((g, int(m.sum()), ok[m].mean(), *boot(ok[m])))
    res = pd.DataFrame(rows, columns=["group", "n", "accuracy", "ci_low", "ci_high"]).round(3)
    present = sorted(df.y.unique())
    print(f"\n=== {name} ===\n{res.to_string(index=False)}\nmacro-F1 (classes present): {f1_score(df.y, pred, labels=present, average='macro'):.3f}")
    print(pd.Series(ok, index=df["class"].values).groupby(level=0).agg(["mean", "size"]).round(3).to_string())
    return res
model.load_state_dict(torch.load("best_mixed.pth")); out = {}
out["mixed_atlas"] = report("NEW mixed model | atlas test", at_te, predict(model, at_te))
out["mixed_scin"] = report("NEW mixed model | SCIN test (held-out)", sc_te, predict(model, sc_te))
if os.path.exists("best.pth"):
    old = new_model(); old.load_state_dict(torch.load("best.pth")); 
    out["old_atlas"] = report("OLD atlas-only model | atlas test", at_te, predict(old, at_te))
    out["old_scin"] = report("OLD atlas-only model | same held-out SCIN test", sc_te, predict(old, sc_te))
pd.concat(out, names=["run"]).to_csv("results_mixed.csv")