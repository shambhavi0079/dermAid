"""Side-by-side atlas vs SCIN examples for the 3 shared classes. Run: python make_figure.py"""
import os, random
import matplotlib.pyplot as plt
from PIL import Image

random.seed(1)
CLASSES = ["folliculitis", "pityriasis_rosea", "psoriasis"]
N = 4  # images per source per class

def pick(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))]
    return [os.path.join(folder, f) for f in random.sample(files, N)]

fig, axes = plt.subplots(len(CLASSES), 2 * N, figsize=(2 * N * 2, len(CLASSES) * 2.2))
for r, c in enumerate(CLASSES):
    imgs = pick(os.path.join("data", c)) + pick(os.path.join("scin_images", c))
    for k, p in enumerate(imgs):
        ax = axes[r, k]
        ax.imshow(Image.open(p).convert("RGB")); ax.axis("off")
        if r == 0:
            ax.set_title("Atlas" if k < N else "SCIN", fontsize=10)
        if k == 0:
            ax.text(-0.08, 0.5, c.replace("_", " "), transform=ax.transAxes,
                    rotation=90, va="center", ha="right", fontsize=10)
plt.tight_layout()
plt.savefig("domain_shift_figure.png", dpi=200)
print("saved domain_shift_figure.png")