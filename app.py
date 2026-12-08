import os, streamlit as st, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

KEYS = ["contact_dermatitis", "folliculitis", "melanoma_bcc", "pityriasis_rosea", "psoriasis",
        "scabies", "seborrheic_dermatitis", "urticaria", "vitiligo"]          # same order as training
NAMES = ["Contact dermatitis", "Folliculitis", "Suspicious lesion (melanoma/BCC)", "Pityriasis rosea",
         "Psoriasis", "Scabies", "Seborrheic dermatitis", "Urticaria", "Vitiligo"]
THRESHOLD = 0.60
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

@st.cache_resource
def load(path):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(KEYS))
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    return m

st.title("DermAid (research prototype)")
st.warning("Student research prototype. It is not a medical device and does not give a diagnosis. "
           "It knows only 9 conditions. Please see a doctor for any skin concern.")
choice = st.sidebar.radio("Model", ["Mixed (atlas + SCIN)", "Atlas-only"])
path = "best_mixed.pth" if choice.startswith("Mixed") else "best.pth"
if not os.path.exists(path):
    st.error(f"{path} not found in this folder."); st.stop()
st.sidebar.caption("Mixed: 82.6% on atlas test, 46.5% on SCIN test. Atlas-only: 83.3% and 26.0% (SCIN test: 200 images).")

f = st.file_uploader("Upload a skin photo", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB"); st.image(img, width=300)
    with torch.no_grad():
        p = torch.softmax(load(path)(tf(img).unsqueeze(0)), dim=1)[0]
    top = p.argsort(descending=True)[:3]
    if p[top[0]] < THRESHOLD:
        st.error("Low confidence. The model is not sure, so please consult a doctor.")
    if KEYS[int(top[0])] == "melanoma_bcc":
        st.warning("The top match is a possible serious lesion. Please see a doctor soon.")
    for i in top:
        st.write(f"{NAMES[int(i)]}: {p[i]*100:.1f}%"); st.progress(float(p[i]))
    st.caption("The image is processed in memory and is not saved. Percentages are model scores, not calibrated probabilities.")