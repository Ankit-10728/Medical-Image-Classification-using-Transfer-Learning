"""Streamlit web app for the skin lesion classifier (free hosting on Streamlit Community Cloud).

Run locally from the project root:
    streamlit run deploy/streamlit_app.py
"""
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root (one level above deploy/)
sys.path.insert(0, str(ROOT / "src"))          # lets us import dataset.py, gradcam.py, ...
os.chdir(ROOT)  # src/ code uses paths like results/threshold.json, relative to the project root

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from dataset import CLASSES  # noqa: E402
from gradcam import explain, load_final_model  # noqa: E402

FULL_NAMES = {
    "akiec": "Actinic keratosis (pre-cancerous)",
    "bcc": "Basal cell carcinoma (cancer)",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma (benign)",
    "mel": "Melanoma (cancer)",
    "nv": "Melanocytic nevus (common mole, benign)",
    "vasc": "Vascular lesion (benign)",
}

st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬", layout="wide")


@st.cache_resource  # runs once; the loaded model is shared by every visitor
def get_model():
    device = torch.device("cpu")  # Community Cloud has no GPU
    model, settings = load_final_model(device)
    return model, settings, device, threading.Lock()


MODEL, SETTINGS, DEVICE, LOCK = get_model()
THRESHOLD = SETTINGS["mel_threshold"]
EXAMPLES = sorted(p.name for p in (ROOT / "examples").glob("*.jpg"))

st.title("Skin Lesion Classifier")
st.write(
    "EfficientNet-B0 fine-tuned with transfer learning on HAM10000 (7 lesion types). "
    "Upload a dermoscopy image to see the prediction and a Grad-CAM heatmap of where the model looked."
)

left, right = st.columns(2)

with left:
    uploaded = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"])
    example = st.selectbox("...or try an example", ["(none)"] + EXAMPLES)
    image = None
    if uploaded is not None:
        image = Image.open(uploaded)
    elif example != "(none)":
        image = Image.open(ROOT / "examples" / example)
    if image is not None:
        st.image(image, caption="Input image")

with right:
    if image is None:
        st.info("Upload an image or pick an example to see the prediction.")
    else:
        with st.spinner("Analysing..."), LOCK:  # one prediction at a time (Grad-CAM hooks the model)
            probs, pred, overlay = explain(MODEL, image, SETTINGS, DEVICE)
        code = CLASSES[pred]

        st.subheader(f"Prediction: {FULL_NAMES[code]}")
        if code == "mel" and probs.argmax() != pred:
            st.warning(
                f"Flagged as **possible melanoma** because its melanoma probability "
                f"({probs[pred]:.0%}) is above the {THRESHOLD:.0%} screening threshold. "
                f"The model leans towards catching melanoma, accepting more false alarms."
            )

        table = pd.DataFrame({
            "Lesion type": [FULL_NAMES[c] for c in CLASSES],
            "Probability": probs * 100,
        }).sort_values("Probability", ascending=False)
        st.dataframe(
            table, hide_index=True,
            column_config={"Probability": st.column_config.ProgressColumn(
                "Probability", min_value=0, max_value=100, format="%.1f%%")},
        )

        st.image(overlay, caption="Grad-CAM: red = regions that drove the prediction")

st.divider()
st.caption(
    "**Not a medical device.** This is a student portfolio project trained on the public HAM10000 "
    "dermoscopy dataset (Tschandl et al., 2018, CC BY-NC 4.0). It can be wrong, it was only trained on "
    "dermoscopy images (not normal phone photos), and it must never be used to diagnose anyone. "
    "See a dermatologist about any skin lesion that worries you."
)
