"""Streamlit web app for the skin lesion classifier (free hosting on Streamlit Community Cloud).
Layout styled after the Gradio version: upload + Classify on the left, results on the right.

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
ORANGE = "#ea580c"

st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬", layout="wide")

# ---------------------------------------------------------------- styling (Gradio-like dark panels)
st.markdown(f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
header[data-testid="stHeader"] {{background: transparent;}}
.block-container {{padding-top: 2rem; max-width: 1500px;}}
h1 {{font-weight: 700 !important;}}

/* small label chip at the top-left of each panel */
.panel-label {{
    display: inline-block; font-size: 0.82rem; color: #e4e4e7;
    background: #18181b; border: 1px solid #3f3f46; border-radius: 6px;
    padding: 2px 10px; margin-bottom: 0.6rem;
}}
/* big orange Classify button */
button[data-testid="stBaseButton-primary"] {{
    height: 3rem; font-size: 1.1rem; font-weight: 600;
    background: {ORANGE}; border: none; border-radius: 8px;
}}
button[data-testid="stBaseButton-primary"] p {{font-size: 1.1rem; font-weight: 600;}}
/* empty-state placeholder inside a panel */
.placeholder {{
    display: flex; align-items: center; justify-content: center;
    color: #71717a; font-size: 1.8rem;
}}
/* probability list (like Gradio's Label component) */
.top-label {{font-size: 1.9rem; font-weight: 700; text-align: center; margin: 0.4rem 0 1rem 0;}}
.prob-row {{margin: 0.35rem 0 0.8rem 0; font-family: ui-monospace, Menlo, Consolas, monospace;}}
.prob-head {{display: flex; justify-content: space-between; font-size: 0.95rem;}}
.bar {{height: 4px; background: #3f3f46; border-radius: 2px; margin-top: 4px;}}
.fill {{height: 4px; background: #a1a1aa; border-radius: 2px;}}
.fill.top {{background: {ORANGE};}}
</style>
""", unsafe_allow_html=True)


def placeholder(icon, height):
    st.markdown(f'<div class="placeholder" style="min-height:{height}px">{icon}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- model (loaded once for all visitors)
@st.cache_resource
def get_model():
    device = torch.device("cpu")  # Community Cloud has no GPU
    model, settings = load_final_model(device)
    return model, settings, device, threading.Lock()


MODEL, SETTINGS, DEVICE, LOCK = get_model()
THRESHOLD = SETTINGS["mel_threshold"]
EXAMPLES = sorted((ROOT / "examples").glob("*.jpg"))

# session state: which example is chosen, the uploader's key (changing it clears the uploader), last result
st.session_state.setdefault("example", None)
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("result", None)
st.session_state.setdefault("source", None)

# ---------------------------------------------------------------- header
st.title("Skin Lesion Classifier")
st.write("EfficientNet-B0 fine-tuned with transfer learning on HAM10000 (7 lesion types). Upload a dermoscopy "
         "image to see the prediction and a Grad-CAM heatmap of where the model looked.")

left, right = st.columns(2, gap="medium")

# ---------------------------------------------------------------- left: input
with left:
    with st.container(border=True):
        st.markdown('<span class="panel-label">🖼️ Dermoscopy image</span>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Dermoscopy image", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed",
                                    key=f"uploader_{st.session_state.uploader_key}")
        if uploaded is not None:
            image, source = Image.open(uploaded), f"upload:{uploaded.name}:{uploaded.size}"
        elif st.session_state.example is not None:
            image, source = Image.open(st.session_state.example), f"example:{st.session_state.example}"
        else:
            image, source = None, None

        if source != st.session_state.source:  # new input → clear the old result
            st.session_state.source, st.session_state.result = source, None
        if image is not None:
            st.image(image)

    if st.button("Classify", type="primary", width="stretch"):
        if image is None:
            st.warning("Upload an image or pick an example first.")
        else:
            with st.spinner("Analysing..."), LOCK:  # one prediction at a time (Grad-CAM hooks the model)
                st.session_state.result = explain(MODEL, image, SETTINGS, DEVICE)

    if EXAMPLES:
        st.caption("☰ Try an example")
        cols = st.columns(6)
        for col, path in zip(cols, EXAMPLES):
            with col:
                st.image(Image.open(path).resize((120, 90)))
                if st.button("Use", key=f"ex_{path.name}"):
                    st.session_state.example = path
                    st.session_state.uploader_key += 1  # clears any uploaded file
                    st.rerun()

# ---------------------------------------------------------------- right: results
result = st.session_state.result
with right:
    with st.container(border=True):
        st.markdown('<span class="panel-label">📊 Class probabilities</span>', unsafe_allow_html=True)
        if result is None:
            placeholder("📊", 70)
        else:
            probs, pred, _ = result
            code = CLASSES[pred]
            rows = sorted(zip(CLASSES, probs), key=lambda x: -x[1])
            html = f'<div class="top-label">{FULL_NAMES[code]}</div>'
            for i, (c, p) in enumerate(rows):
                html += (f'<div class="prob-row"><div class="prob-head"><span>{FULL_NAMES[c]}</span>'
                         f'<span>{p:.0%}</span></div><div class="bar"><div class="fill{" top" if c == code else ""}"'
                         f' style="width:{p * 100:.1f}%"></div></div></div>')
            st.markdown(html, unsafe_allow_html=True)
            if code == "mel" and probs.argmax() != pred:
                st.warning(f"Flagged as **possible melanoma** because its melanoma probability "
                           f"({probs[pred]:.0%}) is above the {THRESHOLD:.0%} screening threshold. "
                           f"The model leans towards catching melanoma, accepting more false alarms.")

    with st.container(border=True):
        st.markdown('<span class="panel-label">🔥 Grad-CAM: red = regions that drove the prediction</span>',
                    unsafe_allow_html=True)
        if result is None:
            placeholder("🖼️", 220)
        else:
            st.image(result[2], width="stretch")

# ---------------------------------------------------------------- disclaimer
st.markdown(
    "**Not a medical device.** This is a student portfolio project trained on the public HAM10000 dermoscopy "
    "dataset (Tschandl et al., 2018, CC BY-NC 4.0). It can be wrong, it was only trained on dermoscopy images "
    "(not normal phone photos), and it must never be used to diagnose anyone. See a dermatologist about any "
    "skin lesion that worries you."
)