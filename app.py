"""Day 5: Gradio web app for the skin lesion classifier.

Run from the project root:
    python app.py
Then open http://127.0.0.1:7860 in your browser. Stop it with Ctrl+C.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # lets us import dataset.py, gradcam.py, etc. from src/

import gradio as gr  # noqa: E402
import torch  # noqa: E402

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

DISCLAIMER = (
    "**Not a medical device.** This is a student portfolio project trained on the public "
    "HAM10000 dermoscopy dataset. It can be wrong, it was only trained on dermoscopy images "
    "(not normal phone photos), and it must never be used to diagnose anyone. "
    "See a dermatologist about any skin lesion that worries you."
)

# Load the model once when the app starts (not on every request)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL, SETTINGS = load_final_model(DEVICE)
THRESHOLD = SETTINGS["mel_threshold"]
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))


def predict(image):
    if image is None:
        return None, None, "Upload an image first."

    probs, pred, overlay = explain(MODEL, image, SETTINGS, DEVICE)
    scores = {FULL_NAMES[c]: float(p) for c, p in zip(CLASSES, probs)}
    code = CLASSES[pred]

    note = f"### Prediction: {FULL_NAMES[code]}"
    if code == "mel" and probs.argmax() != pred:
        # Flagged by the screening threshold, not because melanoma was the top class
        note += (f"\n\nFlagged as **possible melanoma** because its melanoma probability "
                 f"({probs[pred]:.0%}) is above the {THRESHOLD:.0%} screening threshold. "
                 f"The model leans towards catching melanoma, accepting more false alarms.")
    return scores, overlay, note


with gr.Blocks(title="Skin Lesion Classifier") as demo:
    gr.Markdown(
        "# Skin Lesion Classifier\n"
        "EfficientNet-B0 fine-tuned with transfer learning on HAM10000 (7 lesion types). "
        "Upload a dermoscopy image to see the prediction and a Grad-CAM heatmap of where "
        "the model looked."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Dermoscopy image")
            button = gr.Button("Classify", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=image_in, label="Try an example")
        with gr.Column():
            note_out = gr.Markdown()
            scores_out = gr.Label(num_top_classes=7, label="Class probabilities")
            heatmap_out = gr.Image(label="Grad-CAM: red = regions that drove the prediction")

    button.click(predict, inputs=image_in, outputs=[scores_out, heatmap_out, note_out])
    gr.Markdown(DISCLAIMER)


if __name__ == "__main__":
    demo.launch()