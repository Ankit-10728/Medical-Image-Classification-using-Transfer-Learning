"""Day 4: Grad-CAM heatmaps - which part of the image drove the model's decision?

Creates two figures in results/:
  gradcam_correct.png          - one correctly classified test image per class
  gradcam_missed_melanoma.png  - melanomas the final model still called 'nv'

The functions load_final_model() and explain() are reused by the web app (app.py).

Run from the project root:
    python src/gradcam.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch.utils.data import DataLoader

from dataset import CLASSES, IMG_DIR, SkinLesionDataset, get_transforms
from model import build_model
from tune_threshold import apply_mel_threshold, predict_probs

RESULTS_DIR = Path("results")
SETTINGS_PATH = RESULTS_DIR / "threshold.json"
MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")


def load_final_model(device):
    """Load the final model and the settings (image size, melanoma threshold) chosen on validation."""
    settings = json.loads(SETTINGS_PATH.read_text())
    name, size = settings["model_name"], settings["img_size"]
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(f"checkpoints/{name}_{size}/best_model.pth"),
                                     map_location=device))
    model.eval()
    return model, settings


def explain(model, image, settings, device):
    """Predict one PIL image. Returns (7 class probabilities, predicted class index, heatmap overlay).

    Uses the same preprocessing as validation/test and the same melanoma threshold.
    (TTA is not applied here; it was switched off because it didn't help.)
    """
    size = settings["img_size"]
    image = image.convert("RGB")
    x = get_transforms("val", size)(image=np.array(image))["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    pred = int(apply_mel_threshold(probs[None], settings["mel_threshold"])[0])

    # Grad-CAM: how strongly each region of the last feature map pushed the score of `pred` up.
    # model.bn2 is EfficientNet's final feature layer (10x10 regions for a 320px input).
    with GradCAM(model=model, target_layers=[model.bn2]) as cam:
        heatmap = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]

    rgb = np.asarray(image.resize((size, size)), dtype=np.float32) / 255.0  # 0-1 range for overlay
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
    return probs, pred, overlay


def plot_grid(model, settings, device, image_ids, true_labels, title, path):
    """Top row: original images. Bottom row: heatmaps with the prediction."""
    n = len(image_ids)
    if n == 0:
        print(f"No images for: {title}")
        return
    size = settings["img_size"]
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6))
    axes = np.array(axes).reshape(2, n)
    for i, (image_id, true) in enumerate(zip(image_ids, true_labels)):
        image = Image.open(IMG_DIR / f"{image_id}.jpg")
        probs, pred, overlay = explain(model, image, settings, device)
        axes[0, i].imshow(image.convert("RGB").resize((size, size)))
        axes[0, i].set_title(f"true: {CLASSES[true]}", fontsize=10)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"pred: {CLASSES[pred]} ({probs[pred]:.0%})", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, settings = load_final_model(device)

    # Predict the whole test set once, to choose which images to visualize
    test_ds = SkinLesionDataset("test", settings["img_size"])
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)
    probs, labels = predict_probs(model, loader, device, tta=settings["use_tta"])
    preds = apply_mel_threshold(probs, settings["mel_threshold"])
    image_ids = test_ds.df["image_id"].to_numpy()  # same order as the predictions (shuffle=False)

    # 1. For each class, the correctly classified image the model was most confident about
    ids, trues = [], []
    for c in range(len(CLASSES)):
        idx = np.where((labels == c) & (preds == c))[0]
        if len(idx):
            best = idx[probs[idx, c].argmax()]
            ids.append(image_ids[best])
            trues.append(c)
    plot_grid(model, settings, device, ids, trues,
              "Correct predictions: where the model looks",
              RESULTS_DIR / "gradcam_correct.png")

    # 2. Melanomas the model still called a harmless mole (its most dangerous mistake)
    missed = np.where((labels == MEL) & (preds == NV))[0][:6]
    plot_grid(model, settings, device, image_ids[missed], labels[missed],
              "Missed melanomas (predicted nv): what did the model look at?",
              RESULTS_DIR / "gradcam_missed_melanoma.png")


if __name__ == "__main__":
    main()