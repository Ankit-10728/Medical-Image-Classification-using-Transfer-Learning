"""Day 2: test-time augmentation (TTA) + melanoma threshold tuning, on the VALIDATION set.

The test set is NOT touched here. The chosen settings are saved to
results/threshold.json and used once on the test set later (Day 3).

Run from the project root:
    python src/tune_threshold.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from dataset import CLASSES, SkinLesionDataset
from model import build_model

MODEL_NAME = "efficientnet_b0"
IMG_SIZE = 320
CKPT_PATH = Path(f"checkpoints/{MODEL_NAME}_{IMG_SIZE}/best_model.pth")
RESULTS_DIR = Path("results")
TARGET_MEL_RECALL = 0.70  # catch at least 80% of melanomas
MEL = CLASSES.index("mel")


def load_model(device):
    """Build the same architecture as in training and load the trained weights."""
    model = build_model(MODEL_NAME, pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    """Class probabilities for every image. With tta=True, each image is also
    predicted flipped horizontally, vertically and both ways, and the 4 results are averaged."""
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        views = [images]
        if tta:
            # images have shape (batch, channels, height, width): dim 3 = width, dim 2 = height
            views += [images.flip(3), images.flip(2), images.flip(2).flip(3)]
        probs = 0
        for view in views:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(view)
            probs = probs + torch.softmax(logits.float(), dim=1)
        all_probs.append((probs / len(views)).cpu())
        all_labels.append(labels)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def apply_mel_threshold(probs, threshold):
    """Predict 'mel' whenever P(mel) >= threshold; otherwise the most likely non-mel class."""
    others = probs.copy()
    others[:, MEL] = -1  # hide mel so argmax picks the best other class
    preds = others.argmax(1)
    preds[probs[:, MEL] >= threshold] = MEL
    return preds


def score(labels, preds):
    is_mel, pred_mel = (labels == MEL).astype(int), (preds == MEL).astype(int)
    return {
        "bal_acc": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "mel_recall": recall_score(is_mel, pred_mel),
        "mel_precision": precision_score(is_mel, pred_mel, zero_division=0),
    }


def print_row(name, s):
    print(f"{name:24s} bal_acc {s['bal_acc']:.3f} | macro_f1 {s['macro_f1']:.3f} | "
          f"mel recall {s['mel_recall']:.3f} | mel precision {s['mel_precision']:.3f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(exist_ok=True)
    model = load_model(device)
    loader = DataLoader(SkinLesionDataset("val", IMG_SIZE), batch_size=32,
                        shuffle=False, num_workers=2)

    # ---- Part 1: does TTA help? ----
    probs_plain, labels = predict_probs(model, loader, device, tta=False)
    probs_tta, _ = predict_probs(model, loader, device, tta=True)
    plain = score(labels, probs_plain.argmax(1))
    tta = score(labels, probs_tta.argmax(1))

    print("\n=== PART 1: TEST-TIME AUGMENTATION (validation set) ===")
    print_row("Without TTA", plain)
    print_row("With TTA (4 views)", tta)
    use_tta = tta["macro_f1"] >= plain["macro_f1"]
    print("-> Using TTA" if use_tta else "-> TTA didn't help, not using it")
    probs = probs_tta if use_tta else probs_plain
    base = tta if use_tta else plain

    # ---- Part 2: melanoma threshold sweep ----
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    sweep = [score(labels, apply_mel_threshold(probs, t)) for t in thresholds]

    # Highest threshold that still reaches the target recall = fewest false alarms
    ok = [t for t, s in zip(thresholds, sweep) if s["mel_recall"] >= TARGET_MEL_RECALL]
    best_t = float(max(ok)) if ok else float(thresholds[0])
    chosen = score(labels, apply_mel_threshold(probs, best_t))

    print("\n=== PART 2: MELANOMA THRESHOLD (validation set) ===")
    print("threshold | mel recall | mel precision | macro_f1")
    for t, s in zip(thresholds, sweep):
        if t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            print(f"   {t:.2f}   |   {s['mel_recall']:.3f}    |     {s['mel_precision']:.3f}     |  {s['macro_f1']:.3f}")

    print(f"\nChosen threshold: {best_t:.2f} (target mel recall >= {TARGET_MEL_RECALL})")
    print_row("Default (highest prob)", base)
    print_row(f"Mel threshold {best_t:.2f}", chosen)

    # ---- Plot: the recall vs false-alarm trade-off ----
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, [s["mel_recall"] for s in sweep], label="Melanoma recall")
    ax.plot(thresholds, [s["mel_precision"] for s in sweep], label="Melanoma precision")
    ax.plot(thresholds, [s["macro_f1"] for s in sweep], label="Macro F1 (all classes)")
    ax.axvline(best_t, color="gray", linestyle="--", label=f"Chosen = {best_t:.2f}")
    ax.set_xlabel("Melanoma probability threshold")
    ax.set_ylabel("Score")
    ax.set_title("Melanoma threshold trade-off (validation set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mel_threshold_curve.png", dpi=150)

    # ---- Save settings for Day 3 ----
    settings = {
        "model_name": MODEL_NAME,
        "img_size": IMG_SIZE,
        "use_tta": bool(use_tta),
        "mel_threshold": best_t,
        "target_mel_recall": TARGET_MEL_RECALL,
        "val_default": base,
        "val_with_threshold": chosen,
    }
    (RESULTS_DIR / "threshold.json").write_text(json.dumps(settings, indent=2))
    print(f"\nSaved {RESULTS_DIR / 'threshold.json'} and {RESULTS_DIR / 'mel_threshold_curve.png'}")


if __name__ == "__main__":
    main()