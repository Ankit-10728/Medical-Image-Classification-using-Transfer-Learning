"""Day 3: final evaluation on the held-out TEST set.

Compares three systems on the same test images:
  1. Baseline: 224px model, highest-probability prediction
  2. 320px model, highest-probability prediction (+ TTA if it was chosen)
  3. Final: 320px model + melanoma threshold chosen on the validation set

Run ONCE, after tune_threshold.py (from the project root):
    python src/evaluate.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from dataset import CLASSES, SkinLesionDataset
from model import build_model
from tune_threshold import apply_mel_threshold, predict_probs

RESULTS_DIR = Path("results")
BASELINE = {"model_name": "efficientnet_b0", "img_size": 224}
MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")


def test_probs(model_name, img_size, device, tta=False):
    """Load a trained model from its checkpoint folder and predict every test image."""
    model = build_model(model_name, pretrained=False).to(device)
    ckpt = Path(f"checkpoints/{model_name}_{img_size}/best_model.pth")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    loader = DataLoader(SkinLesionDataset("test", img_size), batch_size=32,
                        shuffle=False, num_workers=2)
    return predict_probs(model, loader, device, tta=tta)


def metrics(labels, probs, preds):
    is_mel, pred_mel = (labels == MEL).astype(int), (preds == MEL).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "macro_roc_auc": roc_auc_score(labels, probs, multi_class="ovr", average="macro"),
        "mel_recall": recall_score(is_mel, pred_mel),
        "mel_precision": precision_score(is_mel, pred_mel, zero_division=0),
        "mel_missed_as_nv": int(((labels == MEL) & (preds == NV)).sum()),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = json.loads((RESULTS_DIR / "threshold.json").read_text())
    name, size = settings["model_name"], settings["img_size"]
    use_tta, threshold = settings["use_tta"], settings["mel_threshold"]
    tta_label = " + TTA" if use_tta else ""

    # ---- Predict the test set with both models ----
    base_probs, labels = test_probs(BASELINE["model_name"], BASELINE["img_size"], device)
    probs, _ = test_probs(name, size, device, tta=use_tta)
    final_preds = apply_mel_threshold(probs, threshold)

    rows = {
        f"Baseline ({BASELINE['img_size']}px)": metrics(labels, base_probs, base_probs.argmax(1)),
        f"{size}px{tta_label}": metrics(labels, probs, probs.argmax(1)),
        f"{size}px{tta_label} + mel threshold {threshold:.2f}": metrics(labels, probs, final_preds),
    }

    # ---- Comparison table (terminal + markdown file for the README) ----
    header = "| System | Bal. acc | Macro F1 | ROC-AUC | Mel recall | Mel precision | Mel called nv |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for system, m in rows.items():
        lines.append(f"| {system} | {m['balanced_accuracy']:.3f} | {m['macro_f1']:.3f} | "
                     f"{m['macro_roc_auc']:.3f} | {m['mel_recall']:.3f} | "
                     f"{m['mel_precision']:.3f} | {m['mel_missed_as_nv']} |")
    table = "\n".join(lines)
    print("\n=== TEST SET: BASELINE vs IMPROVED ===")
    print(table)

    # ---- Detailed results for the final system ----
    report = classification_report(labels, final_preds, target_names=CLASSES, digits=3)
    print("\n=== FINAL SYSTEM: PER-CLASS REPORT ===")
    print(report)

    print("=== FINAL SYSTEM: CONFUSION MATRIX (rows = true class, columns = predicted) ===")
    print("       " + " ".join(f"{c:>6s}" for c in CLASSES))
    for c, row in zip(CLASSES, confusion_matrix(labels, final_preds)):
        print(f"{c:>6s} " + " ".join(f"{v:6d}" for v in row))

    cm = confusion_matrix(labels, final_preds, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(f"Test confusion matrix: {size}px, mel threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)

    # ---- Save ----
    (RESULTS_DIR / "comparison.md").write_text(table + "\n")
    (RESULTS_DIR / "test_metrics.json").write_text(json.dumps(rows, indent=2))
    (RESULTS_DIR / "classification_report.txt").write_text(report)
    print(f"\nSaved comparison.md, test_metrics.json, classification_report.txt "
          f"and confusion_matrix.png to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()