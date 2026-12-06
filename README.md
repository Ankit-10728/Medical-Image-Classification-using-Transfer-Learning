# Skin Lesion Classification using Transfer Learning

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B)](https://skin-lession-classification-using-transfer-learning-10728.streamlit.app/)

Classifies dermoscopy images of skin lesions into **7 types** (including melanoma) by fine-tuning an
ImageNet-pretrained **EfficientNet-B0** on the HAM10000 dataset, with **Grad-CAM** heatmaps showing
where the model looks.

**Try it:** [skin-lession-classification-using-transfer-learning-10728.streamlit.app](https://skin-lession-classification-using-transfer-learning-10728.streamlit.app/)

> **Not a medical device.** Student portfolio project. It can be wrong and must never be used to diagnose anyone.

## Highlights

- **Melanoma recall raised from 52.8% to 71.1% at the same precision** (44%) on the held-out test set:
  113 of 159 melanomas caught instead of 84.
- **Leakage-safe evaluation:** data split by `lesion_id`, so photos of the same lesion never appear in
  both training and test sets.
- **Two-stage transfer learning:** train a new 7-class head on a frozen backbone, then fine-tune the whole network.
- **Honest model selection:** every choice (epoch, image size, TTA, melanoma threshold) was made on the
  validation set; the test set was used once, at the end.
- **Explainability:** Grad-CAM heatmaps for correct predictions and for missed melanomas.
- **Deployed:** public Streamlit app, trained on a laptop GPU (RTX 3050, 4 GB).

## Results (held-out test set, 1,431 images)

| System | Balanced acc. | Macro F1 | ROC-AUC | Melanoma recall | Melanoma precision | Melanomas called "mole" |
|---|---|---|---|---|---|---|
| Baseline (224 px) | 0.672 | 0.648 | 0.942 | 0.528 | 0.442 | 43 |
| 320 px | 0.686 | 0.682 | 0.958 | 0.553 | 0.611 | 46 |
| **320 px + melanoma threshold 0.12 (final)** | **0.686** | **0.676** | **0.958** | **0.711** | **0.448** | **31** |

What each step contributed:

- **Higher resolution (224 → 320 px)** made the model better overall (macro F1 +0.034, ROC-AUC 0.942 → 0.958,
  melanoma precision 0.44 → 0.61). Fine lesion details such as irregular borders survive at 320 px.
- **The melanoma threshold** turned that extra precision into recall: the model flags melanoma whenever
  P(melanoma) ≥ 0.12, even if another class is more likely. For screening, a false alarm (a second look by a
  doctor) costs far less than a missed melanoma. The threshold was tuned on validation for 70% recall and gave
  71% on test.
- **Test-time augmentation** (averaging flipped copies) was tried and gave no gain on validation (macro F1 0.765
  vs 0.767), so it is not used.

### Per-class results (final system)

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| akiec: actinic keratosis | 0.587 | 0.587 | 0.587 | 46 |
| bcc: basal cell carcinoma | 0.735 | 0.824 | 0.777 | 74 |
| bkl: benign keratosis | 0.719 | 0.586 | 0.646 | 157 |
| df: dermatofibroma | 0.667 | 0.471 | 0.552 | 17 |
| mel: melanoma | 0.448 | 0.711 | 0.550 | 159 |
| nv: melanocytic nevus (mole) | 0.945 | 0.876 | 0.909 | 958 |
| vasc: vascular lesion | 0.682 | 0.750 | 0.714 | 20 |

![Confusion matrix](results/confusion_matrix.png)

![Melanoma threshold trade-off](results/mel_threshold_curve.png)

## Explainability (Grad-CAM)

Grad-CAM highlights the regions of the image that pushed the model towards its prediction
(red = strong influence). It is used to check that the model looks at the lesion rather than at
artefacts such as rulers, hair or dark image corners.

**Correct predictions, one per class:**

![Grad-CAM on correct predictions](results/gradcam_correct.png)

**Melanomas the model still calls a mole** (its most dangerous mistake):

![Grad-CAM on missed melanomas](results/gradcam_missed_melanoma.png)

## Approach

1. **Data:** [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), 10,015 dermoscopy
   images, 7 classes, heavily imbalanced (67% are moles; dermatofibroma has ~115 images).
2. **Split:** `StratifiedGroupKFold` grouped by `lesion_id` and stratified by diagnosis:
   7,153 train / 1,431 validation / 1,431 test.
3. **Preprocessing and augmentation:** random resized crops, flips, 90° rotations and colour jitter for
   training; resize only for validation and test; ImageNet normalisation.
4. **Model:** EfficientNet-B0 (`timm`, ImageNet weights) with its 1,000-class head replaced by a 7-class head.
5. **Training:** stage 1 trains only the head (3 epochs, lr 1e-3, backbone frozen); stage 2 fine-tunes all
   4M weights (15 epochs, lr 1e-4, cosine schedule). AdamW, mixed precision, class-weighted cross-entropy
   for the imbalance. The best epoch is kept by validation macro F1.
6. **Decision threshold:** melanoma cut-off chosen on the validation set (highest threshold reaching
   ≥ 70% melanoma recall).
7. **Evaluation:** one final run on the test set, comparing the baseline with the improved system.

## Limitations

- **Test scores are about 0.10 lower than validation** (balanced accuracy 0.686 vs 0.789). The baseline
  showed the same gap: validation was used for selecting the epoch and the threshold, which makes it optimistic.
- **Rare classes are tiny:** only 17 dermatofibroma and 20 vascular test images, so their scores are noisy.
- **The threshold has a cost:** more benign lesions are flagged as possible melanoma
  (87 moles and 40 benign keratoses in the test set).
- **Melanoma vs mole remains the hardest distinction:** 31 melanomas are still classified as moles.
- **No "not a skin lesion" option:** any uploaded photo is forced into one of the 7 classes.
- **Single dataset:** trained on dermoscopy images only; not validated on other hospitals, cameras, skin tones
  or ordinary phone photos.

## Project structure

```
├── src/
│   ├── make_splits.py      # leakage-safe train/val/test split
│   ├── dataset.py          # PyTorch Dataset + augmentations
│   ├── model.py            # pretrained EfficientNet + freeze/unfreeze helpers
│   ├── train.py            # two-stage training
│   ├── tune_threshold.py   # TTA check + melanoma threshold (validation set)
│   ├── evaluate.py         # final test-set evaluation, baseline vs improved
│   └── gradcam.py          # Grad-CAM heatmaps; prediction helper used by the apps
├── deploy/
│   ├── streamlit_app.py    # web app (deployed on Streamlit Community Cloud)
│   └── requirements.txt    # CPU-only dependencies for deployment
├── app.py                  # Gradio version of the app, for running locally
├── notebooks/01_eda.ipynb  # exploratory data analysis
├── checkpoints/            # final model (efficientnet_b0_320) + training logs
├── results/                # metrics, confusion matrix, Grad-CAM images, threshold settings
└── examples/               # sample test images for the app
```

## How to run

```bash
git clone https://github.com/Ankit-10728/Medical-Image-Classification-using-Transfer-Learning.git
cd Medical-Image-Classification-using-Transfer-Learning
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

**Run the app only** (the trained model is included):

```bash
pip install streamlit
streamlit run deploy/streamlit_app.py
```

**Reproduce the full pipeline:** download HAM10000 from Kaggle, put `HAM10000_metadata.csv` in `data/raw/`
and all images in `data/raw/images/`, then:

```bash
python src/make_splits.py       # creates data/splits.csv
python src/train.py             # final model: img_size 320, batch_size 16 in CONFIG (baseline: 224 / 32)
python src/tune_threshold.py    # picks the melanoma threshold on validation
python src/evaluate.py          # one-time test-set evaluation
python src/gradcam.py           # heatmap figures
```

Training takes about 15 minutes at 320 px on an RTX 3050 laptop GPU.

## Dataset and credits

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
The dataset is licensed **CC BY-NC 4.0**, so the trained model and example images are for non-commercial use only.

## Author

**Ankit Kumar** ·