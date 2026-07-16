# CSC3109 Machine Learning Group Project — Aerial Scene Recognition

A deep-learning image-classification system for **fine-grained aerial scene recognition**.
It classifies aerial images into four visually confusable categories and compares
five modelling approaches, ending in a containerised inference service.

**Classes:** `baseball_field` · `basketball_court` · `football_field` · `tennis_court`

---

## 1. Project Overview

The dataset is a partition of a 38-category aerial-imagery benchmark containing four
*visually confusable* land-use categories, making fine-grained classification the core
challenge. We build an end-to-end pipeline — EDA → preprocessing/augmentation →
training & tuning → evaluation → containerised deployment — and benchmark five models.

### Dataset structure
```
data/
├── train/          # 2800 images (700 per class) — training + internal validation
│   ├── baseball_field/  basketball_court/  football_field/  tennis_court/
└── val/            # 400 images (100 per class) — official held-out test set
    ├── baseball_field/  basketball_court/  football_field/  tennis_court/
```

- **`data/train/`** is split **80/20** into a training set (2240) and an *internal*
  validation set (560) used to tune hyper-parameters and drive early stopping.
- **`data/val/`** is the official held-out set, used **only** for final evaluation.

---

## 2. Repository Structure
```
CSC3109_Project/
├── data/                       # Dataset (train/ + val/)
├── src/
│   ├── dataset.py              # Data loading + 80/20 internal split
│   ├── transforms.py           # Augmentation & normalization
│   ├── models.py               # The five model architectures
│   ├── train.py                # Training loop (early stopping, checkpointing)
│   ├── tune.py                 # Hyper-parameter sweep
│   ├── evaluate.py             # Evaluation on the official val set
│   ├── predict.py              # Single-image CLI prediction
│   ├── utils.py                # Seeds, device, plots
│   ├── check_dataset.py        # Dataset verification
│   └── run_pipeline.ipynb      # One-click orchestration notebook (Colab-ready)
├── notebooks/
│   └── 01_eda.ipynb            # Exploratory data analysis
├── model/                      # classes.json + <model>_best.pt checkpoints
├── report/
│   ├── figures/                # Curves, confusion matrices, EDA plots
│   └── tables/                 # results_table.csv + per-class metric CSVs
├── app/
│   ├── app.py                  # Streamlit inference app
│   └── samples/                # Bundled demo images (one per class)
├── Dockerfile                  # Streamlit inference container (port 8501)
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## 3. Model Architectures

| Model | Type | Input | Notes |
|---|---|---|---|
| **Custom CNN** | From scratch | 256×256 | 4 conv blocks (BatchNorm + MaxPool), dropout FC head |
| **ResNet18** | Transfer (ImageNet) | 224×224 | Dropout + new FC head for 4 classes |
| **MobileNetV3-Small** | Transfer (ImageNet) | 224×224 | Lightweight; custom classifier head |
| **Swin Transformer (Tiny)** | Transfer (ImageNet) | 224×224 | Hierarchical windowed-attention ViT |
| **Ensemble** | Stacking | 224×224 | Frozen ResNet18 + MobileNetV3 + Swin → trainable meta-learner |

The **Ensemble** freezes the three transfer backbones and trains only a small
meta-learner over their concatenated softmax outputs, so it must be trained **after**
the individual models.

---

## 4. Training Strategy (anti-overfitting)

The dataset is small (2240 training images) and the classes are confusable, so the
training pipeline is tuned to generalise rather than memorise:

- **Discriminative learning rates** — pretrained backbones fine-tune at `1/10` of the
  base LR while the freshly initialised head trains at the full base LR, preventing the
  ImageNet features from being washed out.
- **Per-model default LR** — `1e-3` for from-scratch/ensemble, `3e-4` for transfer models
  (override with `--lr`).
- **Label smoothing (0.1)** — discourages over-confident logits → lower, better-calibrated
  validation loss.
- **Dropout in every classifier head** and **AdamW weight decay (0.01)**.
- **Augmentation** — `RandomResizedCrop(scale=0.6–1.0)`, H/V flips, ±15° rotation,
  color jitter, and `RandomErasing(p=0.25)`.
- **Gradient clipping (max-norm 1.0)** — stabilises Swin fine-tuning.
- **Cosine-annealing LR schedule** + **early stopping** (patience 8) on macro-F1.

Optimizer: **AdamW**. Loss: **CrossEntropy** (label-smoothed). Primary metric: **macro F1**.

---

## 5. Setup

### Local
```bash
python -m venv .venv
# Windows:  .venv\Scripts\Activate.ps1
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

# Verify the dataset
python src/check_dataset.py
```

### Google Colab
Open **`src/run_pipeline.ipynb`** in Colab. Its first cell (`COLAB_SOURCE = 'auto'`)
brings the project onto the VM automatically — via a **Google Drive zip**, a **git
clone**, or an already-present folder — then trains and evaluates end-to-end.
Enable a GPU first: *Runtime → Change runtime type → GPU*.

> Colab already ships the required stack (torch, torchvision, scikit-learn, pandas,
> matplotlib, seaborn, tqdm, PIL), so the notebook does **not** run
> `pip install -r requirements.txt` (that file is a full environment freeze and would
> clash with Colab's preinstalled CUDA build).

---

## 6. Running the Pipeline

### Option A — one notebook (recommended)
Run **`src/run_pipeline.ipynb`** top-to-bottom. It calls the scripts below in the correct
order (train individuals → train ensemble → evaluate all → show results), streaming each
script's output. Set `QUICK_TEST = True` for a 1-epoch smoke test.

### Option B — command line

**Train** (checkpoints saved to `model/<name>_best.pt`):
```bash
python src/train.py --model custom_cnn   --epochs 50 --batch_size 32
python src/train.py --model resnet18     --epochs 50 --batch_size 32
python src/train.py --model mobilenetv3  --epochs 50 --batch_size 32
python src/train.py --model swin_tiny    --epochs 50 --batch_size 32
python src/train.py --model ensemble     --epochs 50 --batch_size 32   # after the four above
```
Arguments: `--model` (`custom_cnn|resnet18|mobilenetv3|swin_tiny|ensemble`),
`--epochs` (default 50), `--batch_size` (default 32), `--lr` (optional; per-model default
if unset), `--num_workers` (default 4).

**Hyper-parameter tuning** (short LR × batch-size probe → `report/tables/tuning_results.csv`):
```bash
python src/tune.py --model resnet18 --epochs 5
```

**Evaluate** on the official val set:
```bash
python src/evaluate.py --model resnet18
```
Writes overall metrics to `report/tables/results_table.csv`, a per-class breakdown to
`report/tables/<model>_per_class_metrics.csv`, and a confusion matrix to
`report/figures/<model>_confusion_matrix.png`.

**Single-image prediction:**
```bash
python src/predict.py --image path/to/image.jpg --model resnet18
```

---

## 7. Evaluation Metrics

Each model is evaluated on the official validation set with:
**Accuracy · Macro Precision · Macro Recall · Macro F1** (primary) · **Confusion matrix**,
plus a **per-class** precision/recall/F1/support table.

### Results (official validation set, 400 images)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Custom CNN | 94.25 | 94.31 | 94.25 | 94.15 |
| **ResNet18** | **99.50** | **99.51** | **99.50** | **99.50** |
| MobileNetV3 | 98.75 | 98.75 | 98.75 | 98.75 |
| Swin-Tiny | 99.50 | 99.50 | 99.50 | 99.50 |
| Ensemble | 99.50 | 99.51 | 99.50 | 99.50 |

ResNet18 and Swin-Tiny tie on accuracy (2 errors / 400). **ResNet18 is selected for
deployment** — identical F1 at ~2.5× fewer parameters (~11.7M vs ~28M) and faster
inference. `football_field` is perfectly separated; the residual errors are the expected
`basketball_court ↔ tennis_court` confusions.

---

## 8. Deployment (Streamlit + Docker)

The final model is packaged as a **Streamlit** web app (per the CSC3109 deployment
guide) that accepts an aerial image and returns the predicted label with confidence
scores, containerised with Docker.

### Run locally
```bash
pip install streamlit torch torchvision pillow
python -m streamlit run app/app.py
# open http://localhost:8501
```

### Build & run with Docker
```bash
docker build -t csc3109-aerial:1.0 .
docker run --rm -p 8501:8501 csc3109-aerial:1.0
# open http://localhost:8501
```

### Features
- **Model selector** — a dropdown of every trained model (those with a checkpoint);
  each is lazy-loaded and cached, so you can switch without restarting.
- **Upload or sample** — upload your own aerial image, or click a bundled sample
  (`app/samples/`, one per class) so the demo works with no dataset mounted.
- **Confidence scores** — predicted class plus a probability bar for every class.
- Self-contained, CPU-only image (weights baked in; no runtime downloads).

---

## 9. Design Decisions

- **PyTorch** — flexible, debuggable, strong GPU support (CUDA / Apple MPS).
- **Transfer learning** — pretrained ImageNet features converge faster and generalise
  better on a small dataset than training from scratch.
- **Data augmentation** — makes the model robust to the lighting, rotation, scale, and
  off-centre variation observed in the EDA, and reduces overfitting.
- **Macro F1 for model selection** — treats all four classes equally on a balanced set.
- **ResNet18 for deployment** — best accuracy-per-parameter, cheapest to containerise.

---

## 10. Reproducibility

All scripts set a fixed seed (`42`) via `utils.set_seed`, and the 80/20 split uses a
seeded generator, so runs are reproducible. Model checkpoints live in `model/*.pt`;
`model/classes.json` records the class order used by the app and prediction scripts.

## 11. Troubleshooting

- **Out of memory** — lower the batch size: `--batch_size 16`.
- **Slow training** — use a GPU (Colab); reduce `--num_workers` if CPU-bound.
- **`docker build` slow first time** — it downloads the CPU PyTorch wheel (~200 MB); this
  is cached on subsequent builds.
- **Ensemble fails to train/evaluate** — train `resnet18`, `mobilenetv3`, and `swin_tiny`
  first; the ensemble stacks their checkpoints.
