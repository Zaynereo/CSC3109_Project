"""
Measure prediction confidence per model on the official validation set.

Confidence = the max softmax probability the model assigns to its predicted
class. A well-calibrated model's mean confidence is close to its accuracy;
the stacking Ensemble is expected to be much lower (under-confident) because it
applies softmax to each backbone, combines them, then softmaxes again.

Writes report/tables/confidence.csv and prints a summary table.

Usage (from the project root):
    python src/confidence.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import get_dataloaders
from models import CustomCNN, ResNet18Model, MobileNetV3Model, SwinTinyModel, EnsembleModel
from utils import set_seed, get_device

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4
SEED = 42
MODELS = ["custom_cnn", "resnet18", "mobilenetv3", "swin_tiny", "ensemble"]


def build(name):
    if name == "custom_cnn":
        return CustomCNN(NUM_CLASSES), True
    if name == "resnet18":
        return ResNet18Model(NUM_CLASSES), False
    if name == "mobilenetv3":
        return MobileNetV3Model(NUM_CLASSES), False
    if name == "swin_tiny":
        return SwinTinyModel(NUM_CLASSES), False
    if name == "ensemble":
        model = EnsembleModel(NUM_CLASSES)
        model.load_individual_checkpoints(
            "model/resnet18_best.pt", "model/mobilenetv3_best.pt", "model/swin_tiny_best.pt")
        return model, False
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = get_device()
    rows = []

    for name in MODELS:
        ckpt = Path(f"model/{name}_best.pt")
        if not ckpt.exists():
            print(f"Skipping {name}: {ckpt} not found")
            continue

        set_seed(SEED)
        model, use_custom = build(name)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model = model.to(device).eval()

        _, _, val_loader = get_dataloaders(
            batch_size=args.batch_size, num_workers=args.num_workers,
            use_custom_transforms=use_custom)

        confs, correct_confs = [], []
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                probs = F.softmax(model(images), dim=1)
                conf, pred = probs.max(1)
                confs.extend(conf.cpu().tolist())
                hit = pred.eq(labels)
                correct += hit.sum().item()
                total += labels.size(0)
                correct_confs.extend(conf[hit].cpu().tolist())

        acc = 100.0 * correct / total
        mean_conf = 100.0 * float(np.mean(confs))
        mean_conf_correct = 100.0 * float(np.mean(correct_confs)) if correct_confs else 0.0
        rows.append({
            "Model": name,
            "Accuracy (%)": round(acc, 2),
            "Mean Confidence (%)": round(mean_conf, 2),
            "Mean Confidence when Correct (%)": round(mean_conf_correct, 2),
            "Confidence - Accuracy": round(mean_conf - acc, 2),
        })
        print(f"{name:14s} acc={acc:6.2f}  mean_conf={mean_conf:6.2f}  "
              f"conf_when_correct={mean_conf_correct:6.2f}")

    df = pd.DataFrame(rows)
    out = Path("report/tables/confidence.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("\nSaved", out)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
