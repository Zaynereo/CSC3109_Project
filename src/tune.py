import argparse
import itertools
from pathlib import Path

import pandas as pd
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from models import CustomCNN, ResNet18Model, MobileNetV3Model, SwinTinyModel
from utils import set_seed, get_device
from train import train_epoch, validate, compute_macro_f1, build_optimizer

NUM_CLASSES = 4
SEED = 42

MODEL_BUILDERS = {
    'custom_cnn': lambda: (CustomCNN(num_classes=NUM_CLASSES), True),
    'resnet18': lambda: (ResNet18Model(num_classes=NUM_CLASSES), False),
    'mobilenetv3': lambda: (MobileNetV3Model(num_classes=NUM_CLASSES), False),
    'swin_tiny': lambda: (SwinTinyModel(num_classes=NUM_CLASSES), False),
}

def run_config(model_name, lr, batch_size, epochs, num_workers, device):
    set_seed(SEED)
    model, use_custom_transforms = MODEL_BUILDERS[model_name]()
    model = model.to(device)

    train_loader, internal_val_loader, _ = get_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
        use_custom_transforms=use_custom_transforms
    )

    # Mirror the real training regime so the sweep is representative.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = build_optimizer(model, model_name, base_lr=lr, weight_decay=0.01)

    best_macro_f1 = 0.0
    for _ in range(epochs):
        train_epoch(model, train_loader, criterion, optimizer, device)
        _, _, val_preds, val_labels = validate(model, internal_val_loader, criterion, device)
        best_macro_f1 = max(best_macro_f1, compute_macro_f1(val_labels, val_preds))

    return best_macro_f1

def main():
    parser = argparse.ArgumentParser(
        description="Small grid search over learning rate / batch size, logged for the report."
    )
    parser.add_argument('--model', type=str, required=True, choices=list(MODEL_BUILDERS.keys()))
    parser.add_argument('--lrs', type=float, nargs='+', default=[1e-3, 5e-4, 1e-4])
    parser.add_argument('--batch_sizes', type=int, nargs='+', default=[16, 32])
    parser.add_argument('--epochs', type=int, default=5, help="Short probe run per config")
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    device = get_device()
    results = []

    for lr, batch_size in itertools.product(args.lrs, args.batch_sizes):
        print(f"\n--- {args.model}: lr={lr}, batch_size={batch_size}, epochs={args.epochs} ---")
        macro_f1 = run_config(args.model, lr, batch_size, args.epochs, args.num_workers, device)
        print(f"Best internal Macro F1 over {args.epochs} epochs: {macro_f1:.4f}")
        results.append({
            'Model': args.model,
            'LR': lr,
            'Batch Size': batch_size,
            'Probe Epochs': args.epochs,
            'Best Macro F1': round(macro_f1, 4)
        })

    new_df = pd.DataFrame(results)

    results_path = Path("report/tables/tuning_results.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if results_path.exists():
        existing_df = pd.read_csv(results_path)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined_df = new_df
    combined_df.to_csv(results_path, index=False)

    best = new_df.loc[new_df['Best Macro F1'].idxmax()]
    print(f"\nBest config for {args.model}: LR={best['LR']}, Batch Size={best['Batch Size']} "
          f"(Macro F1={best['Best Macro F1']:.4f})")
    print(f"Sweep results saved to {results_path}")

if __name__ == "__main__":
    main()
