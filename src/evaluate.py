import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import argparse
import pandas as pd
from tqdm import tqdm

from dataset import get_dataloaders
from models import CustomCNN, ResNet18Model, MobileNetV3Model, SwinTinyModel, EnsembleModel
from utils import set_seed, get_device, plot_confusion_matrix
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
)

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4
SEED = 42

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return all_labels, all_preds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=['custom_cnn', 'resnet18', 'mobilenetv3', 'swin_tiny', 'ensemble'])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()
    
    set_seed(SEED)
    device = get_device()
    
    # Select model
    if args.model == 'custom_cnn':
        model = CustomCNN(num_classes=NUM_CLASSES)
        use_custom_transforms = True
        model_name = "custom_cnn"
    elif args.model == 'resnet18':
        model = ResNet18Model(num_classes=NUM_CLASSES)
        use_custom_transforms = False
        model_name = "resnet18"
    elif args.model == 'mobilenetv3':
        model = MobileNetV3Model(num_classes=NUM_CLASSES)
        use_custom_transforms = False
        model_name = "mobilenetv3"
    elif args.model == 'swin_tiny':
        model = SwinTinyModel(num_classes=NUM_CLASSES)
        use_custom_transforms = False
        model_name = "swin_tiny"
    elif args.model == 'ensemble':
        model = EnsembleModel(num_classes=NUM_CLASSES)
        use_custom_transforms = False
        model_name = "ensemble"
        # Load individual checkpoints
        model.load_individual_checkpoints(
            'model/resnet18_best.pt',
            'model/mobilenetv3_best.pt',
            'model/swin_tiny_best.pt'
        )
    
    # Load checkpoint
    checkpoint_path = f"model/{model_name}_best.pt"
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    
    # Get official validation dataloader
    _, _, official_val_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_custom_transforms=use_custom_transforms
    )
    
    # Evaluate
    all_labels, all_preds = evaluate_model(model, official_val_loader, device)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    macro_precision = precision_score(all_labels, all_preds, average='macro') * 100
    macro_recall = recall_score(all_labels, all_preds, average='macro') * 100
    macro_f1 = f1_score(all_labels, all_preds, average='macro') * 100
    
    print(f"\n{'='*60}")
    print(f"Results for {model_name} on official validation set")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Macro Precision: {macro_precision:.2f}%")
    print(f"Macro Recall: {macro_recall:.2f}%")
    print(f"Macro F1: {macro_f1:.2f}%")
    print(f"{'='*60}\n")
    
    # Per-class precision / recall / F1 (support = #images per class).
    # This is the fine-grained view the confusion matrix hints at, and shows
    # exactly which of the 4 confusable classes is hardest.
    per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    print("Per-class metrics:")
    print(f"{'Class':<18}{'Precision':>11}{'Recall':>9}{'F1':>9}{'Support':>9}")
    per_class_rows = []
    for i, cls in enumerate(CLASSES):
        print(f"{cls:<18}{per_class_p[i]*100:>10.2f}%{per_class_r[i]*100:>8.2f}%"
              f"{per_class_f1[i]*100:>8.2f}%{support[i]:>9}")
        per_class_rows.append({
            'Class': cls,
            'Precision': f"{per_class_p[i]*100:.2f}",
            'Recall': f"{per_class_r[i]*100:.2f}",
            'F1': f"{per_class_f1[i]*100:.2f}",
            'Support': int(support[i]),
        })
    print(f"{'='*60}\n")

    # Save per-class report (one CSV per model).
    per_class_path = Path(f"report/tables/{model_name}_per_class_metrics.csv")
    per_class_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
    print(f"Per-class metrics saved to {per_class_path}")

    # Save confusion matrix
    plot_confusion_matrix(
        all_labels, all_preds, CLASSES,
        f"report/figures/{model_name}_confusion_matrix.png"
    )
    
    # Append to results table
    results_path = Path("report/tables/results_table.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Determine input size and augmentation
    if model_name == 'custom_cnn':
        input_size = "256×256"
        augmentation = "Yes"
    else:
        input_size = "224×224"
        augmentation = "Yes"
    
    new_row = {
        'Model': model_name.replace('_', ' ').title(),
        'Input Size': input_size,
        'Augmentation': augmentation,
        'Epochs': 'N/A',  # Will be filled manually
        'LR': 'N/A',  # Will be filled manually
        'Accuracy': f"{accuracy:.2f}",
        'Macro Precision': f"{macro_precision:.2f}",
        'Macro Recall': f"{macro_recall:.2f}",
        'Macro F1': f"{macro_f1:.2f}"
    }
    
    if results_path.exists():
        df = pd.read_csv(results_path)
        # Update or append
        if model_name in df['Model'].str.lower().values:
            idx = df[df['Model'].str.lower() == model_name].index[0]
            for col, val in new_row.items():
                df.at[idx, col] = val
        else:
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    
    df.to_csv(results_path, index=False)
    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()
