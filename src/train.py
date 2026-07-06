import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
import argparse
from tqdm import tqdm
import sys

from dataset import get_dataloaders
from models import CustomCNN, ResNet18Model, MobileNetV3Model, SwinTinyModel, EnsembleModel
from utils import set_seed, get_device, save_figure, plot_training_curves

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4
SEED = 42

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc, all_preds, all_labels

def compute_macro_f1(all_labels, all_preds):
    from sklearn.metrics import f1_score
    return f1_score(all_labels, all_preds, average='macro')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=['custom_cnn', 'resnet18', 'mobilenetv3', 'swin_tiny', 'ensemble'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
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
        # Load and freeze individual backbone checkpoints; only the
        # meta-learner on top of them is trainable
        model.load_individual_checkpoints(
            'model/resnet18_best.pt',
            'model/mobilenetv3_best.pt',
            'model/swin_tiny_best.pt'
        )
    
    model = model.to(device)
    
    # Get dataloaders
    train_loader, internal_val_loader, _ = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_custom_transforms=use_custom_transforms
    )
    
    criterion = nn.CrossEntropyLoss()

    # For the ensemble, only the meta-learner's parameters require grad (the
    # three backbones are frozen in load_individual_checkpoints); filtering
    # here keeps the optimizer scoped to what's actually trainable for every
    # model, not just the ensemble.
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_macro_f1 = 0.0
    patience_counter = 0
    patience = 10
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    print(f"\nTraining {model_name} for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_preds, val_labels = validate(model, internal_val_loader, criterion, device)
        
        scheduler.step()
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        macro_f1 = compute_macro_f1(val_labels, val_preds)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Macro F1: {macro_f1:.4f}")
        
        # Early stopping based on macro F1
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            patience_counter = 0
            # Save best checkpoint
            Path("model").mkdir(exist_ok=True)
            torch.save(model.state_dict(), f"model/{model_name}_best.pt")
            print(f"Saved best checkpoint with Macro F1: {best_macro_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    # Save training curves
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        f"report/figures/{model_name}_curves.png"
    )
    
    print(f"\nTraining complete. Best Macro F1: {best_macro_f1:.4f}")

if __name__ == "__main__":
    main()
