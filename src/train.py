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
        # Clip gradients to stabilise training (important for the Swin
        # transformer, whose gradients can spike early in fine-tuning).
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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

def build_optimizer(model, model_name, base_lr, weight_decay=0.01):
    """Build an AdamW optimizer with discriminative learning rates.

    Pretrained backbones are fine-tuned at 1/10th of the base LR while the
    freshly initialised classifier head trains at the full base LR. This keeps
    the ImageNet features from being washed out (the main cause of the noisy,
    overfit validation loss at a flat 1e-3 LR) while still letting the new head
    learn quickly.
    """
    if model_name == 'custom_cnn':
        # Trained from scratch: one LR for the whole network.
        return optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    if model_name == 'ensemble':
        # Only the meta-learner is trainable; the backbones are frozen.
        trainable = filter(lambda p: p.requires_grad, model.parameters())
        return optim.AdamW(trainable, lr=base_lr, weight_decay=weight_decay)

    # Select the head module lazily — accessing e.g. model.backbone.classifier
    # on a ResNet (which has .fc instead) would raise AttributeError.
    head_attr = {
        'resnet18': 'fc',
        'mobilenetv3': 'classifier',
        'swin_tiny': 'head',
    }[model_name]
    head = getattr(model.backbone, head_attr)

    head_ids = {id(p) for p in head.parameters()}
    head_params = [p for p in model.parameters() if id(p) in head_ids]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    return optim.AdamW([
        {'params': backbone_params, 'lr': base_lr * 0.1},
        {'params': head_params, 'lr': base_lr},
    ], lr=base_lr, weight_decay=weight_decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True,
                        choices=['custom_cnn', 'resnet18', 'mobilenetv3', 'swin_tiny', 'ensemble'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=None,
                        help="Base learning rate. If unset, a sensible per-model "
                             "default is used (1e-3 from-scratch, 3e-4 fine-tuning).")
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    # Pretrained backbones need a lower base LR than a network trained from
    # scratch; a flat 1e-3 over-fits and destabilises the fine-tuned models.
    if args.lr is None:
        args.lr = 1e-3 if args.model in ('custom_cnn', 'ensemble') else 3e-4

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
    
    # Label smoothing discourages over-confident logits, which lowers the
    # validation loss and improves generalisation on confusable classes.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Discriminative LR (backbone vs head) for transfer models; a single LR for
    # custom_cnn/ensemble. The builder also scopes the optimizer to trainable
    # params only, so the ensemble's frozen backbones are excluded.
    optimizer = build_optimizer(model, model_name, base_lr=args.lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_macro_f1 = 0.0
    patience_counter = 0
    patience = 8
    min_delta = 1e-4  # ignore tiny, noise-level "improvements"
    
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
        if macro_f1 > best_macro_f1 + min_delta:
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
