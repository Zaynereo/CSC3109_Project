import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
from pathlib import Path
from transforms import train_transforms, val_transforms, custom_train_transforms, custom_val_transforms

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4

def get_dataloaders(batch_size=32, num_workers=4, use_custom_transforms=False):
    """
    Returns train, internal_val, and official_val DataLoaders.
    The 80/20 internal split comes from data/train/ only.
    Official val set is data/val/ (never used for tuning).
    """
    if use_custom_transforms:
        train_tf = custom_train_transforms
        val_tf = custom_val_transforms
    else:
        train_tf = train_transforms
        val_tf = val_transforms
    
    # Load full training set
    train_root = Path("data/train")
    full_train_dataset = ImageFolder(root=train_root, transform=train_tf)
    
    # 80/20 split for internal validation
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, internal_val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Override transform for internal val
    internal_val_dataset.dataset = ImageFolder(root=train_root, transform=val_tf)
    
    # Official validation set (never used for tuning)
    official_val_dataset = ImageFolder(root=Path("data/val"), transform=val_tf)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=False
    )
    internal_val_loader = DataLoader(
        internal_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    official_val_loader = DataLoader(
        official_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, internal_val_loader, official_val_loader
