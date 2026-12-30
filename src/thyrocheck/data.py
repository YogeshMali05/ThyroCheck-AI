from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def train_tf(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def eval_tf(size=224):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def make_loaders(data_dir, size=224, batch=32, val_frac=0.2, seed=42, workers=2):
    """data_dir must contain one sub-folder per class (e.g. benign/, malignant/)."""
    root = Path(data_dir)
    full = datasets.ImageFolder(root)
    n_val = int(len(full) * val_frac)
    g = torch.Generator().manual_seed(seed)
    tr_idx, va_idx = random_split(range(len(full)), [len(full) - n_val, n_val], generator=g)
    tr = torch.utils.data.Subset(datasets.ImageFolder(root, train_tf(size)), tr_idx.indices)
    va = torch.utils.data.Subset(datasets.ImageFolder(root, eval_tf(size)), va_idx.indices)
    return (DataLoader(tr, batch, shuffle=True, num_workers=workers),
            DataLoader(va, batch, shuffle=False, num_workers=workers), full.classes)
