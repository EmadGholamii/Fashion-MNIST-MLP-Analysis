"""Load Fashion-MNIST with a separate stratified validation set."""
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")


def load_datasets(root="data", val_fraction=0.1, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    training = datasets.FashionMNIST(root=str(Path(root)), train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(root=str(Path(root)), train=False, download=True, transform=transform)
    indices = np.arange(len(training))
    train_idx, val_idx = train_test_split(indices, test_size=val_fraction, random_state=seed,
                                         stratify=np.asarray(training.targets))
    return Subset(training, train_idx), Subset(training, val_idx), test


def make_loaders(datasets_tuple, batch_size, seed):
    train, val, test = datasets_tuple
    if batch_size < 2 or len(train) < 2:
        raise ValueError("BatchNorm requires at least two training examples per batch")
    # Avoid a final singleton batch (BatchNorm cannot train on it).
    drop_last = len(train) % batch_size == 1
    return (DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=drop_last,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(val, batch_size=batch_size, shuffle=False),
            DataLoader(test, batch_size=batch_size, shuffle=False))
