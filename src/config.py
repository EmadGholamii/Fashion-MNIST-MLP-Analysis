from dataclasses import dataclass
import random

import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    epochs: int = 150
    seed: int = 42
    val_fraction: float = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
