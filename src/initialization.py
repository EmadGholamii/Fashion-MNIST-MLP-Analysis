"""Three weight initialization methods from the submitted exercise."""
from torch import nn


def initialize_weights(module, method):
    if method not in ("he", "xavier", "random"):
        raise ValueError(f"Unknown initialization: {method}")
    if isinstance(module, nn.Linear):
        if method == "he":
            nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        elif method == "xavier":
            nn.init.xavier_uniform_(module.weight)
        else:
            nn.init.uniform_(module.weight, -0.1, 0.1)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
