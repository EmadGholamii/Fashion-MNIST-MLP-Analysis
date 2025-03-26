"""Original MLP architecture: Linear -> BatchNorm -> ReLU -> Dropout."""
from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden_sizes=(350, 250, 150, 70), input_size=784, output_size=10, dropout=0.3):
        super().__init__()
        if not hidden_sizes or any(h <= 0 for h in hidden_sizes):
            raise ValueError("Specify positive hidden layer sizes")
        layers = []
        previous = input_size
        for width in hidden_sizes:
            layers.extend([nn.Linear(previous, width), nn.BatchNorm1d(width),
                           nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x.flatten(start_dim=1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
