import torch
from torch import nn


def mlp(dims, activation=nn.ReLU):
    layers = []
    for left, right in zip(dims, dims[1:]):
        layers.extend((nn.Linear(left, right), activation()))
    return nn.Sequential(*layers[:-1])


class ValueNet(nn.Module):
    def __init__(self, size, hidden, central=False):
        super().__init__()
        self.key = "global_state" if central else "observation"
        self.net = mlp([size, *hidden, 1], nn.Tanh if size == 7 else nn.ReLU)

    def forward(self, rows):
        return self.net(
            torch.tensor(
                [r[self.key] for r in rows],
                device=next(self.parameters()).device,
                dtype=torch.float,
            )
        ).flatten()
