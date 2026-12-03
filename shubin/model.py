from torch import nn
from torch.nn import functional as F


def interpolate(x, permutation, lam):
    return lam * x + (1 - lam) * x[permutation]


def mixed_loss(logits, y, permutation, lam):
    return (lam * F.cross_entropy(logits, y) +
            (1 - lam) * F.cross_entropy(logits, y[permutation]))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(64, 128), nn.Linear(128, 64), nn.Linear(64, 32)])
        self.classifier = nn.Linear(32, 10)

    def forward(self, x, layer=None, permutation=None, lam=1.0, return_features=False):
        if layer == 0:
            x = interpolate(x, permutation, lam)
        features = []
        for k, module in enumerate(self.layers, 1):
            x = F.relu(module(x))
            if layer == k:
                x = interpolate(x, permutation, lam)
            features.append(x)
        logits = self.classifier(x)
        return (logits, features) if return_features else logits
