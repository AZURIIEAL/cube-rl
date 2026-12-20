"""The networks. Each takes (B, 54) colours and returns (B,) estimated turns left to solve.

circles: a CNN whose filters slide around the nine circles (the main network)
mlp:     plain fully connected layers with shortcuts (the baseline)
"""

import torch
from torch import nn
from torch.nn import functional as F

from game.rules import CIRCLE_DOTS


def _neighbours():
    """For each dot, on each of its two circles: the dot before it, itself and the dot after it."""
    found = [[] for _ in range(54)]
    for dots in CIRCLE_DOTS:
        for i, dot in enumerate(dots):
            found[dot].append([dots[i - 1], dot, dots[(i + 1) % 12]])
    return torch.tensor(found)                                      # (54, 2, 3)


class CircleBlock(nn.Module):
    """Slides 3-wide filters around every circle, then lets each dot merge its two circles.

    This is an ordinary circular convolution, computed in a faster order: the filters' three
    columns are applied to every dot once, then each dot adds up the results around it.
    """

    def __init__(self, channels):
        super().__init__()
        self.filters = nn.Linear(channels, 3 * channels)
        self.merge = nn.Linear(2 * channels, channels)
        before, _, after = _neighbours().unbind(2)
        self.register_buffer("before", before.flatten(), persistent=False)
        self.register_buffer("after", after.flatten(), persistent=False)

    def slide(self, x):
        """(B, 54, C) -> (B, 54, 2, C): the filters' output for each dot, on each of its circles."""
        batch, _, channels = x.shape
        from_before, own, from_after = self.filters(x).chunk(3, dim=2)
        around = from_before.index_select(1, self.before) + from_after.index_select(1, self.after)
        return around.view(batch, 54, 2, channels) + own[:, :, None]

    def forward(self, x):
        return x + F.relu(self.merge(F.relu(self.slide(x)).flatten(2)))


class CircleCNN(nn.Module):
    def __init__(self, channels=64, blocks=4, hidden=512):
        super().__init__()
        self.colour = nn.Embedding(6, channels)                     # the same as one-hot, then a linear layer
        self.position = nn.Parameter(torch.randn(54, channels) * 0.1)
        self.blocks = nn.Sequential(*[CircleBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(channels), nn.Flatten(),
                                  nn.Linear(54 * channels, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, states):
        return self.head(self.blocks(self.colour(states.int()) + self.position)).squeeze(1)


class MLPBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, x):
        return F.relu(x + self.net(x))


class MLP(nn.Module):
    def __init__(self, first=2048, width=512, blocks=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(324, first), nn.ReLU(), nn.Linear(first, width), nn.ReLU(),
                                 *[MLPBlock(width) for _ in range(blocks)], nn.Linear(width, 1))

    def forward(self, states):
        return self.net(F.one_hot(states.long(), 6).flatten(1).float()).squeeze(1)


NETWORKS = {"circles": CircleCNN, "mlp": MLP}


def build(name):
    return NETWORKS[name]()


def score(network, states, chunk=8192):
    """Estimated turns left, without learning from it."""
    device = states.device.type
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        return torch.cat([network(part).float() for part in states.split(chunk)])
