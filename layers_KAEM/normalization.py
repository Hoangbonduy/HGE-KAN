from typing import NamedTuple
import torch
from torch import nn

class Statistics(NamedTuple):
    mean: torch.Tensor
    scale: torch.Tensor

class CausalNormalization(nn.Module):
    def __init__(self, mode='noStd', eps=1e-5, num_features=None, affine=False):
        super().__init__()
        if mode not in ('noStd', 'RevIN') or eps <= 0:
            raise ValueError('Expected noStd or RevIN and positive epsilon')
        if affine and (num_features is None or int(num_features) < 1):
            raise ValueError('affine=True requires positive num_features')
        self.mode, self.eps = mode, eps
        self.affine = bool(affine)
        self.num_features = int(num_features) if num_features is not None else None
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True).detach()
        scale = (torch.ones_like(mean) if self.mode == 'noStd' else
                 ((x - mean).square().mean(-1, keepdim=True) + self.eps).sqrt().detach())
        stats = Statistics(mean, scale)
        return self.normalize(x, stats), stats

    def normalize(self, x, stats):
        z = (x - stats.mean) / stats.scale
        if self.affine:
            w = self.affine_weight.to(z).view(1, -1, 1)
            b = self.affine_bias.to(z).view(1, -1, 1)
            z = z * w + b
        return z

    def inverse(self, x, stats):
        if self.affine:
            w = self.affine_weight.to(x).view(1, -1, 1)
            b = self.affine_bias.to(x).view(1, -1, 1)
            x = (x - b) / (w + self.eps * self.eps)
        return x * stats.scale + stats.mean
