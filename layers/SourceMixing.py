"""Directed source mixing and per-horizon counterfactual gain targets."""
import torch
from torch import nn


class SourceMixer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels < 2:
            raise ValueError('Source mixing requires at least two channels')
        self.alpha = nn.Parameter(torch.zeros(channels, channels - 1))
        sources = [[j for j in range(channels) if j != i] for i in range(channels)]
        self.register_buffer('source_indices', torch.tensor(sources, dtype=torch.long))

    def forward(self, history, slots=None, permutation=None):
        # history [B,C,L] is already RevIN-normalized for each variable.
        batch, channels, length = history.shape
        if slots is None:
            slots = torch.arange(channels - 1, device=history.device).view(1, 1, -1)
            slots = slots.expand(batch, channels, -1)
        indices = self.source_indices.unsqueeze(0).expand(batch, -1, -1).gather(2, slots)
        batch_index = torch.arange(batch, device=history.device).view(batch, 1, 1)
        source = history[batch_index, indices]
        if permutation is not None:
            # Only source samples are permuted; destinations/statistics stay fixed.
            source = history[permutation[batch_index], indices]
        weights = self.alpha.unsqueeze(0).expand(batch, -1, -1).gather(2, slots).tanh()
        mixed = history.unsqueeze(2) + weights.unsqueeze(-1) * source
        return mixed, source, weights, slots


def gain_targets(real, shuffled, target):
    """Positive gain means the genuine source beats its shuffled counterpart."""
    return ((shuffled - target).square() - (real - target).square()).detach()
