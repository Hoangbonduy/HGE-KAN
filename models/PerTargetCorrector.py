"""First-day, per-target correction for the frozen C checkpoint."""

import torch
from torch import nn

from models.HGE_KAN_C import SplineLinear

CHANNELS = 7
HOURS = 24


class PerTargetLinearCorrector(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(CHANNELS, (CHANNELS - 1) * feat_dim, HOURS))
        self.bias = nn.Parameter(torch.zeros(CHANNELS, HOURS))

    def forward(self, features):
        delta = torch.matmul(features.transpose(0, 1), self.weight)
        return (delta + self.bias.unsqueeze(1)).permute(1, 2, 0)


class PerTargetLowRankSplineCorrector(nn.Module):
    def __init__(self, feat_dim, rank=8):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear((CHANNELS - 1) * feat_dim, rank), SplineLinear(rank, HOURS))
            for _ in range(CHANNELS)
        )
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, features):
        return torch.stack([head(features[:, target]) for target, head in enumerate(self.heads)], dim=-1)


def other_channels(features):
    """Map [batch, channel, feature] to [batch, target, 6 * feature]."""
    indices = torch.tensor([source for target in range(CHANNELS)
                            for source in range(CHANNELS) if source != target])
    selected = features.index_select(1, indices.to(features.device))
    return selected.reshape(features.size(0), CHANNELS, (CHANNELS - 1) * features.size(-1))


def correct_first_day(forecast_norm, delta_norm):
    return torch.cat((forecast_norm[:, :HOURS] + delta_norm, forecast_norm[:, HOURS:]), dim=1)


class FrozenCWithCorrector(nn.Module):
    def __init__(self, model_c, corrector, feat_dim):
        super().__init__()
        self.model_c = model_c.requires_grad_(False).eval()
        self.corrector = corrector
        self.feat_dim = feat_dim

    def train(self, mode=True):
        super().train(mode)
        self.model_c.eval()
        return self

    def frozen_outputs(self, history):
        normalized = self.model_c.normalized_history(history)
        forecast, embedding = self.model_c.normalized_forecast_with_embedding(normalized)
        return normalized[..., -96:], embedding, forecast.transpose(1, 2)

    def forward(self, history):
        with torch.no_grad():
            tail, embedding, forecast = self.frozen_outputs(history)
        features = tail if self.feat_dim == 96 else embedding
        delta_norm = self.corrector(other_channels(features))
        return self.model_c.normalize_layer(correct_first_day(forecast, delta_norm), 'denorm')
