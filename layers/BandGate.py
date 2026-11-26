"""Horizon-only routing and cross-band forecast heads."""

import math

import torch
from torch import nn

from layers.SplineLinear import SplineLinear

HGE_KAN_TAU = 0.05


class PairMLP(nn.Module):
    """One 1→3→1 tanh MLP per source-band pair, ten parameters per pair."""

    def __init__(self, pairs):
        super().__init__()
        self.input_weight = nn.Parameter(torch.full((pairs, 3), 2.0))
        self.input_bias = nn.Parameter(torch.tensor([1.3, 0.0, -1.3]).repeat(pairs, 1))
        self.output_weight = nn.Parameter(torch.zeros(pairs, 3))
        self.output_bias = nn.Parameter(torch.zeros(pairs))

    def forward(self, x):
        hidden = (x.unsqueeze(-1) * self.input_weight + self.input_bias).tanh()
        return (hidden * self.output_weight).sum(dim=-1) + self.output_bias


class BandGate(nn.Module):
    def __init__(self, utility="kan", gain_scale=1.0, rank=4, *, fixed_mask=None, independent_gate=False, block_size=24):
        super().__init__()
        self.targets, self.sources, self.bands, self.blocks = 7, 6, 2, 4
        self.block_size, self.rank = block_size, rank
        pairs = self.targets * self.sources * self.bands
        self.utility_kind = utility
        self.independent_gate = independent_gate or fixed_mask is not None
        if utility == "kan":
            self.utility = SplineLinear(1, pairs)
        elif utility == "mlp":
            self.utility = PairMLP(pairs)
        else:
            raise ValueError(f"Unknown utility model {utility!r}")
        self.register_buffer("coordinates", torch.linspace(-1.0, 1.0, self.blocks).reshape(-1, 1))
        self.register_buffer("gain_scale", torch.tensor(gain_scale))
        self.log_tau = nn.Parameter(torch.full((self.targets, 1, 1, 1), math.log(math.expm1(0.25))))
        source_indices = [source for target in range(self.targets)
                          for source in range(self.targets) if source != target]
        self.register_buffer("source_indices", torch.tensor(source_indices), persistent=False)
        self.register_buffer("fixed_mask", fixed_mask)
        if rank is None:
            self.low_projection = nn.Parameter(
                torch.zeros(self.targets, self.sources, self.blocks, 4, self.block_size))
            self.high_projection = nn.Parameter(
                torch.zeros(self.targets, self.sources, self.blocks, 16, self.block_size))
            self.register_parameter("decoder", None)
        else:
            self.low_projection = nn.Parameter(torch.zeros(self.targets, self.sources, 4, rank))
            self.high_projection = nn.Parameter(torch.zeros(self.targets, self.sources, 16, rank))
            self.decoder = nn.Parameter(torch.empty(self.targets, self.blocks, rank, self.block_size))
            nn.init.uniform_(self.decoder, -1 / math.sqrt(rank), 1 / math.sqrt(rank))

    def cross_parameters(self):
        parameters = [self.low_projection, self.high_projection, self.log_tau]
        if self.decoder is not None:
            parameters.append(self.decoder)
        return parameters

    def standardized_gain(self):
        coordinates = self.coordinates * 3 if self.utility_kind == "kan" else self.coordinates
        return self.utility(coordinates).transpose(0, 1).reshape(
            self.targets, self.sources, self.bands, self.blocks)

    def weights(self):
        positive = self.standardized_gain().relu()
        tau = torch.nn.functional.softplus(self.log_tau) + 1e-6
        if self.fixed_mask is not None:
            # Keep train-selected sources open even if the fitted gain crosses zero.
            positive = positive.clamp_min(1e-6) * self.fixed_mask
        if self.independent_gate:
            return positive / (positive + tau)
        return positive / (positive.sum(dim=(1, 2), keepdim=True) + tau)

    def project(self, features, projection):
        batch = len(features)
        pairs = self.targets * self.sources
        source = features.reshape(batch, pairs, features.shape[-1]).transpose(0, 1)
        latent = torch.bmm(source, projection.flatten(0, 1)).transpose(0, 1)
        return latent.reshape(batch, self.targets, self.sources, self.rank)

    def forward(self, low, high, weights=None):
        if weights is None:
            weights = self.weights()
        if self.decoder is None:
            low_coef, high_coef = self.effective_coefficients(weights)
            inputs = torch.cat((low, high), dim=-1).permute(1, 0, 2, 3).flatten(2)
            matrix = torch.cat((low_coef, high_coef), dim=-2).permute(0, 1, 3, 2, 4)
            matrix = matrix.reshape(self.targets, inputs.shape[-1],
                                    self.blocks * self.block_size)
            return torch.bmm(inputs, matrix).transpose(0, 1)
        low_z = self.project(low, self.low_projection)
        high_z = self.project(high, self.high_projection)
        mixed = (weights[:, :, 0].transpose(1, 2).unsqueeze(0) @ low_z
                 + weights[:, :, 1].transpose(1, 2).unsqueeze(0) @ high_z)
        batch = len(low)
        latent = mixed.reshape(batch, self.targets * self.blocks, self.rank).transpose(0, 1)
        result = torch.bmm(latent, self.decoder.flatten(0, 1)).transpose(0, 1)
        return result.reshape(batch, self.targets, self.blocks * self.block_size)

    def forward_from_bottlenecks(self, low, high):
        low, high = (
            features.index_select(1, self.source_indices).reshape(
                len(features), self.targets, self.sources, features.shape[-1])
            for features in (low, high)
        )
        return self(low, high).transpose(1, 2)

    def effective_coefficients(self, weights):
        if self.decoder is None:
            low, high = self.low_projection, self.high_projection
        else:
            decoder = self.decoder.unsqueeze(1)
            low = self.low_projection.unsqueeze(2) @ decoder
            high = self.high_projection.unsqueeze(2) @ decoder
        return low * weights[:, :, 0, :, None, None], high * weights[:, :, 1, :, None, None]

    def effective_l2(self, weights):
        """Ridge-style penalty on the effective cross coefficients, per forecast output."""
        low, high = self.effective_coefficients(weights)
        return (low.square().sum() + high.square().sum()) / (self.targets * self.blocks * self.block_size)



def make_hge_kan_gate(block_size, *, fixed_mask=None):
    """Construct the locked direct Spline-KAN gate with constant tau."""
    gate = BandGate("kan", rank=None, fixed_mask=fixed_mask, independent_gate=True, block_size=block_size)
    with torch.no_grad():
        gate.log_tau.fill_(math.log(math.expm1(HGE_KAN_TAU - 1e-6)))
    gate.log_tau.requires_grad_(False)
    return gate
