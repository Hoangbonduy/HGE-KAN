"""CI forecasting with horizon-gated source mixing in a shared latent space."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from layers.ChannelIndependentLinear import ChannelIndependentLinear as CILinear
from models.HGE_KAN_C import SplineLinear


class Model(CILinear):
    embedding_dim = 16
    encoder_input_len = 96
    block_count = 4

    def __init__(self, configs):
        if getattr(configs, "is_training", False):
            raise ValueError("Use scripts/train_etth1_3layers.py for staged training.")
        super().__init__(configs)
        if self.seq_len < self.encoder_input_len or self.pred_len % self.block_count:
            raise ValueError("The model needs at least 96 history steps and four equal forecast blocks.")
        if self.enc_in < 2:
            raise ValueError("At least two variables are required.")
        self.block_size = self.pred_len // self.block_count
        self.normalize_layer.requires_grad_(False)
        self.encoder = SplineLinear(self.encoder_input_len, self.embedding_dim)
        self.shared_head = nn.Linear(self.embedding_dim, self.pred_len)
        sources = getattr(configs, "candidate_sources", None)
        if sources is None:
            sources = [[j for j in range(self.enc_in) if j != i] for i in range(self.enc_in)]
        sources = torch.as_tensor(sources, dtype=torch.long)
        targets = torch.arange(self.enc_in).unsqueeze(1)
        if (sources.ndim != 2 or sources.shape[0] != self.enc_in or sources.shape[1] == 0
                or (sources < 0).any() or (sources >= self.enc_in).any() or (sources == targets).any()
                or any(len(row.unique()) != len(row) for row in sources)):
            raise ValueError("Candidate rows must contain unique non-self source indices.")
        self.register_buffer("source_indices", sources)
        # Use the small dense mapping on ETTh1 to avoid DirectML gather backward fallback.
        # Larger candidate sets use a linear-size index map.
        assignment = F.one_hot(sources.flatten(), self.enc_in).float() if self.enc_in <= 7 else None
        self.register_buffer("source_assignment", assignment)
        self.source_count = sources.shape[1]
        self.pair_scale = nn.Parameter(torch.zeros(self.enc_in, self.source_count, self.embedding_dim))
        self.gain_spline = SplineLinear(1, self.enc_in * self.source_count)
        nn.init.zeros_(self.gain_spline.weight)
        nn.init.zeros_(self.gain_spline.bias)
        self.log_tau = nn.Parameter(torch.full((self.enc_in, 1, 1), math.log(math.expm1(0.01))))
        self.register_buffer("horizon_positions", torch.linspace(-3.0, 3.0, self.block_count).unsqueeze(1),
                             persistent=False)

    def encode(self, x):
        history = self.normalized_history(x)
        return self.forecast_head(history), self.encoder(history[..., -self.encoder_input_len:])

    def ci_forecast(self, backbone, z):
        return backbone + self.read_blocks(z.unsqueeze(2).expand(-1, -1, self.block_count, -1))

    def modulated_sources(self, z):
        if self.source_assignment is None:
            source = z.index_select(1, self.source_indices.flatten())
        else:
            source = (z.transpose(1, 2) @ self.source_assignment.transpose(0, 1)).transpose(1, 2)
        source = source.reshape(len(z), self.enc_in, self.source_count, self.embedding_dim)
        return source * self.pair_scale

    def read_blocks(self, z):
        weights = self.shared_head.weight.split(self.block_size)
        biases = self.shared_head.bias.split(self.block_size)
        return torch.cat([F.linear(z[:, :, i], weight, bias)
                          for i, (weight, bias) in enumerate(zip(weights, biases))], dim=-1)

    def single_source_deltas(self, z):
        # Increment from injecting one source through the very same forecast head.
        return F.linear(self.modulated_sources(z), self.shared_head.weight)

    def gains(self):
        return self.gain_spline(self.horizon_positions).transpose(0, 1).reshape(
            self.enc_in, self.source_count, self.block_count)

    def tau(self):
        return F.softplus(self.log_tau) + 1e-6

    def mixing_weights(self):
        positive = self.gains().relu()
        return positive / (positive.sum(dim=1, keepdim=True) + self.tau())

    def normalized_prediction(self, backbone, z):
        mixed = self.mixing_weights().transpose(1, 2).unsqueeze(0) @ self.modulated_sources(z)
        return backbone + self.read_blocks(z.unsqueeze(2) + mixed)

    def forecast(self, x_enc, x_mark_enc=None, debug_store=None):
        backbone, z = self.encode(x_enc)
        prediction = self.normalized_prediction(backbone, z)
        return self.normalize_layer(prediction.transpose(1, 2), "denorm")

