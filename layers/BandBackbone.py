"""Two-band, low-rank channel-independent forecaster for Step 1 of the 2c ablation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from layers.ChannelIndependentLinear import ChannelIndependentLinear


class BandBackbone(ChannelIndependentLinear):
    block_count = 4
    low_rank = 4
    high_rank = 16
    kernel_size = 25

    def __init__(self, config):
        super().__init__(config)
        del self.forecast_head
        self.normalize_layer.requires_grad_(False)
        if self.pred_len % self.block_count:
            raise ValueError("The forecast horizon must divide into four equal blocks.")
        self.block_size = self.pred_len // self.block_count
        self.method = getattr(config, "band_method", "haar")
        if self.method == "haar":
            band_len = (self.seq_len + 1) // 2
        elif self.method in ("gaussian", "gaussian_shared"):
            band_len = self.seq_len
            shared = self.method == "gaussian_shared"
            self.gaussian_sigma = 8.0 if shared else 4.0
            offsets = torch.arange(self.kernel_size, dtype=torch.float32) - self.kernel_size // 2
            logits = -0.5 * (offsets / self.gaussian_sigma).square()
            filters = 1 if shared else self.enc_in
            self.filter_logits = nn.Parameter(logits.expand(filters, 1, -1).clone())
        else:
            raise ValueError(f"Unknown band decomposition: {self.method!r}")
        self.low_head = nn.Sequential(nn.Linear(band_len, self.low_rank, bias=False),
                                      nn.Linear(self.low_rank, self.pred_len))
        self.high_head = nn.Sequential(nn.Linear(band_len, self.high_rank, bias=False),
                                       nn.Linear(self.high_rank, self.pred_len))

    def filter_weights(self):
        return self.filter_logits.softmax(dim=-1)

    def split_bands(self, history):
        if self.method == "haar":
            if self.seq_len % 2:
                history = torch.cat((history, history[..., -1:]), dim=-1)
            even, odd = history[..., ::2], history[..., 1::2]
            scale = math.sqrt(0.5)
            return (even + odd) * scale, (even - odd) * scale
        pad = self.kernel_size // 2
        left = history[..., :1].expand(*history.shape[:-1], pad)
        right = history[..., -1:].expand(*history.shape[:-1], pad)
        padded = torch.cat((left, history, right), dim=-1)
        weights = self.filter_weights()
        if self.method == "gaussian_shared":
            # Treat each channel as a separate example of the same convolution.
            low = F.conv1d(padded.reshape(-1, 1, padded.size(-1)), weights).reshape_as(history)
        else:
            low = F.conv1d(padded, weights, groups=self.enc_in)
        return low, history - low

    def encode_bands(self, history):
        low, high = self.split_bands(history)
        return self.low_head[0](low), self.high_head[0](high)

    def forecast_from_bands(self, low, high):
        return self.low_head[1](low) + self.high_head[1](high)

    def normalized_forecast(self, history):
        return self.forecast_from_bands(*self.encode_bands(history))

    def forecast_with_bottlenecks(self, x_enc):
        low, high = self.encode_bands(self.normalized_history(x_enc))
        forecast = self.forecast_from_bands(low, high).transpose(1, 2)
        normalizer = self.normalize_layer
        base = normalizer(forecast, 'denorm')
        scale = normalizer.stdev / (normalizer.affine_weight + normalizer.eps ** 2)
        return base, low, high, scale

