"""Shared first-day correction on top of the frozen linear forecaster."""

import torch
from torch import nn

from layers.ChannelIndependentLinear import ChannelIndependentLinear as LinearForecaster


class Model(LinearForecaster):
    correction_input_len = 96
    forecast_loss_horizon = 24
    input_projection = nn.Linear

    def __init__(self, configs):
        super().__init__(configs)
        if self.seq_len < self.correction_input_len or self.pred_len < self.forecast_loss_horizon:
            raise ValueError('The correction needs 96 input steps and at least 24 forecast steps.')
        if configs.is_training:
            if not configs.base_checkpoint:
                raise ValueError('Training the correction requires --base_checkpoint.')
            self.load_state_dict(torch.load(configs.base_checkpoint, map_location='cpu', weights_only=True))
        self.requires_grad_(False)
        self.correction = nn.Sequential(
            self.input_projection(self.correction_input_len, 16),
            nn.Linear(16, self.forecast_loss_horizon),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def normalized_forecast_with_embedding(self, history):
        baseline = super().normalized_forecast(history)
        embedding = self.correction[0](history[..., -self.correction_input_len:])
        delta = self.correction[1](embedding)
        delta = delta - delta.mean(dim=-1, keepdim=True)
        first_day = baseline[..., :self.forecast_loss_horizon] + delta
        forecast = torch.cat((first_day, baseline[..., self.forecast_loss_horizon:]), dim=-1)
        return forecast, embedding

    def normalized_forecast(self, history):
        return self.normalized_forecast_with_embedding(history)[0]
