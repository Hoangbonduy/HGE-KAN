"""RevIN and a shared channel-independent linear forecaster."""
from torch import nn

from layers.StandardNorm import Normalize


class ChannelIndependentLinear(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.enc_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.normalize_layer = Normalize(
            self.enc_in, affine=True, subtract_last=False, non_norm=False
        )
        self.forecast_head = nn.Linear(self.seq_len, self.pred_len, bias=True)

    def normalized_history(self, x_enc):
        if x_enc.ndim != 3 or x_enc.shape[1:] != (self.seq_len, self.enc_in):
            raise ValueError(
                f'Expected [B, {self.seq_len}, {self.enc_in}], got {tuple(x_enc.shape)}'
            )
        return self.normalize_layer(x_enc, 'norm').transpose(1, 2)

    def forecast(self, x_enc, x_mark_enc=None, debug_store=None):
        forecast = self.normalized_forecast(self.normalized_history(x_enc)).transpose(1, 2)
        return self.normalize_layer(forecast, 'denorm')

    def normalized_forecast(self, history):
        return self.forecast_head(history)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                mask=None, debug_store=None):
        return self.forecast(x_enc, x_mark_enc, debug_store)
