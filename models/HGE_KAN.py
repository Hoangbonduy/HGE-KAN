"""HGE_KAN blocks 1-2: shared channel-independent encoder and forecast head."""
from torch import nn

from layers.StandardNorm import Normalize


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.enc_in = configs.enc_in
        self.pred_len = configs.pred_len
        self.normalize_layer = Normalize(
            self.enc_in, affine=True, subtract_last=False, non_norm=False
        )
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, stride=4, padding=2, bias=True),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(start_dim=1),
            nn.Linear(128, 16, bias=True),
        )
        self.forecast_head = nn.Linear(16, self.pred_len, bias=True)

    def encode(self, x_enc):
        """Normalize this window and return channel embeddings [B, C, 16]."""
        if x_enc.ndim != 3 or x_enc.shape[-1] != self.enc_in:
            raise ValueError(f'Expected [B, L, {self.enc_in}], got {tuple(x_enc.shape)}')
        x_norm = self.normalize_layer(x_enc, 'norm')
        batch, length, channels = x_norm.shape
        x_channels = x_norm.transpose(1, 2).reshape(batch * channels, 1, length)
        return self.encoder(x_channels).reshape(batch, channels, 16)

    def forecast(self, x_enc, x_mark_enc=None, debug_store=None):
        # Keep normalization and its inverse in the same forward/window.
        z = self.encode(x_enc)
        forecast = self.forecast_head(z).transpose(1, 2)
        return self.normalize_layer(forecast, 'denorm')

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                mask=None, debug_store=None):
        return self.forecast(x_enc, x_mark_enc, debug_store)
