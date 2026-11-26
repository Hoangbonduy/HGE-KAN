"""The locked HGE-KAN forecast with a frozen two-band backbone and spline gates."""

from types import SimpleNamespace

import torch
from torch import nn

from layers.BandBackbone import BandBackbone
from layers.BandGate import make_hge_kan_gate


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        backbone_config = SimpleNamespace(enc_in=configs.enc_in, seq_len=configs.seq_len,
                                          pred_len=configs.pred_len, band_method="gaussian_shared")
        self.backbone = BandBackbone(backbone_config).requires_grad_(False)
        self.cross = make_hge_kan_gate(self.backbone.block_size)
        if configs.enc_in != self.cross.targets:
            raise ValueError("HGE-KAN requires the seven ETT channels.")

    def load_pretrained(self, backbone_checkpoint, cross_checkpoint):
        backbone_state = torch.load(backbone_checkpoint, map_location="cpu", weights_only=True)
        cross_state = torch.load(cross_checkpoint, map_location="cpu", weights_only=True)
        cross_state.pop("fixed_mask", None)
        self.backbone.load_state_dict(backbone_state)
        self.cross.load_state_dict(cross_state)
        return self

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        base, low, high, scale = self.backbone.forecast_with_bottlenecks(x_enc)
        return base + self.cross.forward_from_bottlenecks(low, high) * scale
