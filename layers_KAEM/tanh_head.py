"""Direct per-coordinate bounded correction, without spline or quadrature."""
import torch
from torch import nn
from torch.nn import functional as F


class DirectTanhCorrection(nn.Module):
    def __init__(self, log_scale, band_sizes, smin, log_scale_max=8.0):
        super().__init__()
        self.log_scale = log_scale
        self.band_sizes, self.smin, self.log_scale_max = tuple(band_sizes), smin, float(log_scale_max)

    def forward(self, bounded_values):
        # Conditioner already applies tanh, with cmax=1 and one output per coordinate.
        scales = self.smin + torch.exp(self.log_scale.clamp(max=self.log_scale_max))
        expanded = torch.cat([scales[:, i:i+1].expand(-1,n)
                              for i,n in enumerate(self.band_sizes)], -1)
        return expanded * bounded_values.squeeze(-1), scales
