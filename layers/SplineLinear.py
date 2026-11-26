"""Cubic spline layer shared by the horizon gate and first-day correction."""

import torch
from torch import nn
from torch.nn import functional as F


class SplineLinear(nn.Linear):
    """Apply w*x plus a learned cubic B-spline on a fixed five-interval grid."""

    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features)
        grid_min, grid_max, intervals = -3.0, 3.0, 5
        # The cubic basis centers include one point beyond each grid endpoint.
        centers = torch.arange(-1, intervals + 2, dtype=torch.float32)
        self.register_buffer('centers', centers)
        self.grid_min, self.grid_max = grid_min, grid_max
        self.grid_spacing = (grid_max - grid_min) / intervals
        self.spline_weight = nn.Parameter(torch.zeros(out_features, in_features * len(centers)))

    def forward(self, x):
        # Hold the spline constant beyond the grid while the linear term remains active.
        position = (x.clamp(self.grid_min, self.grid_max) - self.grid_min) / self.grid_spacing
        distance = (position.unsqueeze(-1) - self.centers).abs()
        outer = (2 - distance).clamp_min(0)
        inner = (1 - distance).clamp_min(0)
        basis = (outer * outer * outer - 4 * inner * inner * inner) / 6
        return super().forward(x) + F.linear(basis.flatten(-2), self.spline_weight)

