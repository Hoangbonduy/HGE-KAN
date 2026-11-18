"""Shared Chebyshev KAN producing horizon-independent gain coefficients."""
import math
import torch
from torch import nn


def chebyshev_basis(x, terms):
    basis = [torch.ones_like(x)]
    if terms > 1:
        basis.append(x)
    for _ in range(2, terms):
        basis.append(2 * x * basis[-1] - basis[-2])
    return torch.stack(basis, dim=-1)


class ChebyshevKANLayer(nn.Module):
    def __init__(self, in_features, out_features, degree=3):
        super().__init__()
        self.coefficients = nn.Parameter(torch.empty(in_features, out_features, degree + 1))
        nn.init.normal_(self.coefficients, std=1 / math.sqrt(in_features * (degree + 1)))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.degree = degree

    def forward(self, x):
        # Learned univariate edge functions, summed at each output node.
        basis = chebyshev_basis(x.tanh(), self.degree + 1)
        return torch.einsum('...id,iod->...o', basis, self.coefficients) + self.bias


class GainKAN(nn.Module):
    def __init__(self, seq_len, pred_len):
        super().__init__()
        self.network = nn.Sequential(
            ChebyshevKANLayer(2 * seq_len + 2, 8),
            ChebyshevKANLayer(8, 8),
        )
        self.register_buffer('horizon_basis', chebyshev_basis(torch.linspace(-1, 1, pred_len), 8))

    def forward(self, context):
        coefficients = self.network(context)
        return coefficients @ self.horizon_basis.T
