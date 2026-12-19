"""History-conditioned coordinate potentials and differentiable 1D quadrature."""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
import torch
from torch import nn
from torch.nn import functional as F

class Conditioner(nn.Module):
    def __init__(self, length, horizon, channels, basis_count=11, hidden=48, cmax=1.5, dropout=0.2, center_basis=False):
        super().__init__()
        self.horizon, self.basis_count, self.cmax = horizon, basis_count, cmax
        self.center_basis = center_basis
        self.encode = nn.Linear(length, hidden)
        self.dropout = nn.Dropout(dropout)
        self.mix = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.mix.weight)
        self.mix.requires_grad_(False)
        self.project = nn.Linear(hidden, horizon * basis_count)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def encode_features(self, history):
        features = F.gelu(self.encode(history))
        # The zero/frozen mix module is retained for checkpoint shape compatibility.
        # Each channel is processed independently; no cross-channel forward path.
        if features.device.type == 'privateuseone' and self.training:
            # Match the CPU seeded dropout stream and support exact resume on DML.
            mask = self.dropout(torch.ones(features.shape, dtype=features.dtype))
            features = features * mask.to(features)
        else:
            features = self.dropout(features)
        return features

    def forward(self, history):
        features = self.encode_features(history)
        raw = self.project(features).unflatten(-1, (self.horizon, self.basis_count))
        if self.center_basis:
            raw = raw - raw.mean(-1, keepdim=True)
        c = self.cmax * raw.tanh()
        if self.center_basis:
            c = c - c.mean(-1, keepdim=True)
        return c


class LinearConditioner(nn.Module):
    """Direct linear conditioner Linear(length, horizon * basis_count, bias=False) -> cmax * tanh."""

    def __init__(self, length, horizon, basis_count=2, cmax=4.0, center_basis=False):
        super().__init__()
        self.horizon, self.basis_count, self.cmax = horizon, basis_count, float(cmax)
        self.center_basis = bool(center_basis)
        self.project = nn.Linear(length, horizon * basis_count, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, history):
        raw = self.project(history).unflatten(-1, (self.horizon, self.basis_count))
        if self.center_basis:
            raw = raw - raw.mean(-1, keepdim=True)
        c = self.cmax * raw.tanh()
        if self.center_basis:
            c = c - c.mean(-1, keepdim=True)
        return c


class LinearSkipConditioner(Conditioner):
    """Linear skip into c1 (no GELU/Dropout/bias) + small residual GELU MLP for (c1_res, c2, ...)."""

    def __init__(self, length, horizon, channels, basis_count=2, hidden=64, cmax=4.0,
                 dropout=0.1, center_basis=False):
        super().__init__(length, horizon, channels, basis_count=basis_count, hidden=hidden,
                         cmax=cmax, dropout=dropout, center_basis=center_basis)
        self.linear_skip = nn.Linear(length, horizon, bias=False)
        nn.init.zeros_(self.linear_skip.weight)

    def forward(self, history):
        features = self.encode_features(history)
        raw = self.project(features).unflatten(-1, (self.horizon, self.basis_count))
        skip_c1 = self.linear_skip(history).unsqueeze(-1)
        if self.basis_count == 1:
            raw = raw + skip_c1
        else:
            zeros_rest = skip_c1.new_zeros(*skip_c1.shape[:-1], self.basis_count - 1)
            raw = raw + torch.cat((skip_c1, zeros_rest), dim=-1)
        if self.center_basis:
            raw = raw - raw.mean(-1, keepdim=True)
        c = self.cmax * raw.tanh()
        if self.center_basis:
            c = c - c.mean(-1, keepdim=True)
        return c

class SplineExpectation(nn.Module):
    def __init__(self, radius=4., intervals=8, order=16, interior=False, core_quad=1.0, tail_tau=None,
                 basis_type='bspline', legendre_degree=2):
        super().__init__()
        if radius <= 0 or intervals < 2 or order < 2:
            raise ValueError('Invalid spline/quadrature configuration')
        if core_quad < 0 or (tail_tau is not None and tail_tau <= 0):
            raise ValueError('Invalid core_quad/tail_tau configuration')
        if basis_type not in ('bspline', 'legendre'):
            raise ValueError(f'Unsupported basis_type: {basis_type}')
        if basis_type == 'legendre' and legendre_degree < 1:
            raise ValueError('legendre_degree must be >= 1')
        self.radius, self.intervals, self.order = radius, intervals, order
        self.interior = interior
        self.core_quad, self.tail_tau = float(core_quad), tail_tau
        self.basis_type = basis_type
        self.legendre_degree = int(legendre_degree)
        edges = np.linspace(-radius, radius, intervals + 1)
        self.knots = np.r_[np.repeat(-radius, 3), edges, np.repeat(radius, 3)]
        x, w = leggauss(order)
        nodes = ((edges[:-1,None] + edges[1:,None])/2 + np.diff(edges)[:,None]*x/2).ravel()
        weights = (np.diff(edges)[:,None]*w/2).ravel()
        if basis_type == 'bspline':
            self.basis_count = intervals + 1 if interior else intervals + 3
            basis = BSpline(self.knots, np.eye(intervals + 3), 3)(nodes)
            if interior:
                basis = basis[:,1:-1]
        else:
            from numpy.polynomial.legendre import legval
            self.basis_count = self.legendre_degree
            t = nodes / radius
            basis = np.stack(
                [legval(t, [0.0] * deg + [1.0]) for deg in range(1, self.legendre_degree + 1)],
                axis=-1,
            )
        self.register_buffer('nodes', torch.tensor(nodes))
        self.register_buffer('quad_weights', torch.tensor(weights), persistent=False)
        self.register_buffer('basis', torch.tensor(basis.T.copy()))
        self.register_buffer('log_base', torch.tensor(np.log(weights) - 0.5 * self.core_quad * nodes**2))
        if tail_tau is None:
            if self.core_quad != 1.0:
                raise ValueError('tail_tau is required when core_quad != 1.0')
            tail_val = math.sqrt(2*math.pi)*math.erfc(radius/math.sqrt(2))
            log_tail_val = math.log(tail_val)
        else:
            log_tail_val = math.log(tail_tau * math.sqrt(2 * math.pi)) - 0.5 * self.core_quad * radius**2
            tail_val = math.exp(log_tail_val)
        self.register_buffer('tail', torch.tensor(tail_val, dtype=torch.float64 if interior else torch.get_default_dtype()))
        self.register_buffer('log_tail', torch.tensor(log_tail_val, dtype=torch.float64))
        self.register_buffer('endpoint_basis',torch.tensor([0.]*(intervals+2)+[1.]),persistent=False)
        self.register_buffer('basis_knots',torch.tensor(self.knots),persistent=False)
        for degree in range(1,4):
            count=len(self.knots)-degree-1
            left=self.knots[degree:degree+count]-self.knots[:count]
            right=self.knots[degree+1:degree+1+count]-self.knots[1:1+count]
            self.register_buffer('left_inverse_'+str(degree),torch.tensor(
                [1/float(v) if v else 0. for v in left],dtype=torch.float64),persistent=False)
            self.register_buffer('right_inverse_'+str(degree),torch.tensor(
                [1/float(v) if v else 0. for v in right],dtype=torch.float64),persistent=False)

    def evaluate_basis(self, residual):
        # Cox-de Boor: constant knot spans, only device tensor arithmetic at runtime.
        # No clipping of residual; all compact-support basis values vanish outside R.
        knots = self.basis_knots.to(residual)
        z = residual.unsqueeze(-1)
        values = ((z >= knots[:-1]) & (z < knots[1:])).to(residual.dtype)
        for degree in range(1,4):
            count = len(self.knots)-degree-1
            left_inv = getattr(self,'left_inverse_'+str(degree)).to(residual)
            right_inv = getattr(self,'right_inverse_'+str(degree)).to(residual)
            values = ((z-knots[:count])*left_inv*values[...,:count]
                    +(knots[degree+1:degree+1+count]-z)*right_inv*values[...,1:count+1])
        # At +R the full clamped basis has final basis value 1.
        if not self.interior:
            endpoint = (residual == self.radius).to(residual.dtype).unsqueeze(-1)
            last = self.endpoint_basis.to(residual)
            values = values + endpoint*last
        return values[...,1:-1] if self.interior else values

    def statistics(self, coefficients):
        # All constants are prepared on CPU; differentiable work stays on device.
        logw = self.log_base.to(coefficients) - coefficients @ self.basis.to(coefficients)
        log_tail = self.log_tail.to(coefficients)
        peak = torch.maximum(logw.amax(-1, keepdim=True), log_tail).detach()
        weights = (logw - peak).exp()
        denominator = weights.sum(-1) + (log_tail - peak.squeeze(-1)).exp()
        # No coefficient==0 shortcut: the head must receive its initial gradient.
        expectation = (weights * self.nodes.to(coefficients)).sum(-1) / denominator
        log_partition = peak.squeeze(-1) + denominator.log()
        return expectation, log_partition

    def forward(self, coefficients):
        return self.statistics(coefficients)[0]


class DirectTanhExpectation(nn.Module):
    """Direct bounded correction E[z] = tanh(raw_c1) without EBM quadrature."""

    def __init__(self, cmax=1.0):
        super().__init__()
        if cmax <= 0:
            raise ValueError('cmax must be positive')
        self.cmax = float(cmax)

    def forward(self, coefficients):
        val = coefficients[..., 0]
        return val if self.cmax == 1.0 else val / self.cmax


class ClosedFormShrinkageExpectation(nn.Module):
    """Closed-form Gaussian mean -(c1 / R) / max(kappa + 3 * c2 / R^2, min_denom)."""

    def __init__(self, radius=4.0, core_quad=0.5, min_denom=1e-2):
        super().__init__()
        if radius <= 0 or core_quad <= 0 or min_denom <= 0:
            raise ValueError('radius, core_quad, and min_denom must be positive')
        self.radius = float(radius)
        self.core_quad = float(core_quad)
        self.min_denom = float(min_denom)

    def forward(self, coefficients):
        c1 = coefficients[..., 0]
        c2 = coefficients[..., 1]
        denom = (self.core_quad + 3.0 * c2 / (self.radius ** 2)).clamp_min(self.min_denom)
        return -(c1 / self.radius) / denom


class EnergyCorrection(nn.Module):
    def __init__(self, channels, band_sizes, smin=1e-3, order=16, init_scales=None,
                 interior=False, core_quad=1.0, tail_tau=None, radius=4.0, intervals=8,
                 log_scale_max=8.0, basis_type='bspline', legendre_degree=2):
        super().__init__()
        self.band_sizes, self.smin, self.log_scale_max = tuple(band_sizes), smin, float(log_scale_max)
        self.log_scale = nn.Parameter(torch.full((channels, len(band_sizes)), math.log(0.1 - smin)))
        if init_scales is not None:
            self.set_scales(init_scales)
        self.expectation = SplineExpectation(
            radius=radius, intervals=intervals, order=order,
            interior=interior, core_quad=core_quad, tail_tau=tail_tau,
            basis_type=basis_type, legendre_degree=legendre_degree,
        )

    def scales(self):
        return self.smin + torch.exp(self.log_scale.clamp(max=self.log_scale_max))

    @torch.no_grad()
    def set_scales(self, init_scales):
        scales = torch.as_tensor(init_scales, dtype=torch.float64, device='cpu')
        if tuple(scales.shape) != tuple(self.log_scale.shape):
            raise ValueError(f'Expected init_scales shape {tuple(self.log_scale.shape)}, got {tuple(scales.shape)}')
        if not torch.isfinite(scales).all() or (scales <= self.smin).any():
            raise ValueError('init_scales must be finite and strictly greater than smin')
        log_val = torch.log(scales - self.smin).clamp(max=self.log_scale_max).to(dtype=self.log_scale.dtype)
        self.log_scale.copy_(log_val.to(self.log_scale.device))

    def forward(self, coefficients):
        scales = self.scales()
        expanded = torch.cat([scales[:,i:i+1].expand(-1,n) for i,n in enumerate(self.band_sizes)], -1)
        return expanded * self.expectation(coefficients), scales
