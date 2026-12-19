"""Spline/Legendre corrections on leading coarse bands; exact zero elsewhere."""
import torch
from torch import nn
from torch.nn import functional as F
from layers_KAEM.energy import EnergyCorrection


def band_slices(band_sizes):
    """Return canonical slice metadata for each wavelet band in order."""
    slices, offset = [], 0
    for size in band_sizes:
        slices.append(slice(offset, offset + size))
        offset += size
    return tuple(slices)


class BandIsolatedConditioner(nn.Module):
    """Per-band isolated MLP branches reading only their canonical band slices."""

    def __init__(self, band_sizes, active_bands=3, basis_count=9, hidden=32,
                 cmax=4.0, dropout=0.05, center_basis=True, a4_include_d4=False):
        super().__init__()
        if not 1 <= active_bands <= len(band_sizes):
            raise ValueError('Invalid number of active bands')
        self.band_sizes = tuple(band_sizes)
        self.all_band_slices = band_slices(self.band_sizes)
        self.active_bands = active_bands
        self.basis_count = basis_count
        self.cmax = float(cmax)
        self.center_basis = bool(center_basis)
        self.a4_include_d4 = bool(a4_include_d4)
        self.horizon = sum(self.band_sizes[:active_bands])

        in_slices, out_slices = [], []
        self.encodes = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.projects = nn.ModuleList()
        for b in range(active_bands):
            out_sl = self.all_band_slices[b]
            if b == 0 and a4_include_d4 and len(self.band_sizes) >= 2:
                in_sl = slice(self.all_band_slices[0].start, self.all_band_slices[1].stop)
            else:
                in_sl = out_sl
            in_dim = in_sl.stop - in_sl.start
            out_dim = out_sl.stop - out_sl.start
            in_slices.append(in_sl)
            out_slices.append(out_sl)
            self.encodes.append(nn.Linear(in_dim, hidden))
            self.dropouts.append(nn.Dropout(dropout))
            proj = nn.Linear(hidden, out_dim * basis_count)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.projects.append(proj)
        self.input_slices = tuple(in_slices)
        self.output_slices = tuple(out_slices)

    def bound_raw(self, raw):
        if self.center_basis:
            raw = raw - raw.mean(-1, keepdim=True)
        c = self.cmax * raw.tanh()
        if self.center_basis:
            c = c - c.mean(-1, keepdim=True)
        return c

    def forward(self, history):
        outputs = []
        for b in range(self.active_bands):
            h = F.gelu(self.encodes[b](history[..., self.input_slices[b]]))
            drop = self.dropouts[b]
            if h.device.type == 'privateuseone' and self.training and drop.p > 0.0:
                mask = drop(torch.ones(h.shape, dtype=h.dtype))
                h = h * mask.to(h)
            else:
                h = drop(h)
            out_dim = self.output_slices[b].stop - self.output_slices[b].start
            raw = self.projects[b](h).unflatten(-1, (out_dim, self.basis_count))
            outputs.append(self.bound_raw(raw))
        return torch.cat(outputs, dim=-2)


class ActiveBandEnergy(EnergyCorrection):
    def __init__(self, channels, band_sizes, active_bands=3, order=16, smin=1e-3, init_scales=None,
                 interior=False, core_quad=1.0, tail_tau=None, radius=4.0, intervals=8,
                 basis_type='bspline', legendre_degree=2):
        if not 1 <= active_bands <= len(band_sizes):
            raise ValueError('Invalid number of active bands')
        super().__init__(
            channels, band_sizes[:active_bands], smin=smin, order=order, init_scales=init_scales,
            interior=interior, core_quad=core_quad, tail_tau=tail_tau, radius=radius, intervals=intervals,
            basis_type=basis_type, legendre_degree=legendre_degree,
        )
        self.full_horizon = sum(band_sizes)
        self.band_slices = band_slices(band_sizes)

    def forward(self, coefficients):
        active, scales = super().forward(coefficients)
        remaining = self.full_horizon - active.shape[-1]
        if remaining == 0:
            return active, scales
        inactive = active.new_zeros(*active.shape[:-1], remaining)
        return torch.cat((active, inactive), dim=-1), scales


@torch.no_grad()
def compute_init_scales(
    train_batches, wavelet, normalization, active_bands=3, radius=4.0, smin=1e-3, alpha=1.5
):
    """Compute per-(channel, active_band) initial scales via IQR (Q25-Q75) from train batches only."""
    matrix_cpu = wavelet.matrix.detach().cpu().double()
    collected = [[] for _ in range(active_bands)]
    for x, y in train_batches:
        x_t = x.detach().cpu().double().transpose(1, 2)
        y_t = y.detach().cpu().double().transpose(1, 2)
        _, stats = normalization(x_t)
        u = normalization.normalize(y_t, stats) @ matrix_cpu.T
        for idx, band in enumerate(u.split(wavelet.band_sizes, dim=-1)[:active_bands]):
            collected[idx].append(band)
    floor = smin + 1e-3
    scales = []
    for idx in range(active_bands):
        values = torch.cat(collected[idx], dim=0).transpose(0, 1).reshape(collected[idx][0].shape[1], -1)
        q25 = torch.quantile(values, 0.25, dim=-1)
        q75 = torch.quantile(values, 0.75, dim=-1)
        sigma_hat = (q75 - q25) / 1.349
        scales.append((alpha * sigma_hat).clamp_min(floor))
    return torch.stack(scales, dim=-1)


class SharedBandEnergy(nn.Module):
    """Channel-independent energy amplitudes, initialized without training data."""

    def __init__(self, band_sizes, residual_a4=False, energy_head='ebm', residual_init_scale=0.1, **expectation_kwargs):
        super().__init__()
        from layers_KAEM.energy import (
            ClosedFormShrinkageExpectation,
            DirectTanhExpectation,
            SplineExpectation,
        )
        if energy_head not in ('ebm', 'direct_tanh', 'closed_form_shrinkage'):
            raise ValueError(f'Unsupported energy_head: {energy_head}')
        self.band_sizes = tuple(band_sizes)
        self.energy_head = energy_head
        initial = torch.ones(1, 1, len(self.band_sizes))
        if not (float(residual_init_scale) > 0 and float(residual_init_scale) < float('inf')):
            raise ValueError('residual_init_scale must be finite and positive')
        if residual_a4:
            initial[..., 0] = float(residual_init_scale)
        self.log_scale = nn.Parameter(initial.log())
        if energy_head == 'ebm':
            self.expectation = SplineExpectation(**expectation_kwargs)
        elif energy_head == 'direct_tanh':
            self.expectation = DirectTanhExpectation(cmax=1.0)
        else:
            self.expectation = ClosedFormShrinkageExpectation(
                radius=expectation_kwargs.get('radius', 4.0),
                core_quad=expectation_kwargs.get('core_quad', 0.5),
            )

    @property
    def band_scale(self):
        return self.log_scale.clamp(max=8.0).exp()

    def forward(self, coefficients):
        expanded = torch.cat([self.band_scale[..., i:i+1].expand(1, 1, n)
                              for i, n in enumerate(self.band_sizes)], dim=-1)
        return expanded * self.expectation(coefficients), self.band_scale
