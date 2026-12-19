"""Two-Stream Architecture (Bước 1-3B): Unbounded TrendStream (a4) + KAEM EnergyStream (d4..d1)."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from layers_KAEM.active_bands import band_slices
from layers_KAEM.stage3_conditioner import (
    CoarseStream,
    PeriodicFoldingStream,
)


class PositiveMonotonicHorizonBias(nn.Module):
    """Monotonic horizon offset phi_mono(d) = softplus(raw_alpha) * [0, cumsum(softplus(theta))] with alpha >= 0 locked."""

    def __init__(self, steps, init_raw_alpha=-3.0):
        super().__init__()
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError('steps must be >= 1')
        self.theta = nn.Parameter(torch.zeros(max(self.steps - 1, 1)))
        self.raw_alpha = nn.Parameter(torch.full((1,), float(init_raw_alpha)))

    @property
    def alpha(self):
        return F.softplus(self.raw_alpha)

    def forward(self):
        if self.steps == 1:
            return self.alpha * 0.0
        inc = F.softplus(self.theta)
        cum = torch.cat((inc.new_zeros(1), torch.cumsum(inc, dim=0)), dim=0)
        return self.alpha * cum


class TrendStream(nn.Module):
    """Shared linear a4 predictor in RevIN units, optionally split into DC/shape."""

    def __init__(self, channels, in_dim=48, out_dim=6, lora_rank=0,
                 split_dc=False, dc_lora_rank=0):
        super().__init__()
        if lora_rank or dc_lora_rank:
            raise ValueError('Two-stream is channel-independent; C-LoRA ranks must be zero')
        self.split_dc = bool(split_dc)
        self.w_trend_shared = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.zeros_(self.w_trend_shared.weight)
        if self.split_dc:
            self.w_dc_shared = nn.Linear(in_dim, 1, bias=False)
            nn.init.zeros_(self.w_dc_shared.weight)
            self.bias_dc = nn.Parameter(torch.zeros(1, 1))
        else:
            self.w_dc_shared = None
            self.register_parameter('bias_dc', None)

    def forward_components(self, x_coarse):
        out = self.w_trend_shared(x_coarse)
        if self.split_dc:
            dc = self.w_dc_shared(x_coarse) + self.bias_dc
            shape = out - out.mean(dim=-1, keepdim=True)
            return dc + shape, dc, shape
        dc = out.mean(dim=-1, keepdim=True)
        return out, dc, out - dc

    def forward(self, x_coarse):
        return self.forward_components(x_coarse)[0]


class TwoStreamConditioner(nn.Module):
    """Steps 1, 2, 3A, 3B of the Two-Stream KAEM architecture."""

    def __init__(
        self,
        channels,
        in_band_sizes,
        out_band_sizes,
        *,
        tail_len=24,
        coarse_hidden=16,
        trend_lora_rank=0,
        trend_split_dc=False,
        trend_dc_lora_rank=0,
        day_lora_rank=0,
        dropout=0.1,
        cmax=4.0,
        period=24,
        use_a4_energy_res=False,
        use_a4_dc_energy_res=False,
        use_d3_coarse_res=True,
        use_d2_coarse_res=True,
        use_softs_coarse=False,
        init_band_scales=None,
        basis_count=2,
        coarse_include_d2_d1=False,
        linear_full_history=False,
    ):
        super().__init__()
        if len(in_band_sizes) != 5 or len(out_band_sizes) != 5:
            raise ValueError('TwoStreamConditioner expects 5 wavelet bands [a4, d4, d3, d2, d1]')
        if trend_lora_rank or trend_dc_lora_rank or day_lora_rank:
            raise ValueError('Two-stream is channel-independent; C-LoRA ranks must be zero')
        if init_band_scales is not None:
            raise ValueError('Two-stream no longer uses train-derived BandNorm scales')
        if basis_count not in (1, 2, 3, 4):
            raise ValueError(f'TwoStreamConditioner supports basis_count in (1, 2, 3, 4), got {basis_count}')
        self.channels = int(channels)
        self.in_band_sizes = tuple(int(s) for s in in_band_sizes)
        self.out_band_sizes = tuple(int(s) for s in out_band_sizes)
        self.in_slices = band_slices(self.in_band_sizes)
        self.out_slices = band_slices(self.out_band_sizes)
        self.tail_len = int(tail_len)
        self.coarse_hidden = int(coarse_hidden)
        self.trend_lora_rank = int(trend_lora_rank)
        self.trend_split_dc = bool(trend_split_dc)
        self.trend_dc_lora_rank = int(trend_dc_lora_rank)
        self.day_lora_rank = int(day_lora_rank)
        self.cmax = float(cmax)
        self.basis_count = int(basis_count)
        self.center_basis = False  # Hard lock: never center across Legendre degrees
        self.use_a4_energy_res = bool(use_a4_energy_res)
        self.use_a4_dc_energy_res = bool(use_a4_dc_energy_res)
        if self.use_a4_energy_res and self.use_a4_dc_energy_res:
            raise ValueError('Choose at most one of use_a4_energy_res or use_a4_dc_energy_res')
        self.use_d3_coarse_res = bool(use_d3_coarse_res)
        self.use_d2_coarse_res = bool(use_d2_coarse_res)
        self.use_softs_coarse = bool(use_softs_coarse)
        self.coarse_include_d2_d1 = bool(coarse_include_d2_d1)
        self.linear_full_history = bool(linear_full_history)

        # Energy stream horizon: 96 if use_a4_energy_res, 91 if use_a4_dc_energy_res, else 90 (d4..d1)
        if self.use_a4_energy_res:
            self.energy_band_sizes = self.out_band_sizes
        elif self.use_a4_dc_energy_res:
            self.energy_band_sizes = (1,) + self.out_band_sizes[1:]
        else:
            self.energy_band_sizes = self.out_band_sizes[1:]
        self.horizon = sum(self.energy_band_sizes)

        # CoarseStream with dynamic LayerNorm on [u_a4(6), u_d4(6), u_d3(12), tail(24)] -> 48 dims
        # (or including d2(24), d1(48) -> 120 dims when coarse_include_d2_d1=True)
        n_coarse_bands = 5 if self.coarse_include_d2_d1 else 3
        self.coarse_in_dim = sum(self.in_band_sizes[:n_coarse_bands]) + self.tail_len
        self.coarse_stream = CoarseStream(
            coarse_in_dim=self.coarse_in_dim,
            normalize_input=True,
            hidden=self.coarse_hidden,
            dropout=dropout,
            use_softs_coarse=self.use_softs_coarse,
        )

        # Bước 2: Luồng 1 — TrendStream (unbounded a4, optionally split a4_dc + a4_shape)
        self.trend_stream = TrendStream(
            channels=self.channels,
            in_dim=self.coarse_in_dim,
            out_dim=self.out_band_sizes[0],
            lora_rank=self.trend_lora_rank,
            split_dc=self.trend_split_dc,
            dc_lora_rank=self.trend_dc_lora_rank,
        )

        # Bước 3A: Luồng 2 — EnergyStream (d4 + PeriodicFolding d3, d2, d1 with d1 LoRA=0)
        self.w_d4_shared = nn.Linear(self.coarse_in_dim, self.out_band_sizes[1], bias=False)
        nn.init.zeros_(self.w_d4_shared.weight)
        if self.linear_full_history:
            # Preserve C0 RNG consumption: construct the original zero heads,
            # then resize only their zero weights without drawing new randoms.
            # CoarseStream and all auxiliary heads retain their original inputs.
            for projection in (self.trend_stream.w_trend_shared,
                               self.trend_stream.w_dc_shared, self.w_d4_shared):
                if projection is not None:
                    projection.in_features = sum(self.in_band_sizes)
                    projection.weight = nn.Parameter(projection.weight.new_zeros(
                        (projection.out_features, projection.in_features)))
        self.proj_d4 = nn.Linear(self.coarse_hidden, self.out_band_sizes[1])
        nn.init.zeros_(self.proj_d4.weight)
        nn.init.zeros_(self.proj_d4.bias)

        if self.use_a4_energy_res:
            self.proj_a4_res = nn.Linear(self.coarse_hidden, self.out_band_sizes[0])
            nn.init.zeros_(self.proj_a4_res.weight)
            nn.init.zeros_(self.proj_a4_res.bias)
        else:
            self.proj_a4_res = None

        if self.use_a4_dc_energy_res:
            self.proj_a4_dc_res = nn.Linear(self.coarse_hidden + 3, 1)
            nn.init.zeros_(self.proj_a4_dc_res.weight)
            nn.init.zeros_(self.proj_a4_dc_res.bias)
        else:
            self.proj_a4_dc_res = None

        # Patch d1: explicitly disable per-channel LoRA on d1 (day_lora_rank=0 for d1)
        self.periodic_stream = PeriodicFoldingStream(
            channels=self.channels,
            in_band_sizes=self.in_band_sizes,
            out_band_sizes=self.out_band_sizes,
            period=period,
            lora_rank=(self.day_lora_rank, self.day_lora_rank, 0),
            n_periodic_bands=3,
        )

        if self.use_d3_coarse_res:
            self.d3_coarse_res = nn.Linear(self.coarse_hidden, self.out_band_sizes[2])
            nn.init.zeros_(self.d3_coarse_res.weight)
            nn.init.zeros_(self.d3_coarse_res.bias)
        else:
            self.d3_coarse_res = None

        # Patch d2: light residual from h_coarse to mitigate DWT boundary artifacts
        if self.use_d2_coarse_res:
            self.d2_coarse_res = nn.Linear(self.coarse_hidden, self.out_band_sizes[3])
            nn.init.zeros_(self.d2_coarse_res.weight)
            nn.init.zeros_(self.d2_coarse_res.bias)
        else:
            self.d2_coarse_res = None

        # Bước 3B: c2+ heads (c2 with strictly non-negative PositiveMonotonicHorizonBias; optional c3, c4)
        if self.use_a4_energy_res:
            c2_coarse_out_dim = self.out_band_sizes[0] + self.out_band_sizes[1]
        elif self.use_a4_dc_energy_res:
            c2_coarse_out_dim = 1 + self.out_band_sizes[1]
        else:
            c2_coarse_out_dim = self.out_band_sizes[1]
        if self.basis_count >= 2:
            self.c2_coarse_in = nn.Linear(self.coarse_hidden + 3, 8)
            self.c2_coarse_out = nn.Linear(8, c2_coarse_out_dim)
            nn.init.zeros_(self.c2_coarse_out.weight)
            nn.init.zeros_(self.c2_coarse_out.bias)
            self.phi_mono_coarse = PositiveMonotonicHorizonBias(self.out_band_sizes[1])

            self.c2_periodic_in = nn.Linear(2, 8)
            self.c2_periodic_out = nn.Linear(8, 1)
            nn.init.zeros_(self.c2_periodic_out.weight)
            nn.init.zeros_(self.c2_periodic_out.bias)
            self.phi_mono_periodic = PositiveMonotonicHorizonBias(self.periodic_stream.n_out_days)
        if self.basis_count >= 3:
            # P3 (odd skewness): periodic branch also reads tanh(f_b) so skew direction can flip with signal sign.
            self.c3_coarse_in = nn.Linear(self.coarse_hidden + 3, 8)
            self.c3_coarse_out = nn.Linear(8, c2_coarse_out_dim)
            nn.init.zeros_(self.c3_coarse_out.weight)
            nn.init.zeros_(self.c3_coarse_out.bias)
            self.c3_periodic_in = nn.Linear(3, 8)
            self.c3_periodic_out = nn.Linear(8, 1)
            nn.init.zeros_(self.c3_periodic_out.weight)
            nn.init.zeros_(self.c3_periodic_out.bias)
        if self.basis_count >= 4:
            # P4 (even heavy-tail / bimodality): symmetric wrt sign, reads same features as c2 without monotonic bias.
            self.c4_coarse_in = nn.Linear(self.coarse_hidden + 3, 8)
            self.c4_coarse_out = nn.Linear(8, c2_coarse_out_dim)
            nn.init.zeros_(self.c4_coarse_out.weight)
            nn.init.zeros_(self.c4_coarse_out.bias)
            self.c4_periodic_in = nn.Linear(2, 8)
            self.c4_periodic_out = nn.Linear(8, 1)
            nn.init.zeros_(self.c4_periodic_out.weight)
            nn.init.zeros_(self.c4_periodic_out.bias)

    def bound_raw(self, raw):
        return self.cmax * raw.tanh()

    def forward_parts(self, history, normalized):
        u_tilde = history  # Original RevIN units; no per-channel BandNorm.

        # Bước 1: Coarse slice [u_a4(6), u_d4(6), u_d3(12), tail(24)] -> 48 dims
        # (or [u_a4, u_d4, u_d3, u_d2, u_d1, tail] -> 120 dims when coarse_include_d2_d1=True)
        u_a4 = u_tilde[..., self.in_slices[0]]
        u_d4 = u_tilde[..., self.in_slices[1]]
        u_d3 = u_tilde[..., self.in_slices[2]]
        tail = normalized[..., -self.tail_len:]
        if self.coarse_include_d2_d1:
            u_d2 = u_tilde[..., self.in_slices[3]]
            u_d1 = u_tilde[..., self.in_slices[4]]
            x_coarse = torch.cat((u_a4, u_d4, u_d3, u_d2, u_d1, tail), dim=-1)
        else:
            x_coarse = torch.cat((u_a4, u_d4, u_d3, tail), dim=-1)
        h_coarse = self.coarse_stream(x_coarse)
        x_linear = history if self.linear_full_history else x_coarse

        # Bước 2: Luồng 1 (Unbounded TrendStream for a4)
        u_a4_trend, u_a4_dc, u_a4_shape = self.trend_stream.forward_components(x_linear)

        # Bước 3A: Luồng 2 c1 (d4 + periodic d3, d2, d1 + optional a4 energy res)
        raw_c1_d4 = self.w_d4_shared(x_linear) + self.proj_d4(h_coarse)
        u_periodic = [u_tilde[..., self.in_slices[i]] for i in (2, 3, 4)]
        f_list, s_list = self.periodic_stream(u_periodic)
        if self.d3_coarse_res is not None:
            f_list[0] = f_list[0] + self.d3_coarse_res(h_coarse)
        if self.d2_coarse_res is not None:
            f_list[1] = f_list[1] + self.d2_coarse_res(h_coarse)
        raw_c1_periodic = torch.cat(f_list, dim=-1)

        energies = torch.cat([b.square().mean(dim=-1, keepdim=True)
                              for b in (u_a4, u_d4, u_d3)], dim=-1)
        energy_ratios = energies / (energies.sum(dim=-1, keepdim=True) + 1e-6)
        c2_coarse_feat = torch.cat((h_coarse, energy_ratios), dim=-1)
        # Normalize only c2 statistics; F_b above consumes original bands.
        s_list = [s / (s.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()
                  for s in s_list]

        if self.use_a4_energy_res:
            raw_c1_a4 = self.proj_a4_res(h_coarse)
            raw_c1 = torch.cat((raw_c1_a4, raw_c1_d4, raw_c1_periodic), dim=-1)
        elif self.use_a4_dc_energy_res:
            raw_c1_a4_dc = self.proj_a4_dc_res(c2_coarse_feat)
            raw_c1 = torch.cat((raw_c1_a4_dc, raw_c1_d4, raw_c1_periodic), dim=-1)
        else:
            raw_c1 = torch.cat((raw_c1_d4, raw_c1_periodic), dim=-1)

        # Bước 3B: Luồng 2 c2..cM (coarse + periodic)
        raw_terms = [raw_c1]
        raw_c2 = None
        phi_coarse = None
        phi_periodic = None
        if self.basis_count >= 2:
            raw_c2_coarse = self.c2_coarse_out(F.gelu(self.c2_coarse_in(c2_coarse_feat)))
            phi_coarse = self.phi_mono_coarse()  # [6]
            if self.use_a4_energy_res:
                phi_c_exp = torch.cat((phi_coarse, phi_coarse), dim=0).view(1, 1, -1)
            elif self.use_a4_dc_energy_res:
                phi_c_exp = torch.cat((phi_coarse.new_zeros(1), phi_coarse), dim=0).view(1, 1, -1)
            else:
                phi_c_exp = phi_coarse.view(1, 1, -1)
            raw_c2_coarse = raw_c2_coarse + phi_c_exp

            phi_periodic = self.phi_mono_periodic()  # [4]
            c2_p_list = []
            for idx, s_b in enumerate(s_list):
                c2_b = self.c2_periodic_out(F.gelu(self.c2_periodic_in(s_b))).squeeze(-1)
                p_dim = self.periodic_stream.phase_dims[idx]
                phi_b = phi_periodic.unsqueeze(-1).expand(-1, p_dim).reshape(1, 1, -1)
                c2_p_list.append(c2_b + phi_b)
            raw_c2_periodic = torch.cat(c2_p_list, dim=-1)
            raw_c2 = torch.cat((raw_c2_coarse, raw_c2_periodic), dim=-1)
            raw_terms.append(raw_c2)

        if self.basis_count >= 3:
            raw_c3_coarse = self.c3_coarse_out(F.gelu(self.c3_coarse_in(c2_coarse_feat)))
            c3_p_list = [
                self.c3_periodic_out(F.gelu(self.c3_periodic_in(
                    torch.cat((torch.tanh(f_b).unsqueeze(-1), s_b), dim=-1)
                ))).squeeze(-1)
                for f_b, s_b in zip(f_list, s_list)
            ]
            raw_c3 = torch.cat((raw_c3_coarse, torch.cat(c3_p_list, dim=-1)), dim=-1)
            raw_terms.append(raw_c3)

        if self.basis_count >= 4:
            raw_c4_coarse = self.c4_coarse_out(F.gelu(self.c4_coarse_in(c2_coarse_feat)))
            c4_p_list = [
                self.c4_periodic_out(F.gelu(self.c4_periodic_in(s_b))).squeeze(-1)
                for s_b in s_list
            ]
            raw_c4 = torch.cat((raw_c4_coarse, torch.cat(c4_p_list, dim=-1)), dim=-1)
            raw_terms.append(raw_c4)

        raw = torch.stack(raw_terms, dim=-1)
        coefficients = self.bound_raw(raw)
        return dict(
            u_tilde=u_tilde,
            x_coarse=x_coarse,
            h_coarse=h_coarse,
            u_a4_trend=u_a4_trend,
            u_a4_dc=u_a4_dc,
            u_a4_shape=u_a4_shape,
            f_periodic=f_list,
            stats_periodic=s_list,
            energy_ratios=energy_ratios,
            c2_coarse_feat=c2_coarse_feat,
            raw_c1=raw_c1,
            raw_c2=raw_c2,
            raw=raw,
            coefficients=coefficients,
            phi_mono_coarse=phi_coarse,
            phi_mono_periodic=phi_periodic,
        )

    def forward(self, history, normalized):
        parts = self.forward_parts(history, normalized)
        return parts['u_a4_trend'], parts['coefficients']
