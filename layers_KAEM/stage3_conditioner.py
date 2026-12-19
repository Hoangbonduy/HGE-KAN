"""Stage 3 (3A + 3B) multi-scale Legendre potential conditioner for baseline-free KAEM."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from layers_KAEM.active_bands import band_slices


def _dml_safe_dropout(x, drop_module, training):
    """Apply dropout with CPU-generated mask on DirectML (privateuseone) for determinism."""
    if x.device.type == 'privateuseone' and training and drop_module.p > 0.0:
        mask = drop_module(torch.ones(x.shape, dtype=x.dtype))
        return x * mask.to(x)
    return drop_module(x)


@torch.no_grad()
def compute_band_norm_scales(
    train_batches, history_wavelet, normalization, min_scale=2e-3
):
    """Compute per-(channel, band) BandNorm scales via train-only IQR (no Val/Test leakage)."""
    matrix_cpu = history_wavelet.matrix.detach().cpu().double()
    n_bands = len(history_wavelet.band_sizes)
    collected = [[] for _ in range(n_bands)]
    for batch in train_batches:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        x_t = x.detach().cpu().double().transpose(1, 2)
        norm_x, _ = normalization(x_t)
        u_hist = norm_x @ matrix_cpu.T
        for idx, band in enumerate(u_hist.split(history_wavelet.band_sizes, dim=-1)):
            collected[idx].append(band)
    floor = max(float(min_scale), 1e-3 + 1e-4)
    scales = []
    for idx in range(n_bands):
        values = torch.cat(collected[idx], dim=0).transpose(0, 1).reshape(collected[idx][0].shape[1], -1)
        q25 = torch.quantile(values, 0.25, dim=-1)
        q75 = torch.quantile(values, 0.75, dim=-1)
        sigma_iqr = (q75 - q25) / 1.349
        sigma_std = values.std(dim=-1)
        sigma_hat = torch.maximum(sigma_iqr, sigma_std)
        scales.append(sigma_hat.clamp_min(floor))
    return torch.stack(scales, dim=-1)


class BandNorm(nn.Module):
    """Step 3A.1: Train-IQR per-(channel, band) normalization buffer (Fredformer-style)."""

    def __init__(self, channels, band_sizes, init_band_scales=None, min_scale=2e-3):
        super().__init__()
        self.channels = int(channels)
        self.band_sizes = tuple(int(s) for s in band_sizes)
        self.min_scale = float(min_scale)
        self.register_buffer(
            'band_norm_scales',
            torch.ones(self.channels, len(self.band_sizes), dtype=torch.float32),
        )
        if init_band_scales is not None:
            self.set_scales(init_band_scales)

    @torch.no_grad()
    def set_scales(self, scales):
        t = torch.as_tensor(scales, dtype=torch.float64, device='cpu')
        expected = (self.channels, len(self.band_sizes))
        if tuple(t.shape) != expected:
            raise ValueError(f'Expected band_norm_scales shape {expected}, got {tuple(t.shape)}')
        if not torch.isfinite(t).all() or (t <= 1e-3).any():
            raise ValueError('band_norm_scales must be finite and strictly > 1e-3')
        self.band_norm_scales.copy_(t.to(dtype=self.band_norm_scales.dtype, device=self.band_norm_scales.device))

    def forward(self, history):
        scales = self.band_norm_scales.to(history)
        expanded = torch.cat(
            [scales[:, i : i + 1].expand(-1, n) for i, n in enumerate(self.band_sizes)],
            dim=-1,
        )
        return history / expanded


class SOFTSCore(nn.Module):
    """Zero-initialized SOFTS channel-mixing core applied only to H_coarse."""

    def __init__(self, dim=16, core_dim=8):
        super().__init__()
        self.in_proj = nn.Linear(dim, core_dim)
        self.out_proj = nn.Linear(core_dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h):
        # h: [B, C, D]
        core = F.gelu(self.in_proj(h))
        weights = torch.softmax(core, dim=1)
        agg = (weights * core).sum(dim=1, keepdim=True)
        return h + self.out_proj(agg)


class DynamicLayerNorm(nn.LayerNorm):
    """LayerNorm with primitive DirectML arithmetic, including frozen-affine backward.

    DirectML native_layer_norm_backward can suspend the GPU when affine weights
    are frozen during warmup but the input still requires gradients via RevIN.
    """

    def forward(self, x):
        if x.device.type != 'privateuseone':
            return super().forward(x)
        centered = x - x.mean(dim=-1, keepdim=True)
        out = centered / (centered.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        if self.elementwise_affine:
            out = out * self.weight + self.bias
        return out


class CoarseStream(nn.Module):
    """Step 3A.2: Coarse & boundary-anchor stream reading [u_a4, u_d4, u_d3, tail(16)]."""

    def __init__(self, coarse_in_dim=40, hidden=16, dropout=0.1, use_softs_coarse=False, softs_core_dim=8, normalize_input=False):
        super().__init__()
        self.input_norm = DynamicLayerNorm(coarse_in_dim) if normalize_input else nn.Identity()
        self.encode = nn.Linear(coarse_in_dim, hidden)
        self.dropout = nn.Dropout(dropout)
        self.use_softs_coarse = bool(use_softs_coarse)
        self.softs = SOFTSCore(dim=hidden, core_dim=softs_core_dim) if self.use_softs_coarse else None

    def forward(self, x_coarse):
        h = F.gelu(self.encode(self.input_norm(x_coarse)))
        h = _dml_safe_dropout(h, self.dropout, self.training)
        if self.softs is not None:
            h = self.softs(h)
        return h


class PeriodicBandFolder(nn.Module):
    """Single-band 2D daily folding: Cross-Day (shared + C-LoRA) + residual circular Intra-Day Conv1d."""

    def __init__(self, channels, n_in_days, n_out_days, phase_dim, lora_rank=1):
        super().__init__()
        self.channels = int(channels)
        self.n_in_days = int(n_in_days)
        self.n_out_days = int(n_out_days)
        self.phase_dim = int(phase_dim)
        self.lora_rank = int(lora_rank)

        # Shared cross-day map W_day: [N_out, N_in], zero-initialized
        self.w_day = nn.Parameter(torch.zeros(self.n_out_days, self.n_in_days))
        # Lightweight per-channel C-LoRA: A_day (non-zero init) @ B_day (zero init); omitted if lora_rank == 0
        if self.lora_rank > 0:
            self.a_day = nn.Parameter(torch.empty(self.channels, self.n_out_days, self.lora_rank))
            nn.init.normal_(self.a_day, std=1.0 / math.sqrt(max(self.n_in_days, 1)))
            self.b_day = nn.Parameter(torch.zeros(self.channels, self.lora_rank, self.n_in_days))
        else:
            self.register_parameter('a_day', None)
            self.register_parameter('b_day', None)

        # Residual circular Intra-Day Conv1d(1, 1, kernel_size=3), zero-initialized
        self.intra_conv = nn.Conv1d(1, 1, kernel_size=3, padding=0, bias=False)
        nn.init.zeros_(self.intra_conv.weight)

    def forward(self, u_band):
        # u_band: [B, C, N_in * P_b]
        B, C, _ = u_band.shape
        u_2d = u_band.reshape(B, C, self.n_in_days, self.phase_dim)

        # Phase-Consistency Stats along day axis (dim=2)
        mean_day = u_2d.mean(dim=2, keepdim=True)
        mu = mean_day.abs()
        var_day = (u_2d - mean_day).square().mean(dim=2, keepdim=True)
        sigma = torch.sqrt(var_day + 1e-6)
        mu_out = mu.expand(B, C, self.n_out_days, self.phase_dim).reshape(B, C, -1)
        sigma_out = sigma.expand(B, C, self.n_out_days, self.phase_dim).reshape(B, C, -1)
        stats_b = torch.stack((mu_out, sigma_out), dim=-1)  # [B, C, N_out*P_b, 2]

        # Cross-Day projection: W_day (+ A_day @ B_day if lora_rank > 0)
        if self.lora_rank > 0:
            delta_w = torch.matmul(self.a_day, self.b_day)  # [C, N_out, N_in]
            w_eff = self.w_day.unsqueeze(0) + delta_w       # [C, N_out, N_in]
            y_2d = torch.einsum('coi,bcip->bcop', w_eff, u_2d)  # [B, C, N_out, P_b]
        else:
            y_2d = torch.einsum('oi,bcip->bcop', self.w_day, u_2d)

        # Residual circular Intra-Day Conv1d along phase axis P_b
        flat = y_2d.reshape(B * C * self.n_out_days, 1, self.phase_dim)
        padded = torch.cat((flat[..., -1:], flat, flat[..., :1]), dim=-1)
        conv_out = self.intra_conv(padded).reshape(B, C, self.n_out_days, self.phase_dim)
        f_b = (y_2d + conv_out).reshape(B, C, self.n_out_days * self.phase_dim)
        return f_b, stats_b


class MonotonicHorizonBias(nn.Module):
    """Monotonic horizon offset phi_mono(d) = alpha * (cumsum(softplus(theta)) - softplus(theta_0)), zero at init."""

    def __init__(self, steps):
        super().__init__()
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError('steps must be >= 1')
        self.theta = nn.Parameter(torch.zeros(max(self.steps - 1, 1)))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self):
        if self.steps == 1:
            return self.alpha * 0.0
        inc = F.softplus(self.theta)
        cum = torch.cat((inc.new_zeros(1), torch.cumsum(inc, dim=0)), dim=0)
        return self.alpha * cum


class PeriodicFoldingStream(nn.Module):
    """Step 3A.3: Multi-resolution 24h periodic folding for d3, d2, d1."""

    def __init__(self, channels, in_band_sizes, out_band_sizes, period=24, lora_rank=1, n_periodic_bands=3):
        super().__init__()
        self.period = int(period)
        in_len = sum(in_band_sizes)
        out_len = sum(out_band_sizes)
        if in_len % self.period != 0 or out_len % self.period != 0:
            raise ValueError(f'Length ({in_len}) and horizon ({out_len}) must be divisible by period={self.period}')
        self.n_in_days = in_len // self.period
        self.n_out_days = out_len // self.period
        if isinstance(lora_rank, int):
            ranks = (lora_rank,) * int(n_periodic_bands)
        else:
            ranks = tuple(int(r) for r in lora_rank)
            if len(ranks) < int(n_periodic_bands):
                raise ValueError(f'lora_rank sequence too short: {ranks}')
        self.folders = nn.ModuleList()
        self.phase_dims = []
        for slot, b_idx in enumerate(range(2, 2 + int(n_periodic_bands))):
            if b_idx >= len(in_band_sizes):
                break
            p_in = in_band_sizes[b_idx] // self.n_in_days
            p_out = out_band_sizes[b_idx] // self.n_out_days
            if p_in != p_out or in_band_sizes[b_idx] % self.n_in_days != 0:
                raise ValueError(f'Band {b_idx} size mismatch for 24h folding: in={in_band_sizes[b_idx]}, out={out_band_sizes[b_idx]}')
            self.phase_dims.append(p_in)
            self.folders.append(
                PeriodicBandFolder(channels, self.n_in_days, self.n_out_days, p_in, lora_rank=ranks[slot])
            )

    def forward(self, u_periodic_bands):
        f_list, s_list = [], []
        for folder, u_b in zip(self.folders, u_periodic_bands):
            f_b, s_b = folder(u_b)
            f_list.append(f_b)
            s_list.append(s_b)
        return f_list, s_list


class Stage3Conditioner(nn.Module):
    """Full Stage 3 (3A + 3B) Conditioner for Legendre (c1, c2) potential parameters."""

    def __init__(
        self,
        channels,
        in_band_sizes,
        out_band_sizes,
        *,
        active_bands=5,
        tail_len=16,
        coarse_hidden=16,
        coarse_lora_rank=2,
        day_lora_rank=1,
        dropout=0.1,
        cmax=4.0,
        period=24,
        use_folding=True,
        use_c2=True,
        use_softs_coarse=False,
        use_d3_coarse_res=True,
        init_band_scales=None,
    ):
        super().__init__()
        if active_bands < 2 or active_bands > len(out_band_sizes):
            raise ValueError(f'Stage3Conditioner requires 2 <= active_bands <= {len(out_band_sizes)}')
        self.channels = int(channels)
        self.in_band_sizes = tuple(int(s) for s in in_band_sizes)
        self.out_band_sizes = tuple(int(s) for s in out_band_sizes)
        self.in_slices = band_slices(self.in_band_sizes)
        self.out_slices = band_slices(self.out_band_sizes)
        self.active_bands = int(active_bands)
        self.horizon = sum(self.out_band_sizes[:self.active_bands])
        self.tail_len = int(tail_len)
        self.coarse_hidden = int(coarse_hidden)
        self.coarse_lora_rank = int(coarse_lora_rank)
        self.day_lora_rank = int(day_lora_rank)
        self.cmax = float(cmax)
        self.basis_count = 2
        self.center_basis = False  # Hard lock: NEVER center across Legendre degrees (c1, c2)

        self.use_folding = bool(use_folding) and (self.active_bands > 2)
        self.use_c2 = bool(use_c2)
        self.use_softs_coarse = bool(use_softs_coarse)
        self.use_d3_coarse_res = bool(use_d3_coarse_res) and self.use_folding

        # Step 3A.1: BandNorm
        self.band_norm = BandNorm(channels, self.in_band_sizes, init_band_scales=init_band_scales)

        # Step 3A.2: CoarseStream reading [u_a4, u_d4, u_d3, tail(16)] -> 40 dims (for L=96)
        coarse_in_bands = sum(self.in_band_sizes[: min(3, len(self.in_band_sizes))])
        self.coarse_in_dim = coarse_in_bands + self.tail_len
        self.coarse_out_dim = self.out_band_sizes[0] + self.out_band_sizes[1]
        self.coarse_stream = CoarseStream(
            coarse_in_dim=self.coarse_in_dim,
            hidden=self.coarse_hidden,
            dropout=dropout,
            use_softs_coarse=self.use_softs_coarse,
        )

        # Step 3B.1 (coarse c1): W_shared + C-LoRA (A_k @ B_k) + proj_coarse(H_coarse)
        self.w_shared = nn.Linear(self.coarse_in_dim, self.coarse_out_dim, bias=False)
        nn.init.zeros_(self.w_shared.weight)
        self.a_k = nn.Parameter(torch.empty(self.channels, self.coarse_out_dim, self.coarse_lora_rank))
        nn.init.normal_(self.a_k, std=1.0 / math.sqrt(self.coarse_in_dim))
        self.b_k = nn.Parameter(torch.zeros(self.channels, self.coarse_lora_rank, self.coarse_in_dim))
        self.proj_coarse = nn.Linear(self.coarse_hidden, self.coarse_out_dim)
        nn.init.zeros_(self.proj_coarse.weight)
        nn.init.zeros_(self.proj_coarse.bias)

        # Step 3A.3: PeriodicFoldingStream (for d3, d2, d1)
        if self.use_folding:
            self.periodic_stream = PeriodicFoldingStream(
                channels=self.channels,
                in_band_sizes=self.in_band_sizes,
                out_band_sizes=self.out_band_sizes,
                period=period,
                lora_rank=self.day_lora_rank,
                n_periodic_bands=self.active_bands - 2,
            )
            if self.use_d3_coarse_res:
                self.d3_coarse_res = nn.Linear(self.coarse_hidden, self.out_band_sizes[2])
                nn.init.zeros_(self.d3_coarse_res.weight)
                nn.init.zeros_(self.d3_coarse_res.bias)
            else:
                self.d3_coarse_res = None
        else:
            self.periodic_stream = None
            self.d3_coarse_res = None

        # Step 3B.2: c2 heads (Coarse + Phase-Consistency Potential)
        if self.use_c2:
            n_coarse_energy = min(3, len(self.in_band_sizes))
            self.c2_coarse_in = nn.Linear(self.coarse_hidden + n_coarse_energy, 8)
            self.c2_coarse_out = nn.Linear(8, self.coarse_out_dim)
            nn.init.zeros_(self.c2_coarse_out.weight)
            nn.init.zeros_(self.c2_coarse_out.bias)
            self.phi_mono_coarse = MonotonicHorizonBias(self.out_band_sizes[0])

            if self.use_folding:
                self.c2_periodic_in = nn.Linear(2, 8)
                self.c2_periodic_out = nn.Linear(8, 1)
                nn.init.zeros_(self.c2_periodic_out.weight)
                nn.init.zeros_(self.c2_periodic_out.bias)
                self.phi_mono_periodic = MonotonicHorizonBias(self.periodic_stream.n_out_days)
            else:
                self.c2_periodic_in = None
                self.c2_periodic_out = None
                self.phi_mono_periodic = None
        else:
            self.c2_coarse_in = None
            self.c2_coarse_out = None
            self.phi_mono_coarse = None
            self.c2_periodic_in = None
            self.c2_periodic_out = None
            self.phi_mono_periodic = None

    @property
    def band_norm_scales(self):
        return self.band_norm.band_norm_scales

    @torch.no_grad()
    def set_band_norm_scales(self, scales):
        self.band_norm.set_scales(scales)

    def bound_raw(self, raw):
        return self.cmax * raw.tanh()

    def forward_parts(self, history, normalized):
        """Run 3A + 3B and return intermediate tensors for diagnostics and unit tests."""
        B, C, _ = history.shape
        u_tilde = self.band_norm(history)

        # Slice canonical bands (a4, d4, d3, d2, d1)
        u_a4 = u_tilde[..., self.in_slices[0]]
        u_d4 = u_tilde[..., self.in_slices[1]]
        u_d3 = u_tilde[..., self.in_slices[2]]
        tail = normalized[..., -self.tail_len:]

        # Step 3A.2: Strictly isolated from d2, d1
        x_coarse = torch.cat((u_a4, u_d4, u_d3, tail), dim=-1)
        h_coarse = self.coarse_stream(x_coarse)

        # Step 3B.1 (coarse c1)
        lora_hidden = torch.einsum('cri,bci->bcr', self.b_k, x_coarse)
        lora_out = torch.einsum('cor,bcr->bco', self.a_k, lora_hidden)
        raw_c1_coarse = self.w_shared(x_coarse) + lora_out + self.proj_coarse(h_coarse)

        # Step 3A.3 & 3B.1 (periodic c1)
        n_periodic_active = max(0, self.active_bands - 2)
        f_list, s_list = [], []
        if self.use_folding:
            u_periodic = [u_tilde[..., self.in_slices[2 + i]] for i in range(n_periodic_active)]
            f_list, s_list = self.periodic_stream(u_periodic)
            if self.d3_coarse_res is not None and len(f_list) > 0:
                f_list[0] = f_list[0] + self.d3_coarse_res(h_coarse)
            raw_c1_periodic = torch.cat(f_list, dim=-1)
        elif n_periodic_active > 0:
            periodic_len = sum(self.out_band_sizes[2 : self.active_bands])
            raw_c1_periodic = raw_c1_coarse.new_zeros(B, C, periodic_len)
        else:
            raw_c1_periodic = raw_c1_coarse.new_zeros(B, C, 0)

        raw_c1 = torch.cat((raw_c1_coarse, raw_c1_periodic), dim=-1)

        # Step 3B.2 (c2)
        phi_coarse = None
        phi_periodic = None
        if self.use_c2:
            e_a4 = u_a4.abs().mean(dim=-1, keepdim=True)
            e_d4 = u_d4.abs().mean(dim=-1, keepdim=True)
            e_d3 = u_d3.abs().mean(dim=-1, keepdim=True)
            c2_coarse_feat = torch.cat((h_coarse, e_a4, e_d4, e_d3), dim=-1)
            raw_c2_coarse = self.c2_coarse_out(F.gelu(self.c2_coarse_in(c2_coarse_feat)))
            phi_coarse = self.phi_mono_coarse()  # [n_a4]
            phi_coarse_both = torch.cat((phi_coarse, phi_coarse), dim=0).view(1, 1, -1)
            raw_c2_coarse = raw_c2_coarse + phi_coarse_both

            if self.use_folding and n_periodic_active > 0:
                phi_periodic = self.phi_mono_periodic()  # [N_out]
                c2_p_list = []
                for idx, s_b in enumerate(s_list):
                    c2_b = self.c2_periodic_out(F.gelu(self.c2_periodic_in(s_b))).squeeze(-1)
                    p_dim = self.periodic_stream.phase_dims[idx]
                    phi_b = phi_periodic.unsqueeze(-1).expand(-1, p_dim).reshape(1, 1, -1)
                    c2_p_list.append(c2_b + phi_b)
                raw_c2_periodic = torch.cat(c2_p_list, dim=-1)
            elif n_periodic_active > 0:
                periodic_len = sum(self.out_band_sizes[2 : self.active_bands])
                raw_c2_periodic = raw_c2_coarse.new_zeros(B, C, periodic_len)
            else:
                raw_c2_periodic = raw_c2_coarse.new_zeros(B, C, 0)
            raw_c2 = torch.cat((raw_c2_coarse, raw_c2_periodic), dim=-1)
        else:
            raw_c2 = torch.zeros_like(raw_c1)

        raw = torch.stack((raw_c1, raw_c2), dim=-1)
        c = self.bound_raw(raw)
        return dict(
            u_tilde=u_tilde,
            x_coarse=x_coarse,
            h_coarse=h_coarse,
            f_periodic=f_list,
            stats_periodic=s_list,
            raw_c1=raw_c1,
            raw_c2=raw_c2,
            raw=raw,
            coefficients=c,
            phi_mono_coarse=phi_coarse,
            phi_mono_periodic=phi_periodic,
        )

    def forward(self, history, normalized):
        return self.forward_parts(history, normalized)['coefficients']
