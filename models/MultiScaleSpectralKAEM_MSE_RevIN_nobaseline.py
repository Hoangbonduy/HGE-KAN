"""Baseline-free RevIN MSE KAEM with flat-core Gaussian-tail interior splines."""
from types import SimpleNamespace
import torch
from torch import nn
from layers_KAEM.normalization import CausalNormalization
from layers_KAEM.wavelet import OrthonormalDWT
from layers_KAEM.energy import Conditioner, EnergyCorrection, LinearConditioner, LinearSkipConditioner
from layers_KAEM.context import ContextConditioner
from layers_KAEM.active_bands import ActiveBandEnergy, BandIsolatedConditioner, SharedBandEnergy
from layers_KAEM.stage3_conditioner import Stage3Conditioner
from layers_KAEM.two_stream_conditioner import TwoStreamConditioner
from layers_KAEM.reconstruction import Reconstruction
from layers_KAEM.channel_residual import ChannelResidualRidge


class Model(nn.Module):
    def __init__(
        self,
        configs=None,
        *,
        normalization='RevIN',
        order=16,
        active_bands=3,
        hidden=None,
        cmax=4.0,
        dropout=None,
        radius=4.0,
        intervals=8,
        core_quad=None,
        tail_tau=0.25,
        smin=1e-3,
        init_scales=None,
        context_mode=None,
        embedding_dim=4,
        basis_type='bspline',
        legendre_degree=2,
        conditioner_type='mlp',
        a4_include_d4=False,
        init_band_scales=None,
        coarse_lora_rank=2,
        day_lora_rank=None,
        use_folding=True,
        use_c2=True,
        use_softs_coarse=False,
        use_d3_coarse_res=True,
        use_d2_coarse_res=True,
        trend_lora_rank=0,
        trend_split_dc=False,
        trend_dc_lora_rank=0,
        use_a4_energy_res=False,
        use_a4_dc_energy_res=False,
        revin_affine=False,
        enable_trend_stream=True,
        enable_energy_stream=True,
        energy_head='ebm',
        coarse_include_d2_d1=False,
        linear_full_history=False,
        init_dc_scale=0.1,
        residual_ridge=False,
        residual_ridge_alpha=None,
        residual_ridge_mask=None,
    ):
        if normalization != 'RevIN':
            raise ValueError('This model fixes normalization to RevIN')
        if basis_type not in ('bspline', 'legendre'):
            raise ValueError(f'Unsupported basis_type: {basis_type}')
        if conditioner_type not in ('mlp', 'band_isolated', 'linear', 'linear_skip', 'stage3', 'two_stream'):
            raise ValueError(f'Unsupported conditioner_type: {conditioner_type}')
        if energy_head not in ('ebm', 'direct_tanh', 'closed_form_shrinkage'):
            raise ValueError(f'Unsupported energy_head: {energy_head}')
        if conditioner_type != 'two_stream' and energy_head != 'ebm':
            raise ValueError('energy_head ablation is only supported for conditioner_type="two_stream"')
        if linear_full_history and conditioner_type != 'two_stream':
            raise ValueError('linear_full_history requires two_stream')
        super().__init__()
        configs = configs or SimpleNamespace(seq_len=96, pred_len=96, enc_in=7)
        self.length, self.horizon, self.channels = configs.seq_len, configs.pred_len, configs.enc_in
        if day_lora_rank is None:
            day_lora_rank = 0 if conditioner_type == 'two_stream' else 1
        if init_dc_scale != 0.1 and not use_a4_dc_energy_res:
            raise ValueError('init_dc_scale override requires the DC-only energy residual')
        self.revin_affine = bool(revin_affine)
        self.normalization = CausalNormalization(
            normalization,
            num_features=1 if conditioner_type == 'two_stream' else self.channels,
            affine=self.revin_affine,
        )
        self.history_wavelet = OrthonormalDWT(self.length, 4, 'db2')
        self.wavelet = OrthonormalDWT(self.horizon, 4, 'db2')
        self.active_band_count = active_bands
        self.active_bands = ('a4', 'd4', 'd3', 'd2', 'd1')[:active_bands]
        self.active_horizon = sum(self.wavelet.band_sizes[:active_bands])
        self.basis_type = basis_type
        self.legendre_degree = int(legendre_degree)
        self.conditioner_type = conditioner_type
        self.energy_head = energy_head
        self.enable_trend_stream = bool(enable_trend_stream)
        self.enable_energy_stream = bool(enable_energy_stream)
        eff_core_quad = (0.5 if conditioner_type == 'two_stream' else 0.0) if core_quad is None else float(core_quad)
        self.core_quad = eff_core_quad
        # Trap #1 lock: Legendre polynomials are already zero-mean on [-R, R]; NEVER center across degrees.
        center_basis = (basis_type == 'bspline')
        basis_count = (intervals + 1) if basis_type == 'bspline' else self.legendre_degree
        if hidden is None:
            hidden = (
                16 if conditioner_type in ('stage3', 'two_stream')
                else (32 if conditioner_type == 'band_isolated' else (64 if conditioner_type == 'linear_skip' else 128))
            )
        if dropout is None:
            dropout = (
                0.1 if conditioner_type in ('stage3', 'two_stream', 'linear_skip')
                else (0.05 if conditioner_type == 'band_isolated' else 0.2)
            )
        if conditioner_type == 'two_stream':
            if context_mode is not None:
                raise ValueError('TwoStreamConditioner requires context_mode=None')
            if active_bands != 5:
                raise ValueError('TwoStreamConditioner requires active_bands=5')
            if energy_head == 'direct_tanh':
                two_stream_basis = 1
                two_stream_cmax = 1.0
            elif energy_head == 'closed_form_shrinkage':
                if basis_type != 'legendre' or self.legendre_degree != 2:
                    raise ValueError('closed_form_shrinkage requires basis_type="legendre" and legendre_degree=2')
                two_stream_basis = 2
                two_stream_cmax = cmax
            else:
                if basis_type != 'legendre' or self.legendre_degree not in (2, 3, 4):
                    raise ValueError('TwoStreamConditioner EBM requires basis_type="legendre" and legendre_degree in (2, 3, 4)')
                two_stream_basis = self.legendre_degree
                two_stream_cmax = cmax
            self.conditioner = TwoStreamConditioner(
                channels=self.channels,
                in_band_sizes=self.history_wavelet.band_sizes,
                out_band_sizes=self.wavelet.band_sizes,
                coarse_hidden=hidden,
                trend_lora_rank=trend_lora_rank,
                trend_split_dc=trend_split_dc,
                trend_dc_lora_rank=trend_dc_lora_rank,
                day_lora_rank=day_lora_rank,
                dropout=dropout,
                cmax=two_stream_cmax,
                use_a4_energy_res=use_a4_energy_res,
                use_a4_dc_energy_res=use_a4_dc_energy_res,
                use_d3_coarse_res=use_d3_coarse_res,
                use_d2_coarse_res=use_d2_coarse_res,
                use_softs_coarse=use_softs_coarse,
                init_band_scales=init_band_scales,
                basis_count=two_stream_basis,
                coarse_include_d2_d1=coarse_include_d2_d1,
                linear_full_history=linear_full_history,
            )
        elif conditioner_type == 'stage3':
            if context_mode is not None:
                raise ValueError('Stage3Conditioner currently requires context_mode=None')
            if basis_type != 'legendre' or self.legendre_degree != 2:
                raise ValueError('Stage3Conditioner requires basis_type="legendre" and legendre_degree=2')
            self.conditioner = Stage3Conditioner(
                channels=self.channels,
                in_band_sizes=self.history_wavelet.band_sizes,
                out_band_sizes=self.wavelet.band_sizes,
                active_bands=active_bands,
                coarse_hidden=hidden,
                coarse_lora_rank=coarse_lora_rank,
                day_lora_rank=day_lora_rank,
                dropout=dropout,
                cmax=cmax,
                use_folding=use_folding,
                use_c2=use_c2,
                use_softs_coarse=use_softs_coarse,
                use_d3_coarse_res=use_d3_coarse_res,
                init_band_scales=init_band_scales,
            )
        elif conditioner_type == 'linear':
            if context_mode is not None:
                raise ValueError('LinearConditioner currently requires context_mode=None')
            self.conditioner = LinearConditioner(
                self.length,
                self.active_horizon,
                basis_count=basis_count,
                cmax=cmax,
                center_basis=center_basis,
            )
        elif conditioner_type == 'linear_skip':
            if context_mode is not None:
                raise ValueError('LinearSkipConditioner currently requires context_mode=None')
            self.conditioner = LinearSkipConditioner(
                self.length,
                self.active_horizon,
                self.channels,
                basis_count=basis_count,
                hidden=hidden,
                cmax=cmax,
                dropout=dropout,
                center_basis=center_basis,
            )
        elif conditioner_type == 'band_isolated':
            if context_mode is not None:
                raise ValueError('BandIsolatedConditioner currently requires context_mode=None')
            self.conditioner = BandIsolatedConditioner(
                self.wavelet.band_sizes,
                active_bands=active_bands,
                basis_count=basis_count,
                hidden=hidden,
                cmax=cmax,
                dropout=dropout,
                center_basis=center_basis,
                a4_include_d4=a4_include_d4,
            )
        elif context_mode is None:
            self.conditioner = Conditioner(
                self.length,
                self.active_horizon,
                self.channels,
                basis_count=basis_count,
                hidden=hidden,
                cmax=cmax,
                dropout=dropout,
                center_basis=center_basis,
            )
        else:
            self.conditioner = ContextConditioner(
                self.length,
                self.active_horizon,
                self.channels,
                embedding_dim=embedding_dim,
                context_mode=context_mode,
                basis_count=basis_count,
                hidden=hidden,
                cmax=cmax,
                dropout=dropout,
                center_basis=center_basis,
            )
        if conditioner_type == 'two_stream':
            energy_band_sizes = self.conditioner.energy_band_sizes
            if init_scales is not None:
                raise ValueError('Two-stream uses shared band scales; train-derived init_scales are unsupported')
            self.energy = SharedBandEnergy(
                energy_band_sizes,
                residual_a4=use_a4_energy_res or use_a4_dc_energy_res,
                residual_init_scale=init_dc_scale,
                energy_head=energy_head,
                order=order, interior=True, core_quad=eff_core_quad,
                tail_tau=tail_tau, radius=radius, intervals=intervals,
                basis_type=basis_type, legendre_degree=legendre_degree,
            )
        else:
            self.energy = ActiveBandEnergy(
                self.channels,
                self.wavelet.band_sizes,
                active_bands=active_bands,
                order=order,
                smin=smin,
                init_scales=init_scales,
                interior=True,
                core_quad=eff_core_quad,
                tail_tau=tail_tau,
                radius=radius,
                intervals=intervals,
                basis_type=basis_type,
                legendre_degree=legendre_degree,
            )
        self.reconstruct = Reconstruction()
        # Opt-in: original state_dict and forecast path are unchanged by default.
        self.residual_ridge = None
        if residual_ridge:
            if residual_ridge_alpha is None or residual_ridge_mask is None:
                raise ValueError('D0 mode requires fixed alpha and mask')
            self.residual_ridge = ChannelResidualRidge(
                self.channels,self.length,self.horizon,
                residual_ridge_alpha,residual_ridge_mask)


    def load_backbone_for_ablation(self, checkpoint_state, *, remove_revin_affine=False):
        """Load a backbone, allowing only explicitly requested RevIN removal.

        D0 buffers may be absent in an original EBM checkpoint. Every other
        mismatch remains an error; no blanket strict=False ablation loading.
        """
        incoming = dict(checkpoint_state)
        removed = []
        if remove_revin_affine:
            if self.normalization.affine:
                raise ValueError('Construct revin_affine=False before removing affine state')
            for key in ('normalization.affine_weight', 'normalization.affine_bias'):
                if key not in incoming:
                    raise ValueError('Source checkpoint must have learned RevIN affine: '+key)
                incoming.pop(key)
                removed.append(key)
        expected = set(self.state_dict())
        allowed_missing = ({'residual_ridge.B', 'residual_ridge.alpha', 'residual_ridge.mask'}
                           if self.residual_ridge is not None else set())
        missing, unexpected = expected-set(incoming), set(incoming)-expected
        if missing-allowed_missing or unexpected:
            raise ValueError(f'Unexpected checkpoint mismatch: missing={missing}, unexpected={unexpected}')
        incompatible = self.load_state_dict(incoming, strict=False)
        return dict(removed_keys=removed, missing_keys=incompatible.missing_keys)

    @torch.no_grad()
    def set_energy_scales(self, init_scales):
        if isinstance(self.conditioner, TwoStreamConditioner):
            raise ValueError('Two-stream initializes shared band scales without training data')
        s_t = torch.as_tensor(init_scales)
        self.energy.set_scales(s_t)

    @staticmethod
    def is_phase1_param(name):
        return (
            name.startswith('conditioner.trend_stream.')
            or name.startswith('conditioner.w_d4_shared.')
            or (name.startswith('conditioner.periodic_stream.folders.') and name.endswith('.w_day'))
            or name == 'energy.log_scale'
            or name.startswith('normalization.')
        )

    def set_warmup_phase(self, phase):
        """Phase 1: only TrendStream + w_d4_shared + w_day + log_scale + RevIN_affine; Phase 2: all."""
        if phase not in (1, 2):
            raise ValueError(f'Expected warmup phase 1 or 2, got {phase}')
        for name, p in self.named_parameters():
            if phase == 1:
                p.requires_grad_(self.is_phase1_param(name))
                if not p.requires_grad:
                    p.grad = None
            else:
                p.requires_grad_(True)

    def forward_details(self, x, apply_residual=True):
        if (x.ndim != 3 or x.shape[1] != self.length or x.shape[2] < 1
                or (self.conditioner_type != 'two_stream' and x.shape[2] != self.channels)):
            raise ValueError('Expected [batch,lookback,channels]')
        normalized, stats = self.normalization(x.transpose(1, 2))
        history = self.history_wavelet(normalized)
        u_a4_trend = None
        u_a4_dc_res = None
        if isinstance(self.conditioner, TwoStreamConditioner):
            u_a4_trend, coefficients = self.conditioner(history, normalized)
            u_energy, scales = self.energy(coefficients)
            if not self.enable_trend_stream:
                u_a4_trend = torch.zeros_like(u_a4_trend)
            if not self.enable_energy_stream:
                u_energy = torch.zeros_like(u_energy)
            if self.conditioner.use_a4_energy_res:
                a4_dim = self.wavelet.band_sizes[0]
                u_a4 = u_a4_trend + u_energy[..., :a4_dim]
                u_pred = torch.cat((u_a4, u_energy[..., a4_dim:]), dim=-1)
            elif self.conditioner.use_a4_dc_energy_res:
                if self.training and not self.conditioner.proj_a4_dc_res.weight.requires_grad:
                    u_a4_dc_res = torch.zeros_like(u_energy[..., :1])
                else:
                    u_a4_dc_res = u_energy[..., :1]
                u_a4 = u_a4_trend + u_a4_dc_res
                u_pred = torch.cat((u_a4, u_energy[..., 1:]), dim=-1)
            else:
                u_pred = torch.cat((u_a4_trend, u_energy), dim=-1)
        elif isinstance(self.conditioner, Stage3Conditioner):
            coefficients = self.conditioner(history, normalized)
            u_pred, scales = self.energy(coefficients)
        elif isinstance(self.conditioner, ContextConditioner):
            coefficients = self.conditioner(history, stats)
            u_pred, scales = self.energy(coefficients)
        else:
            coefficients = self.conditioner(history)
            u_pred, scales = self.energy(coefficients)
        prediction = self.reconstruct(u_pred, self.wavelet, stats, self.normalization).transpose(1, 2)
        out = dict(
            prediction=prediction,
            coefficients=coefficients,
            u_pred=u_pred,
            scales=scales,
            stats=stats,
        )
        if self.residual_ridge is not None:
            out['base_prediction'] = prediction
            out['residual_correction'] = self.residual_ridge(x) if apply_residual else torch.zeros_like(prediction)
            out['prediction'] = prediction + out['residual_correction']
        if u_a4_trend is not None:
            out['u_a4_trend'] = u_a4_trend
        if u_a4_dc_res is not None:
            out['u_a4_dc_res'] = u_a4_dc_res
        return out

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        return self.forward_details(x)['prediction']

    def loss_components(self, x, target):
        prediction = self(x)
        mse = (prediction - target).square().mean()
        return dict(total=mse, mse=mse)

    def training_loss(self, x, target):
        return self.loss_components(x, target)['total']
