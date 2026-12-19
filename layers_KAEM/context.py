"""Restore causal level/scale context removed by RevIN, plus channel identity."""
import torch
from torch import nn
from layers_KAEM.energy import Conditioner


class ContextConditioner(Conditioner):
    def __init__(self, length, horizon, channels, embedding_dim=4, context_mode="context4",
                 basis_count=11, hidden=48, cmax=1.5, dropout=0.2, center_basis=False):
        super().__init__(length, horizon, channels, basis_count=basis_count, hidden=hidden,
                         cmax=cmax, dropout=dropout, center_basis=center_basis)
        if context_mode not in ('no_context','context4','scale_emb','mean_only','emb_only'):
            raise ValueError('Unknown context mode')
        self.context_mode = context_mode
        self.embedding_dim = embedding_dim if context_mode in ('context4','scale_emb','emb_only') else 0
        self.channels = channels
        if self.embedding_dim:
            self.channel_emb = nn.Parameter(torch.empty(channels, embedding_dim))
            nn.init.normal_(self.channel_emb, std=.02)
        else:
            self.register_parameter('channel_emb', None)
        context_width = dict(no_context=0, context4=2, scale_emb=1, mean_only=1, emb_only=0)[context_mode]
        self.project = nn.Linear(self.encode.out_features + context_width + self.embedding_dim,
                                 horizon*self.basis_count)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    @staticmethod
    def context_features(stats):
        # X is already transformed by the TRAIN-only per-channel StandardScaler.
        # Thus mean(X) = (mean(raw X)-train_mean)/train_std; stats.scale is
        # sqrt(var(raw X)/train_std^2 + RevIN eps). Never fit window/test statistics.
        return torch.cat((stats.mean, stats.scale.log()), dim=-1)

    def forward(self, history, stats):
        features = self.encode_features(history)
        pieces = [features]
        if self.context_mode == 'context4':
            pieces.append(self.context_features(stats))
        elif self.context_mode == 'scale_emb':
            pieces.append(stats.scale.log())
        elif self.context_mode == 'mean_only':
            pieces.append(stats.mean)
        if self.channel_emb is not None:
            pieces.append(self.channel_emb.unsqueeze(0).expand(history.shape[0], -1, -1))
        features = torch.cat(pieces, dim=-1)
        raw = self.project(features).unflatten(-1, (self.horizon, self.basis_count))
        if self.center_basis:
            raw = raw - raw.mean(-1, keepdim=True)
        c = self.cmax * raw.tanh()
        if self.center_basis:
            c = c - c.mean(-1, keepdim=True)
        return c
