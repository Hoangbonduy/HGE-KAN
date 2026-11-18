"""RevIN + shared Linear, with optional directed mixing and gain KAN stages."""
from torch import nn
from torch.nn import functional as F
from layers.GainKAN import GainKAN

from layers.StandardNorm import Normalize
from layers.SourceMixing import SourceMixer, gain_targets
import torch


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.enc_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.source_stage = getattr(configs, 'source_stage', 0)
        if self.source_stage not in range(5):
            raise ValueError('source_stage must be 0, 1, 2, 3 or 4')
        self.supports_source_training = self.source_stage > 0
        if self.source_stage >= 3:
            self.gain_kan = GainKAN(self.seq_len, self.pred_len)
        self.register_buffer('selected_slots', torch.full((self.enc_in,), -1, dtype=torch.long))
        if self.source_stage:
            self.mixer = SourceMixer(self.enc_in)
        self.normalize_layer = Normalize(
            self.enc_in, affine=True, subtract_last=False, non_norm=False
        )
        self.forecast_head = nn.Linear(self.seq_len, self.pred_len, bias=True)

    def normalized_history(self, x_enc):
        if x_enc.ndim != 3 or x_enc.shape[1:] != (self.seq_len, self.enc_in):
            raise ValueError(
                f'Expected [B, {self.seq_len}, {self.enc_in}], got {tuple(x_enc.shape)}'
            )
        return self.normalize_layer(x_enc, 'norm').transpose(1, 2)

    def denormalize_destinations(self, prediction):
        # prediction [B,C,S,H]; every pair uses destination i's RevIN statistics.
        norm = self.normalize_layer
        weight = norm.affine_weight.view(1, self.enc_in, 1, 1)
        bias = norm.affine_bias.view(1, self.enc_in, 1, 1)
        scale = norm.stdev.transpose(1, 2).unsqueeze(2)
        mean = norm.mean.transpose(1, 2).unsqueeze(2)
        return ((prediction - bias) / (weight + norm.eps ** 2)) * scale + mean

    def pair_forecasts(self, history, slots=None, permutation=None):
        mixed, source, weight, slots = self.mixer(history, slots, permutation)
        forecast = self.denormalize_destinations(self.forecast_head(mixed))
        return forecast, source, weight, slots

    def counterfactual(self, x_enc, target, slots=None, permutation=None):
        history = self.normalized_history(x_enc)
        if slots is None:
            slots = torch.randint(self.enc_in - 1, (x_enc.shape[0], self.enc_in, 1), device=x_enc.device)
        if permutation is None:
            if x_enc.shape[0] < 2:
                raise ValueError('Counterfactual gain labels require batch size >= 2')
            # A random cyclic offset guarantees sources come from another sample.
            offset = torch.randint(1, x_enc.shape[0], (), device=x_enc.device)
            permutation = (torch.arange(x_enc.shape[0], device=x_enc.device) + offset) % x_enc.shape[0]
        real, source, weights, slots = self.pair_forecasts(history, slots)
        shuffled, _, _, _ = self.pair_forecasts(history, slots, permutation)
        own = self.denormalize_destinations(self.forecast_head(history).unsqueeze(2))
        labels = gain_targets(real, shuffled, target.transpose(1, 2).unsqueeze(2))
        return dict(history=history, own=own, real=real, shuffled=shuffled,
                    gain_target=labels, source=source, weights=weights, slots=slots)

    def score_context(self, history, source, weights):
        dest = history.unsqueeze(2).expand_as(source)
        scale = self.normalize_layer.stdev.transpose(1, 2).unsqueeze(2)
        scale = scale.expand(*source.shape[:-1], 1)
        context = torch.cat((dest, source, weights.unsqueeze(-1), scale), dim=-1)
        return self.gain_kan(context)

    def score_sources(self, x_enc):
        history = self.normalized_history(x_enc)
        _, source, weights, _ = self.mixer(history)
        return self.score_context(history, source, weights)

    @torch.no_grad()
    def select_sources(self, mean_scores):
        if mean_scores.shape != (self.enc_in, self.enc_in - 1, self.pred_len):
            raise ValueError('Expected validation mean scores [C,C-1,pred_len]')
        if not torch.isfinite(mean_scores).all():
            raise ValueError('Nonfinite validation gain scores')
        # One fixed source per destination, chosen solely from validation scores.
        self.selected_slots.copy_(mean_scores.mean(-1).argmax(-1))
        return self.mixer.source_indices.gather(1, self.selected_slots[:, None]).squeeze(1)

    def training_outputs(self, x_enc, target):
        batch = x_enc.shape[0]
        slots = torch.randint(self.enc_in - 1, (batch, self.enc_in, 1), device=x_enc.device)
        # A nonzero cyclic batch shift is a permutation with no fixed samples.
        shift = torch.randint(1, batch, (), device=x_enc.device) if batch > 1 else 0
        permutation = (torch.arange(batch, device=x_enc.device) + shift) % batch
        data = self.counterfactual(x_enc, target, slots, permutation)
        # One sampled source per destination: regression labels are [B,C,H].
        data['gain_target'] = data['gain_target'].squeeze(2)
        truth = target.transpose(1, 2).unsqueeze(2)
        own_loss = F.mse_loss(data['own'], truth)
        source_loss = F.mse_loss(data['real'], truth)
        gain_loss = own_loss.new_zeros(())
        if self.source_stage >= 3:
            gain = self.score_context(data['history'], data['source'], data['weights']).squeeze(2)
            gain_loss = F.mse_loss(gain, data['gain_target']) if batch > 1 else gain.sum() * 0
            data['gain_prediction'] = gain
        data.update(own_loss=own_loss, source_loss=source_loss, gain_loss=gain_loss,
                    loss=own_loss + source_loss + gain_loss)
        return data

    def forecast(self, x_enc, x_mark_enc=None, debug_store=None):
        history = self.normalized_history(x_enc)
        if self.source_stage == 4 and (self.selected_slots >= 0).all():
            slots = self.selected_slots.view(1, self.enc_in, 1).expand(x_enc.shape[0], -1, -1)
            mixed, _, _, _ = self.mixer(history, slots)
            prediction = self.forecast_head(mixed).squeeze(2)
        else:
            prediction = self.forecast_head(history)
        return self.normalize_layer(prediction.transpose(1, 2), 'denorm')

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                mask=None, debug_store=None, target=None):
        if target is not None and self.supports_source_training:
            data = self.training_outputs(x_enc, target)
            return {key: data[key] for key in ('loss', 'own_loss', 'source_loss', 'gain_loss')}
        return self.forecast(x_enc, x_mark_enc, debug_store)
