"""Run the isolated Group 2 CI architecture tests on ETTh1 512→96."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from run_etth1_group1 import Ablation, evaluate, fit
from train_etth1_3layers import (
    ROOT, SEED, acquire_directml_device, data_provider, loader, show_fallback_warnings,
)

from layers.ChannelIndependentLinear import ChannelIndependentLinear as CILinear

TEST_TARGET = 0.3650


class FixedRevINLinear(CILinear):
    block_size = 24
    block_count = 4

    def __init__(self, config):
        super().__init__(config)
        self.normalize_layer.requires_grad_(False)


class Periodic(FixedRevINLinear):
    """One shared linear predictor on each of the 24 same-phase subsequences."""

    period = 24

    def __init__(self, config):
        super().__init__(config)
        del self.forecast_head
        self.pad = (-self.seq_len) % self.period
        cycles = (self.seq_len + self.pad) // self.period
        self.forecast_cycles = (self.pred_len + self.period - 1) // self.period
        self.cycle_head = nn.Linear(cycles, self.forecast_cycles)

    def normalized_forecast(self, history):
        # Pad the oldest partial cycle with the normalized mean; keep phase at the forecast origin.
        padded = F.pad(history, (self.pad, 0))
        by_phase = padded.unflatten(-1, (-1, self.period)).transpose(-1, -2)
        predicted = self.cycle_head(by_phase).transpose(-1, -2).flatten(-2)
        return predicted[..., :self.pred_len]


class LowPass(FixedRevINLinear):
    """Low-pass Fourier interpolation with a complex linear map shared by all channels."""

    frequencies = 48

    def __init__(self, config):
        super().__init__(config)
        del self.forecast_head
        output_len = self.seq_len + self.pred_len
        self.output_frequencies = math.ceil(self.frequencies * output_len / self.seq_len)
        numbers = torch.arange(self.seq_len, dtype=torch.float64).unsqueeze(1)
        angles = 2 * math.pi * numbers * torch.arange(self.frequencies) / self.seq_len
        fft_basis = torch.cat((angles.cos(), -angles.sin()), dim=1) / self.seq_len
        self.register_buffer("fft_basis", fft_basis.float(), persistent=False)

        numbers = torch.arange(self.seq_len, output_len, dtype=torch.float64).unsqueeze(0)
        angles = 2 * math.pi * torch.arange(self.output_frequencies).unsqueeze(1) * numbers / output_len
        cosine = 2 * angles.cos()
        cosine[0] = 1.0
        inverse = torch.cat((cosine, -2 * angles.sin()), dim=0)
        self.register_buffer("inverse_basis", inverse.float(), persistent=False)
        self.real = nn.Linear(self.frequencies, self.output_frequencies)
        self.imaginary = nn.Linear(self.frequencies, self.output_frequencies)

    def spectrum(self, history):
        # Real matrices implement the truncated RFFT and keep the complex layer on DirectML.
        return (history @ self.fft_basis).split(self.frequencies, dim=-1)

    def normalized_forecast(self, history):
        real, imag = self.spectrum(history)
        real_out = self.real(real) - F.linear(imag, self.imaginary.weight)
        imag_out = self.imaginary(real) + F.linear(imag, self.real.weight)
        return torch.cat((real_out, imag_out), dim=-1) @ self.inverse_basis


class Decomposed(FixedRevINLinear):
    """Separate low-rank linear projections for a moving-average trend and its residual."""

    kernel = 25
    trend_rank = 4
    seasonal_rank = 16

    def __init__(self, config):
        super().__init__(config)
        del self.forecast_head
        self.trend_head = nn.Sequential(nn.Linear(config.seq_len, self.trend_rank, bias=False),
                                        nn.Linear(self.trend_rank, config.pred_len))
        self.seasonal_head = nn.Sequential(nn.Linear(config.seq_len, self.seasonal_rank, bias=False),
                                           nn.Linear(self.seasonal_rank, config.pred_len))

    def trend(self, history):
        pad = self.kernel // 2
        left = history[..., :1].expand(*history.shape[:-1], pad)
        right = history[..., -1:].expand(*history.shape[:-1], pad)
        return F.avg_pool1d(torch.cat((left, history, right), dim=-1), self.kernel, stride=1)

    def normalized_forecast(self, history):
        trend = self.trend(history)
        return self.trend_head(trend) + self.seasonal_head(history - trend)


VARIANTS = {
    "2.0_i": "1b + 1c: learned RevIN affine, nonlinear forecast only in hours 1–24",
    "2.0_ii": "fixed RevIN with a plain Linear 512→96",
    "2a": "24-hour phase downsampling, one shared cycle predictor",
    "2b": "low-pass Fourier transform and shared complex linear interpolation",
    "2c": "moving-average trend plus seasonal residual, separate low-rank projections",
}


def build(config, variant):
    if variant == "2.0_i":
        model = Ablation(config, "1c")
        model.normalize_layer.requires_grad_(True)
        return model
    models = {"2.0_ii": FixedRevINLinear, "2a": Periodic, "2b": LowPass, "2c": Decomposed}
    model = models[variant](config)
    model.variant = variant
    return model


@torch.no_grad()
def verify(model, variant, config, device, val):
    state = model.state_dict()
    fresh = build(config, variant).to(device)
    fresh.load_state_dict(state)
    x = next(iter(val))[0][:4].float().to(device)
    torch.testing.assert_close(model(x).cpu(), fresh(x).cpu(), rtol=0, atol=0)
    assert model(x).shape == (len(x), config.pred_len, config.enc_in)
    if variant == "2.0_i":
        history = model.normalized_history(x)
        torch.testing.assert_close(model.normalized_forecast(history)[..., 24:].cpu(),
                                   model.forecast_head(history)[..., 24:].cpu(), rtol=0, atol=0)
    if variant == "2a":
        probe = torch.zeros(1, 1, config.seq_len, device=device)
        probe[..., -24:] = torch.arange(24).float().to(device)
        fresh.cycle_head.weight.zero_()
        fresh.cycle_head.weight[:, -1] = 1
        fresh.cycle_head.bias.zero_()
        torch.testing.assert_close(fresh.normalized_forecast(probe).cpu().flatten(),
                                   torch.arange(24).float().repeat(4), rtol=0, atol=0)
    if variant == "2b":
        real, imag = model.spectrum(x.transpose(1, 2))
        expected = torch.fft.rfft(x.cpu().transpose(1, 2), norm="forward")[..., :model.frequencies]
        torch.testing.assert_close(real.cpu(), expected.real, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(imag.cpu(), expected.imag, rtol=1e-4, atol=2e-6)
        # Compare the inverse projection on all retained output modes, including DC.
        spectrum = torch.zeros(*expected.shape[:-1], (config.seq_len + config.pred_len) // 2 + 1,
                               dtype=torch.complex64)
        # Unit total spectral amplitude avoids cancellation from an oversized probe.
        indices = torch.arange(model.output_frequencies).float()
        spectrum[..., :model.output_frequencies] = torch.complex(
            indices.cos(), indices.sin()) / model.output_frequencies
        modes = spectrum[..., :model.output_frequencies]
        spectra = torch.cat((modes.real, modes.imag), dim=-1).to(device)
        actual = spectra @ model.inverse_basis
        expected = torch.fft.irfft(spectrum, n=config.seq_len + config.pred_len, norm="forward")
        torch.testing.assert_close(actual.cpu(), expected[..., -config.pred_len:], rtol=1e-4, atol=5e-5)
    if variant == "2c":
        fixed = torch.ones(1, 1, config.seq_len, device=device)
        torch.testing.assert_close(model.trend(fixed).cpu(), fixed.cpu(), rtol=1e-6, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="Verify completed checkpoints, then run the remaining variants.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    group1 = json.loads((ROOT / "results/etth1_3layers_group1_directml/summary.json").read_text(encoding="utf-8"))
    prior = json.loads((ROOT / "results/etth1_HGE_KAN_3layers_512_96_directml/summary.json").read_text(encoding="utf-8"))
    ridge = json.loads((ROOT / "results/etth1_C_ridge_oracle_96/summary.json").read_text(encoding="utf-8"))
    c = {"val": ridge["test1"]["val"]["C"], "test": ridge["test1"]["test"]["C"]}
    c_val = c["val"]["mse_1_96"]
    references = {"C": {"val_mse": c_val, "test": c["test"]},
                  **{key: group1["variants"][key] for key in ("1a", "1b", "1c")}}
    config = SimpleNamespace(**{**prior["config"], "root_path": str(ROOT / "dataset"),
                                 "batch_size": args.batch_size})
    datasets = {key: data_provider(config, key)[0] for key in ("train", "val", "test")}
    assert len(datasets["train"]) == 8033
    val = loader(datasets["val"], args.batch_size)
    test = loader(datasets["test"], args.batch_size)
    report = {"backend": adapter, "device": str(device), "seed": SEED, "seq_len": config.seq_len,
              "pred_len": config.pred_len, "epochs": args.epochs, "patience": args.patience,
              "learning_rate": args.lr, "batch_size": args.batch_size,
              "windows": {key: len(data) for key, data in datasets.items()},
              "loss": "RevIN-normalized MSE", "evaluation": "MSE after inverse RevIN",
              "criteria": {"max_test_mse": TEST_TARGET, "val_mse_below": c_val},
              "references": references, "variants": {}}
    print(f"Backend: {adapter} ({device}); C val MSE={c_val:.8f}", flush=True)
    path = args.output / "summary.json"
    if args.resume:
        saved = json.loads(path.read_text(encoding="utf-8"))
        for key in ("backend", "device", "seed", "seq_len", "pred_len", "epochs", "patience",
                    "learning_rate", "batch_size", "windows", "criteria"):
            if saved[key] != report[key]:
                raise ValueError(f"Cannot resume with a changed {key}.")
        report["variants"] = saved["variants"]
    for variant, description in VARIANTS.items():
        print(f"{variant}: {description}", flush=True)
        torch.manual_seed(SEED)
        model = build(config, variant).to(device)
        checkpoint = args.output / f"{variant}.pth"
        if variant in report["variants"]:
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            verify(model, variant, config, device, val)
            previous = report["variants"][variant]
            print(f"{variant} best={previous['best_epoch']} VAL={previous['val_mse']:.8f} "
                  f"TEST={previous['test']['mse_1_96']:.8f} (verified existing checkpoint)", flush=True)
            continue
        training = loader(datasets["train"], args.batch_size, shuffle=True)
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if variant in ("2a", "2b"):
            assert parameter_count < (1000 if variant == "2a" else 10000)
        state, epoch, val_mse, history = fit(model, training, val, args, device, run_name=variant)
        torch.save(state, checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        scores = evaluate(model, test, device)
        report["variants"][variant] = {
            "description": description, "parameters": parameter_count, "best_epoch": epoch,
            "val_mse": val_mse, "test": scores, "passes_val": val_mse < c_val,
            "passes_test": scores["mse_1_96"] <= TEST_TARGET, "history": history,
        }
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        verify(model, variant, config, device, val)
        print(f"{variant} best={epoch} VAL={val_mse:.8f} TEST={scores['mse_1_96']:.8f}", flush=True)


if __name__ == "__main__":
    main()

