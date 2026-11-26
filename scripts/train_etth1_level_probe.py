"""Test whether another channel helps predict C's first-day level error on ETTh1."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from data_provider.data_factory import data_provider
from models.HGE_KAN_C import Model as ForecastC
from utils.directml import PrimitiveAdam, acquire_directml_device, show_fallback_warnings

HORIZON = 24
SEED = 2021


class LevelHead(nn.Module):
    """Share the same scalar predictor over targets or ordered source-target pairs."""

    def __init__(self, history_len, use_source):
        super().__init__()
        self.target = nn.Linear(history_len + 1, 16)
        self.output = nn.Linear(16, 1)
        self.source = nn.Linear(history_len, 16, bias=False) if use_source else None
        if self.source is not None:
            nn.init.zeros_(self.source.weight)

    def forward(self, history, c_mean):
        target = self.target(torch.cat((history, c_mean.unsqueeze(-1)), dim=-1))
        if self.source is not None:
            target = target.unsqueeze(2) + self.source(history).unsqueeze(1)
        return self.output(target.relu()).squeeze(-1)


def collect(config, baseline, split, device):
    dataset, _ = data_provider(config, split)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    histories, c_means, labels = [], [], []
    with torch.no_grad():
        for x, y, _, _ in loader:
            x = x.float()
            pred = baseline(x.to(device))[:, :HORIZON].cpu().double()
            actual = y[:, :HORIZON].float().double()
            c_mean = pred.mean(dim=1)
            label = (actual - pred).mean(dim=1)
            histories.append(x.transpose(1, 2).contiguous())
            c_means.append(c_mean.float())
            labels.append(label)
    return TensorDataset(torch.cat(histories), torch.cat(c_means), torch.cat(labels))


def fit(dataset, config, device, off_diagonal, use_source, epochs, learning_rate):
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=shuffle)
    head = LevelHead(config.seq_len, use_source).to(device)
    optimizer = PrimitiveAdam(head.parameters(), lr=learning_rate)
    channels = config.enc_in
    pair_count = channels * (channels - 1)
    for epoch in range(1, epochs + 1):
        train_sum = 0.
        for history, c_mean, label in loader:
            x, c, y = (value.float().to(device) for value in (history, c_mean, label))
            optimizer.zero_grad()
            estimate = head(x, c)
            if use_source:
                squared_error = (estimate - y.unsqueeze(-1)).square()
                loss = (squared_error * off_diagonal).sum() / (len(x) * pair_count)
            else:
                loss = (estimate - y).square().mean()
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(x)
        train_loss = train_sum / len(dataset)
        if not np.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}.")
        print(f"{'target+source' if use_source else 'target only'} {epoch:02d}: {train_loss:.8f}", flush=True)
    return head.eval()


def score(head, dataset, batch_size, device):
    use_source = head.source is not None
    channels = dataset.tensors[-1].shape[1]
    off_diagonal = ~np.eye(channels, dtype=bool)
    total = 0.
    count = 0
    with torch.no_grad():
        for history, c_mean, label in DataLoader(dataset, batch_size=batch_size):
            estimate = head(history.to(device), c_mean.to(device)).cpu().numpy().astype(np.float64)
            actual = label.numpy()
            if use_source:
                squared_error = np.square(estimate - actual[..., None])[:, off_diagonal]
            else:
                squared_error = np.square(estimate - actual)
            total += squared_error.sum()
            count += squared_error.size
    assert count == len(dataset) * channels * (channels - 1 if use_source else 1)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    config = SimpleNamespace(
        data="ETTh1", data_path="ETTh1.csv", root_path=str(REPO / "dataset"),
        seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
        features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
        enc_in=7, batch_size=args.batch_size, num_workers=0, augmentation_ratio=0, is_training=0,
    )
    device, adapter = acquire_directml_device(args.gpu)
    show_fallback_warnings()
    print(f"Use GPU: DirectML ({adapter})", flush=True)
    model = ForecastC(config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).requires_grad_(False).eval()
    train = collect(config, model, "train", device)
    validation = collect(config, model, "val", device)
    mask = (1 - torch.eye(config.enc_in)).to(device)
    baseline = np.square(validation.tensors[-1].numpy()).mean()
    report = {
        "dataset": config.data, "seq_len": config.seq_len, "pred_len": config.pred_len,
        "label_hours": [1, HORIZON], "device": adapter, "epochs": args.epochs,
        "train_windows": len(train), "validation_windows": len(validation),
        "variables": config.enc_in, "sources_per_target": config.enc_in - 1,
        "mse_zero": float(baseline),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, use_source in (("target_only", False), ("target_and_source", True)):
        head = fit(train, config, device, mask, use_source, args.epochs, args.learning_rate)
        report[f"mse_{name}"] = score(head, validation, args.batch_size, device)
        torch.save({key: value.cpu() for key, value in head.state_dict().items()},
                   args.output / f"{name}.pth")
    text = json.dumps(report, indent=2)
    (args.output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
