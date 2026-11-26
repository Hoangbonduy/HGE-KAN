"""Train each source separately against frozen C and score MUFL on ETTh1."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from data_provider.data_factory import data_provider
from models.HGE_KAN_C import Model as ForecastC
from models.HGE_KAN_source import SourceCorrection
from utils.directml import PrimitiveAdam, acquire_directml_device, show_fallback_warnings


def collect(args, baseline, split, target_index, device):
    dataset, _ = data_provider(args, split)
    if not dataset.scale:
        raise ValueError("Expected ETTh1 on the standardized scale.")
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    histories, predictions, scales, actuals = [], [], [], []
    horizon = SourceCorrection.horizon
    history_len = SourceCorrection.history_len
    with torch.no_grad():
        for x, y, _, _ in loader:
            norm = baseline.normalize_layer
            history = norm(x.float().to(device), "norm").transpose(1, 2)
            forecast = baseline.normalized_forecast(history).transpose(1, 2)
            forecast = norm(forecast, "denorm")
            # A normalized additive correction passes through RevIN with this scale.
            scale = norm.stdev / (norm.affine_weight + norm.eps * norm.eps)
            histories.append(history[..., -history_len:].cpu().contiguous())
            predictions.append(forecast[:, :horizon, target_index].cpu().contiguous())
            scales.append(scale[:, :, target_index].cpu().contiguous())
            actuals.append(y[:, :horizon, target_index].float().contiguous())
    return tuple(torch.cat(batches) for batches in (histories, predictions, scales, actuals))


def pair_loader(data, source, target, batch_size, generator=None):
    histories, base, scale, actual = data
    pairs = TensorDataset(histories[:, source], histories[:, target], base, scale, actual)
    return DataLoader(pairs, batch_size=batch_size, shuffle=generator is not None, generator=generator)


def window_errors(branch, loader, device):
    branch.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            source, target, base, scale, actual = (tensor.to(device) for tensor in batch)
            error = actual - (base + scale * branch(source, target))
            errors.append(error.square().mean(dim=-1).cpu().numpy())
    return np.concatenate(errors).astype(np.float64)


def train_source(args, source, target, name, train, val, device):
    torch.manual_seed(args.seed)
    random_order = torch.Generator().manual_seed(args.seed)
    train_loader = pair_loader(train, source, target, args.batch_size, random_order)
    val_loader = pair_loader(val, source, target, args.batch_size)
    branch = SourceCorrection().to(device)
    optimizer = PrimitiveAdam(branch.parameters(), lr=args.learning_rate)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, args.epochs + 1):
        branch.train()
        train_sum = 0.
        for batch in train_loader:
            history_source, history_target, base, scale, actual = (tensor.to(device) for tensor in batch)
            optimizer.zero_grad()
            prediction = base + scale * branch(history_source, history_target)
            loss = (actual - prediction).square().mean()
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(actual)
        val_loss = window_errors(branch, val_loader, device).mean()
        train_loss = train_sum / len(train_loader.dataset)
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite loss for {name} at epoch {epoch}.")
        print(f"{name} epoch {epoch:02d}  train={train_loss:.8f}  val={val_loss:.8f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.cpu().clone() for key, value in branch.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    branch.load_state_dict(best_state)
    return branch, best_state, best_loss, best_epoch


def baseline_errors(data):
    _, pred, _, actual = data
    return np.square(actual.numpy().astype(np.float64) - pred.numpy()).mean(axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("epochs, patience, batch size and learning rate must be positive")
    args.data, args.data_path = "ETTh1", "ETTh1.csv"
    args.root_path = str(REPO / "dataset")
    args.seq_len, args.label_len, args.pred_len = 512, 0, 96
    args.task_name, args.features, args.target = "long_term_forecast", "M", "OT"
    args.freq, args.embed, args.seasonal_patterns = "h", "timeF", "Monthly"
    args.enc_in, args.num_workers, args.augmentation_ratio, args.is_training = 7, 0, 0, 0

    with (Path(args.root_path) / args.data_path).open(newline="", encoding="utf-8") as handle:
        names = next(csv.reader(handle))[1:]
    target = names.index("MUFL")
    sources = [(i, name) for i, name in enumerate(names) if i != target]
    device, adapter = acquire_directml_device(args.gpu)
    show_fallback_warnings()
    print(f"Use GPU: DirectML ({adapter}), device={device}", flush=True)
    baseline = ForecastC(args)
    baseline.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    baseline.to(device).requires_grad_(False).eval()
    train = collect(args, baseline, "train", target, device)
    val = collect(args, baseline, "val", target, device)
    base_val = baseline_errors(val).mean()
    args.output.mkdir(parents=True, exist_ok=True)
    models, metrics = {}, {}
    for i, name in sources:
        branch, state, loss, epoch = train_source(args, i, target, name, train, val, device)
        torch.save(state, args.output / f"{name}_to_MUFL.pth")
        models[name] = branch
        metrics[name] = {"validation_mse": loss, "best_epoch": epoch}
    fixed = min(metrics, key=lambda name: metrics[name]["validation_mse"])

    test = collect(args, baseline, "test", target, device)
    base_test = baseline_errors(test)
    candidates = {"C": base_test}
    for i, name in sources:
        errors = window_errors(models[name], pair_loader(test, i, target, args.batch_size), device)
        delta = base_test - errors
        candidates[name] = errors
        metrics[name].update(test_mse=errors.mean(), test_delta=delta.mean(),
                             fraction_test_windows_improved=(delta > 0).mean())

    losses = np.stack(list(candidates.values()), axis=1)
    oracle_choice = losses.argmin(axis=1)
    oracle_loss = np.take_along_axis(losses, oracle_choice[:, None], axis=1).mean()
    choices = list(candidates)
    assert oracle_loss <= min(losses.mean(axis=0)) + 1e-12
    window_path = args.output / "window_deltas.csv"
    with window_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_window_1_based", "mse_C", *[f"delta_{name}" for _, name in sources],
                         "oracle_choice", "oracle_mse"])
        for i, chosen in enumerate(oracle_choice):
            writer.writerow([i + 1, base_test[i],
                             *[base_test[i] - candidates[name][i] for _, name in sources],
                             choices[chosen], losses[i, chosen]])

    report = {
        "device": adapter,
        "checkpoint_c": str(args.checkpoint.resolve()),
        "dataset": args.data,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "target": names[target],
        "evaluated_hours": [1, SourceCorrection.horizon],
        "train_windows": len(train[0]),
        "validation_windows": len(val[0]),
        "test_windows": len(base_test),
        "baseline_validation_mse": base_val,
        "baseline_test_mse": base_test.mean(),
        "fixed_source": fixed,
        "fixed_test_mse": candidates[fixed].mean(),
        "oracle_test_mse": oracle_loss,
        "oracle_choices": {name: int((oracle_choice == i).sum()) for i, name in enumerate(choices)},
        "sources": metrics,
    }
    summary = json.dumps(report, indent=2)
    (args.output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
