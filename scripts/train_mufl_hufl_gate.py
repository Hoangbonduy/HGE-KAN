"""Fit Linear and Spline-KAN selectors for the frozen HUFL -> MUFL correction."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from models.HGE_KAN_C import Model as ForecastC, SplineLinear
from models.HGE_KAN_source import SourceCorrection
from scripts.train_mufl_sources import baseline_errors, collect, pair_loader
from utils.directml import PrimitiveAdam, acquire_directml_device, show_fallback_warnings

HORIZON = SourceCorrection.horizon
RECENT_WINDOWS = 96
FEATURE_NAMES = ("pearson_96h", "correction_rms", "recent_realized_delta")


def replay(data, source, target, gamma, branch, device):
    histories = data[0].numpy()
    pair = histories[:, [source, target]].astype(np.float64) / gamma[None, :, None]
    centered = pair - pair.mean(axis=-1, keepdims=True)
    source_history, target_history = centered[:, 0], centered[:, 1]
    dot = (source_history * target_history).sum(axis=-1)
    norm_product = np.linalg.norm(source_history, axis=-1) * np.linalg.norm(target_history, axis=-1)
    correlation = np.divide(dot, norm_product, out=np.zeros_like(dot), where=norm_product > 0)
    rms, active_errors = [], []
    with torch.no_grad():
        for batch in pair_loader(data, source, target, 128):
            src, dst, base, scale, actual = (tensor.to(device) for tensor in batch)
            correction = scale * branch(src, dst)
            rms.append(correction.square().mean(dim=-1).sqrt().cpu().numpy())
            active_errors.append((actual - (base + correction)).square().mean(dim=-1).cpu().numpy())
    base_errors = baseline_errors(data)
    active_errors = np.concatenate(active_errors).astype(np.float64)
    return correlation, np.concatenate(rms), base_errors, active_errors


def recent_realized_delta(origins, deltas):
    # At origin t, truth is known through t-1. A window at u has matured if u+24 <= t.
    end = np.searchsorted(origins + HORIZON, origins, side="right")
    start = np.maximum(0, end - RECENT_WINDOWS)
    indices = np.flatnonzero(end)
    if np.any(origins[end[indices] - 1] + HORIZON > origins[indices]):
        raise AssertionError("A recent gain used an unfinished window.")
    prefix = np.r_[0., np.cumsum(deltas, dtype=np.float64)]
    sums = prefix[end] - prefix[start]
    counts = end - start
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def fit(layer_type, validation_x, validation_y, device, steps):
    model = layer_type(validation_x.shape[1], 1).to(device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = PrimitiveAdam(model.parameters(), lr=0.01)
    x = torch.as_tensor(validation_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(validation_y, dtype=torch.float32, device=device)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (model(x).squeeze(-1) - y).square().mean()
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite training loss for the selector.")
    return model.eval()


def predict(model, features, mean, std, device):
    with torch.no_grad():
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        return model(x).squeeze(-1).cpu().numpy().astype(np.float64) * std + mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-c", type=Path, required=True)
    parser.add_argument("--checkpoint-hufl", type=Path, required=True)
    parser.add_argument("--saved-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    config = SimpleNamespace(
        data="ETTh1", data_path="ETTh1.csv", root_path=str(REPO / "dataset"),
        seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
        features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
        enc_in=7, batch_size=32, num_workers=0, augmentation_ratio=0, is_training=0,
    )
    with (Path(config.root_path) / config.data_path).open(newline="", encoding="utf-8") as handle:
        channels = next(csv.reader(handle))[1:]
    source, target = channels.index("HUFL"), channels.index("MUFL")
    device, adapter = acquire_directml_device(args.gpu)
    show_fallback_warnings()
    print(f"Use GPU: DirectML ({adapter}), device={device}", flush=True)

    baseline = ForecastC(config)
    baseline.load_state_dict(torch.load(args.checkpoint_c, map_location="cpu", weights_only=True))
    gamma = baseline.normalize_layer.affine_weight.detach().numpy()[[source, target]].astype(np.float64)
    if np.any(gamma == 0):
        raise ValueError("Cannot recover Pearson correlation from a zero RevIN affine scale.")
    baseline.to(device).requires_grad_(False).eval()
    branch = SourceCorrection()
    branch.load_state_dict(torch.load(args.checkpoint_hufl, map_location="cpu", weights_only=True))
    branch.to(device).requires_grad_(False).eval()

    replayed = []
    for split in ("train", "val", "test"):
        data = collect(config, baseline, split, target, device)
        replayed.append(replay(data, source, target, gamma, branch, device))
    corr, rms, errors_c, errors_hufl = (np.concatenate(items) for items in zip(*replayed))
    train_count, val_count, test_count = (len(split[0]) for split in replayed)
    validation = slice(train_count, train_count + val_count)
    test = slice(train_count + val_count, None)

    # ETTh1's chronological split boundaries are defined by Dataset_ETT_hour.
    starts = (config.seq_len, 12 * 30 * 24, 16 * 30 * 24)
    origins = np.concatenate([
        start + np.arange(count)
        for start, count in zip(starts, (train_count, val_count, test_count))
    ])
    if not np.all(np.diff(origins) > 0):
        raise AssertionError("Forecast origins must be chronological across all splits.")
    delta = errors_c - errors_hufl
    with args.saved_test.open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    if [int(row["test_window_1_based"]) for row in saved] != list(range(1, test_count + 1)):
        raise ValueError("Saved test windows are missing or out of order.")
    saved_c = np.array([float(row["mse_C"]) for row in saved])
    saved_delta = np.array([float(row["delta_HUFL"]) for row in saved])
    np.testing.assert_allclose(errors_c[test], saved_c, atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(delta[test], saved_delta, atol=2e-6, rtol=1e-6)
    # Score the exact candidates from the previous experiment.
    delta[test] = saved_delta
    recent = recent_realized_delta(origins, delta)
    features = np.column_stack((corr, rms, recent))
    feature_mean = features[validation].mean(axis=0)
    feature_std = features[validation].std(axis=0)
    target_mean = delta[validation].mean()
    target_std = delta[validation].std()
    if not np.all(feature_std > 0) or target_std <= 0:
        raise ValueError("Expected variation in all validation features and gains.")
    scaled = (features - feature_mean) / feature_std
    validation_y = (delta[validation] - target_mean) / target_std
    saved_hufl = saved_c - saved_delta
    summary = {
        "device": adapter,
        "dataset": config.data,
        "seq_len": config.seq_len,
        "pred_len": config.pred_len,
        "hours": [1, HORIZON],
        "source": "HUFL",
        "target": "MUFL",
        "validation_windows": val_count,
        "test_windows": test_count,
        "features": list(FEATURE_NAMES),
        "trailing_completed_windows": RECENT_WINDOWS,
        "training_steps": args.steps,
        "mse_c": saved_c.mean(),
        "mse_hufl_fixed": saved_hufl.mean(),
        "mse_oracle_two_choices": np.minimum(saved_c, saved_hufl).mean(),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    forecasts = {}
    for name, layer in (("linear", nn.Linear), ("spline_kan", SplineLinear)):
        model = fit(layer, scaled[validation], validation_y, device, args.steps)
        val_gain = predict(model, scaled[validation], target_mean, target_std, device)
        test_gain = predict(model, scaled[test], target_mean, target_std, device)
        on = test_gain > 0
        score = np.where(on, saved_hufl, saved_c)
        forecasts[name] = (test_gain, on, score)
        summary[name] = {
            "validation_delta_mse": np.square(val_gain - delta[validation]).mean(),
            "test_delta_mse": np.square(test_gain - saved_delta).mean(),
            "test_forecast_mse": score.mean(),
            "hufl_windows": int(on.sum()),
            "relative_mse_reduction_vs_fixed": 1 - score.mean() / saved_hufl.mean(),
        }
        state = {key: value.cpu() for key, value in model.state_dict().items()}
        torch.save({
            "state_dict": state, "feature_names": list(FEATURE_NAMES),
            "feature_mean": feature_mean.tolist(), "feature_std": feature_std.tolist(),
            "target_mean": float(target_mean), "target_std": float(target_std),
        }, args.output / f"{name}.pth")

    with (args.output / "test_windows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_window_1_based", *FEATURE_NAMES, "delta_HUFL", "mse_C", "mse_C_plus_HUFL",
                         "linear_gain", "linear_uses_HUFL", "mse_linear", "spline_kan_gain",
                         "spline_kan_uses_HUFL", "mse_spline_kan"])
        for i, row in enumerate(features[test]):
            writer.writerow([i + 1, *row, saved_delta[i], saved_c[i], saved_hufl[i],
                             *[values[i].item() for values in forecasts["linear"]],
                             *[values[i].item() for values in forecasts["spline_kan"]]])
    text = json.dumps(summary, indent=2)
    (args.output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
