"""Compare causal features for selecting one frozen source correction on ETTh1."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from data_provider.data_factory import data_provider
from models.HGE_KAN_RouterGate import Model
from utils.directml import acquire_directml_device, show_fallback_warnings

HORIZON = 24
LAGS = range(1, 7)
VARIANTS = ("A_MA8", "B_lag24", "C_lag24_and_lag96")


def lag_features(history, hours, target_ids, sources):
    changes = np.diff(history[..., -hours:].astype(np.float64), axis=-1)
    values = []
    for lag in LAGS:
        earlier = changes[..., :-lag]
        later = changes[..., lag:]
        earlier = earlier - earlier.mean(axis=-1, keepdims=True)
        later = later - later.mean(axis=-1, keepdims=True)
        dot = np.einsum("bit,bjt->bij", later, earlier)
        scale = np.linalg.norm(later, axis=-1)[..., None] * np.linalg.norm(earlier, axis=-1)[:, None]
        correlation = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0)
        values.append(correlation[:, target_ids, sources])
    return np.stack(values, axis=-1)


def collect(config, model, device, split, sources):
    dataset, _ = data_provider(config, split)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    target_ids = np.arange(config.enc_in)[:, None]
    source_columns = [torch.from_numpy(column.copy()).to(device) for column in sources.T]
    features = {name: [] for name in VARIANTS}
    train_label = []
    branch = model.source_correction
    with torch.no_grad():
        for x, y, _, _ in loader:
            x = x.float()
            normalized = model.normalized_history(x.to(device))
            history = normalized[..., -branch.history_len:]
            activity = (history - branch.causal_moving_average(history)).abs().mean(dim=-1).cpu().numpy()
            target_activity = np.broadcast_to(activity[..., None], (len(x), *sources.shape))
            lag24 = lag_features(x.transpose(1, 2).numpy(), 24, target_ids, sources)
            lag96 = lag_features(x.transpose(1, 2).numpy(), 96, target_ids, sources)
            features["A_MA8"].append(np.stack((activity[:, sources], target_activity), axis=-1))
            features["B_lag24"].append(lag24)
            features["C_lag24_and_lag96"].append(np.concatenate((lag24, lag96), axis=-1))
            if split == "train":
                forecast, _ = model.normalized_forecast_with_embedding(normalized)
                norm = model.normalize_layer
                base = norm(forecast.transpose(1, 2), "denorm")[:, :HORIZON]
                scale = norm.stdev / (norm.affine_weight + norm.eps * norm.eps)
                actual = y[:, :HORIZON].float().numpy().astype(np.float64)
                base_error = np.square(actual - base.cpu().numpy()).mean(axis=1)
                gains = []
                for ids in source_columns:
                    correction = branch(history.index_select(1, ids), history).transpose(1, 2)
                    candidate = (base + scale * correction).cpu().numpy()
                    gains.append(base_error - np.square(actual - candidate).mean(axis=1))
                train_label.append(np.stack(gains, axis=-1))
    return {k: np.concatenate(v) for k, v in features.items()}, train_label


def fit(features, delta):
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    y = delta.reshape(-1)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    if not np.all(std > 0) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite, nonconstant features and finite target gains.")
    design = np.column_stack((np.ones(len(x)), (x - mean) / std))
    weight, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return mean, std, weight


def measure(features, parameters, source_ids, mse_c, delta):
    mean, std, weight = parameters
    gain = weight[0] + ((features - mean) / std) @ weight[1:]
    best = gain.argmax(axis=-1)
    use_source = np.take_along_axis(gain, best[..., None], axis=-1)[..., 0] > 0
    selected_gain = np.where(use_source, np.take_along_axis(delta, best[..., None], axis=-1)[..., 0], 0)
    choices = np.where(use_source, source_ids[np.arange(source_ids.shape[0]), best], -1)
    mse = float((mse_c - selected_gain).mean())
    return {"mse": mse, "source_use_percent": 100 * float(use_source.mean()),
            "gain_prediction_mse": float(np.square(gain - delta).mean())}, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--oracle-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    report = json.loads((args.oracle_dir / "summary.json").read_text(encoding="utf-8"))
    if Path(report["checkpoint"]).resolve() != args.checkpoint.resolve():
        raise ValueError("Use the checkpoint that produced the saved candidate errors.")
    if report["val"]["all_sources_reduction_percent"] < report["oracle_validation_threshold_percent"]:
        raise ValueError("The validation oracle did not clear the experiment threshold.")

    config = SimpleNamespace(
        data="ETTh1", data_path="ETTh1.csv", root_path=str(REPO / "dataset"),
        seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
        features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
        enc_in=7, batch_size=64, num_workers=0, augmentation_ratio=0, is_training=0,
        inverse=False, hourly_source_gate=False, volatility_source_input=True,
    )
    device, adapter = acquire_directml_device(args.gpu)
    show_fallback_warnings()
    print(f"Frozen forecasts on DirectML ({adapter}); gate fitted by least squares.", flush=True)
    model = Model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    sources = model.source_indices[:, :-1].numpy()
    model.to(device).requires_grad_(False).eval()
    train, labels = collect(config, model, device, "train", sources)
    delta = np.concatenate(labels)
    params = {key: fit(train[key], delta) for key in VARIANTS}
    results = {"train_windows": len(delta), "source_indices": sources.tolist(), "fits": {}}
    for key, (mean, std, weight) in params.items():
        results["fits"][key] = {"mean": mean.tolist(), "std": std.tolist(), "weights": weight.tolist()}

    decisions = {}
    for split in ("val", "test"):
        features, _ = collect(config, model, device, split, sources)
        with np.load(args.oracle_dir / f"{split}_deltas.npz") as saved:
            np.testing.assert_array_equal(sources, saved["source_indices"])
            delta, mse_c = saved["delta"], saved["mse_c"]
        results[split] = {"windows": len(delta)}
        for key in VARIANTS:
            assert features[key].shape[:3] == delta.shape
            result, choices = measure(features[key], params[key], sources, mse_c, delta)
            assert np.all(choices != np.arange(config.enc_in))
            assert result["mse"] >= report[split]["mse_best_of_all_sources_and_c"] - 1e-12
            results[split][key] = result
            decisions[f"{split}_{key}"] = choices
    np.savez_compressed(args.oracle_dir / "gate_decisions.npz", **decisions)
    text = json.dumps(results, indent=2)
    (args.oracle_dir / "gate_comparison.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps({split: results[split] for split in ("val", "test")}, indent=2))


if __name__ == "__main__":
    main()
