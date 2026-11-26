"""Evaluate frozen-C Ridge corrections and a learned top-1 source gate on ETTh1."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from train_etth1_per_target_corrector import (
    ROOT, ModelC, FrozenCWithCorrector, PerTargetLinearCorrector, acquire_directml_device,
    cache_split,
)

LOOKBACK = 512
HORIZON = 96
BLOCK = 24
CHANNEL_NAMES = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
BLOCKS = ("1-24", "25-48", "49-72", "73-96")
SOURCES = np.array([[s for s in range(len(CHANNEL_NAMES)) if s != t]
                    for t in range(len(CHANNEL_NAMES))])
RIDGE_ALPHAS = (0.1, 1, 10, 100, 1000, 10000, 100000)
GATE_ALPHAS = (0.1, 1, 10, 100, 1000, 10000)


@dataclass
class Split:
    tail: np.ndarray
    embedding: np.ndarray
    residual_norm: np.ndarray
    residual: np.ndarray
    scale: np.ndarray

    def design(self, channels, rows=slice(None)):
        values = self.embedding[rows][:, channels]
        return values.reshape(len(values), -1)


def load_splits(checkpoint, device):
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=LOOKBACK, label_len=0, pred_len=HORIZON, features="M",
                             target="OT", freq="h", embed="timeF", enc_in=len(CHANNEL_NAMES),
                             task_name="long_term_forecast", seasonal_patterns="Monthly",
                             batch_size=128, num_workers=0, augmentation_ratio=0, is_training=0)
    model = ModelC(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    pipeline = FrozenCWithCorrector(model, PerTargetLinearCorrector(96), 96).to(device).eval()
    cached = {name: cache_split(pipeline, config, name, device) for name in ("train", "val", "test")}
    normalizer = model.normalize_layer.cpu()
    splits = {}
    with torch.no_grad():
        for name, (tail, embedding, forecast, mean, stdev, truth) in cached.items():
            normalizer.mean, normalizer.stdev = mean, stdev
            prediction = normalizer(forecast, "denorm")
            normalized_truth = normalizer._normalize(truth)
            scale = stdev / (normalizer.affine_weight + normalizer.eps ** 2)
            splits[name] = Split(
                tail.numpy().astype(np.float64), embedding.numpy().astype(np.float64),
                (normalized_truth.double() - forecast.double()).transpose(1, 2).numpy(),
                (truth.double() - prediction.double()).transpose(1, 2).numpy(),
                scale.transpose(1, 2).numpy().astype(np.float64))
    return splits


def by_block(values):
    return values.reshape(*values.shape[:-1], len(BLOCKS), -1).mean(axis=-1)


def metrics(block_squared_errors):
    return {"mse_1_96": float(block_squared_errors.mean()),
            "mse_24h": dict(zip(BLOCKS, block_squared_errors.mean(axis=(0, 1)).tolist()))}


def choose_ridges(x_train, y_train, x_validation, y_validation, scale_validation):
    """Fit normalized residuals and choose separate alphas by benchmark MSE."""
    validation_mse = []
    estimators = []
    for alpha in RIDGE_ALPHAS:
        estimator = Ridge(alpha=alpha, solver="cholesky").fit(x_train, y_train)
        delta = estimator.predict(x_validation) * scale_validation
        validation_mse.append(by_block(np.square(y_validation - delta)).mean(axis=0))
        estimators.append(estimator)
    validation_mse = np.asarray(validation_mse)
    best = validation_mse.argmin(axis=0)
    return estimators, best, validation_mse[best, np.arange(len(best))]


def combine_ridges(estimators, chosen, design, block_size=BLOCK):
    result = np.empty((len(design), len(chosen) * block_size))
    for option in np.unique(chosen):
        columns = np.repeat(chosen == option, block_size)
        result[:, columns] = estimators[option].predict(design)[:, columns]
    return result


def fit_sources(splits, target, channels, train_rows=slice(None), validation_rows=slice(None),
                validation_split="val"):
    train, validation = splits["train"], splits[validation_split]
    return choose_ridges(train.design(channels, train_rows), train.residual_norm[train_rows, target],
                         validation.design(channels, validation_rows),
                         validation.residual[validation_rows, target],
                         validation.scale[validation_rows, target])


def delta_gain(data, target, correction, rows=slice(None)):
    residual = data.residual[rows, target]
    corrected = residual - data.scale[rows, target] * correction
    return by_block(np.square(residual) - np.square(corrected))


def make_gains(splits):
    """Fit all-source and single-source references, then refit validation-filtered sets."""
    base = {key: by_block(np.square(splits[key].residual)) for key in ("val", "test")}
    all_errors = {key: errors.copy() for key, errors in base.items()}
    static_errors = {key: errors.copy() for key, errors in base.items()}
    gains = {key: np.empty((len(errors), len(CHANNEL_NAMES), SOURCES.shape[1], len(BLOCKS)))
             for key, errors in base.items()}
    source_report = {}
    for target, sources in enumerate(SOURCES):
        all_models, all_selected, _ = fit_sources(splits, target, sources)
        for key in gains:
            correction = combine_ridges(all_models, all_selected, splits[key].design(sources))
            all_errors[key][:, target] -= delta_gain(splits[key], target, correction)
        chosen_sources = [[] for _ in BLOCKS]
        individual = {}
        val_baseline = base["val"][:, target].mean(axis=0)
        for source_slot, source in enumerate(sources):
            channels = [source]
            models, chosen, val_mse = fit_sources(splits, target, channels)
            individual[CHANNEL_NAMES[source]] = {
                "alpha_by_block": dict(zip(BLOCKS, [RIDGE_ALPHAS[i] for i in chosen])),
                "val_gain_by_block": dict(zip(BLOCKS, (val_baseline - val_mse).tolist())),
            }
            for block, keep in enumerate(val_mse < val_baseline):
                if keep:
                    chosen_sources[block].append(int(source))
            for key in gains:
                correction = combine_ridges(models, chosen, splits[key].design(channels))
                gains[key][:, target, source_slot] = delta_gain(splits[key], target, correction)
        # Cache identical source sets shared by multiple blocks for the same target.
        for channels in dict.fromkeys(map(tuple, chosen_sources)):
            if not channels:
                continue
            models, chosen, _ = fit_sources(splits, target, list(channels))
            blocks = [i for i, selected in enumerate(chosen_sources) if tuple(selected) == channels]
            for key in gains:
                correction = combine_ridges(models, chosen, splits[key].design(list(channels)))
                gains_by_block = delta_gain(splits[key], target, correction)
                static_errors[key][:, target, blocks] -= gains_by_block[:, blocks]
        source_report[CHANNEL_NAMES[target]] = {
            "all_alpha_by_block": dict(zip(BLOCKS, [RIDGE_ALPHAS[i] for i in all_selected])),
            "selected_by_block": {
                block: [CHANNEL_NAMES[source] for source in selected]
                for block, selected in zip(BLOCKS, chosen_sources)
            },
            "single_sources": individual,
        }
        print(f"Test 1 target {CHANNEL_NAMES[target]} done", flush=True)
    summary = {}
    for key, errors in base.items():
        oracle_gain = np.maximum(0, gains[key].max(axis=2))
        summary[key] = {
            "C": metrics(errors),
            "Ridge_all": metrics(all_errors[key]),
            "Ridge_causal": metrics(static_errors[key]),
            "Oracle_top1": {**metrics(errors - oracle_gain),
                            "source_use_pct": float(100 * (oracle_gain > 0).mean())},
        }
    return summary, source_report, base, gains


def outside_purge(indices, holdout, purge):
    return indices[(indices < holdout[0] - purge) | (indices > holdout[-1] + purge)]


def cross_fit_gains(splits, folds):
    """Fit each fold with its own purged inner validation to select Ridge penalties."""
    train = splits["train"]
    indices = np.arange(len(train.tail))
    purge = LOOKBACK + HORIZON - 1
    gains = np.empty((len(indices), len(CHANNEL_NAMES), SOURCES.shape[1], len(BLOCKS)))
    fold_ids = np.empty(len(indices), dtype=np.int8)
    audit = []
    for fold, holdout in enumerate(np.array_split(indices, folds)):
        fit_rows = outside_purge(indices, holdout, purge)
        segments = np.split(fit_rows, np.flatnonzero(np.diff(fit_rows) != 1) + 1)
        longest = max(segments, key=len)
        inner_val = longest[-(len(longest) // 5):]
        inner_fit = outside_purge(fit_rows, inner_val, purge)
        for target, sources in enumerate(SOURCES):
            for slot, source in enumerate(sources):
                channels = [source]
                _, chosen, _ = fit_sources(splits, target, channels, inner_fit, inner_val, "train")
                estimators = [None] * len(RIDGE_ALPHAS)
                design = train.design(channels, fit_rows)
                labels = train.residual_norm[fit_rows, target]
                for option in np.unique(chosen):
                    estimators[option] = Ridge(alpha=RIDGE_ALPHAS[option], solver="cholesky").fit(
                        design, labels)
                correction = combine_ridges(estimators, chosen, train.design(channels, holdout))
                gains[holdout, target, slot] = delta_gain(train, target, correction, holdout)
        fold_ids[holdout] = fold
        audit.append({"fold": fold + 1, "oof_range": [int(holdout[0]), int(holdout[-1])],
                      "oof_windows": len(holdout), "train_windows": len(fit_rows),
                      "inner_train_windows": len(inner_fit), "inner_val_windows": len(inner_val)})
        print(f"Test 2 OOF fold {fold + 1}/{folds} done", flush=True)
    return gains, fold_ids, audit


def time_features(tail):
    centered = tail - tail.mean(axis=-1, keepdims=True)
    variability = centered.std(axis=-1)
    mid = tail.shape[-1] // 2
    slope = tail[..., mid:].mean(axis=-1) - tail[..., :mid].mean(axis=-1)
    power = np.abs(np.fft.rfft(centered, axis=-1)) ** 2
    # Frequency bins 1–4 are nonzero frequencies with periods of at least 24 hours.
    energy_ratio = np.log((power[..., 1:5].sum(axis=-1) + 1e-12)
                          / (power[..., 5:].sum(axis=-1) + 1e-12))
    channel_features = np.stack((variability, slope, energy_ratio), axis=-1)
    target_features = np.broadcast_to(channel_features[:, :, None, :],
                                     (len(tail), *SOURCES.shape, channel_features.shape[-1]))
    source_features = channel_features[:, SOURCES]
    cov = (centered[:, :, None, :] * centered[:, SOURCES]).mean(axis=-1)
    scale = variability[:, :, None] * variability[:, SOURCES]
    corr = np.divide(cov, scale, out=np.zeros_like(cov), where=scale > 0)
    return np.concatenate((target_features, source_features, corr[..., None]), axis=-1)


def predict_gains(features, gains_train, gains_val):
    """Fit one Ridge per ordered pair with four outputs and tune one penalty on validation."""
    pred_val = np.empty((len(GATE_ALPHAS), *gains_val.shape))
    test_estimators = {}
    for target in range(len(CHANNEL_NAMES)):
        for source in range(SOURCES.shape[1]):
            train = features["train"][:, target, source]
            scaler = StandardScaler().fit(train)
            train = scaler.transform(train)
            val = scaler.transform(features["val"][:, target, source])
            models = [Ridge(alpha=a, solver="cholesky").fit(train, gains_train[:, target, source])
                      for a in GATE_ALPHAS]
            for idx, model in enumerate(models):
                pred_val[idx, :, target, source] = model.predict(val)
            test_estimators[target, source] = scaler, models
    val_mse = np.square(pred_val - gains_val).mean(axis=(1, 2, 3, 4))
    best = int(val_mse.argmin())
    pred_test = np.empty((len(features["test"]), *gains_val.shape[1:]))
    for (target, source), (scaler, models) in test_estimators.items():
        test = scaler.transform(features["test"][:, target, source])
        pred_test[:, target, source] = models[best].predict(test)
    return pred_val[best], pred_test, GATE_ALPHAS[best], dict(zip(map(str, GATE_ALPHAS), val_mse.tolist()))


def scores(estimated, observed):
    predicted = estimated.ravel()
    truth = observed.ravel()
    return {"auroc": float(roc_auc_score(truth > 0, predicted)),
            "spearman": float(spearmanr(predicted, truth).statistic),
            "positive_rate_pct": float(100 * (truth > 0).mean()),
            "pair_blocks": len(truth)}


def winning_gains(estimated, observed):
    choices = estimated.argmax(axis=2, keepdims=True)
    winning = np.take_along_axis(observed, choices, axis=2).squeeze(2)
    return estimated.max(axis=2), winning


def run_gate(splits, base, gains, output, folds):
    oof, fold_ids, audit = cross_fit_gains(splits, folds)
    np.savez_compressed(output / "oof_gains.npz", delta_true=oof, fold_id=fold_ids,
                        source_index=SOURCES, block_hours=np.array([[1, 24], [25, 48], [49, 72], [73, 96]]))
    features = {key: time_features(data.tail) for key, data in splits.items()}
    val_pred, test_pred, alpha, grid = predict_gains(features, oof, gains["val"])
    val_estimate, val_gain = winning_gains(val_pred, gains["val"])
    thresholds = np.unique(np.r_[0.0, np.maximum(0, np.quantile(val_estimate, np.linspace(0, 1, 101)))])
    # In ties prefer the higher threshold, which selects fewer sources.
    tau = min(thresholds, key=lambda t: ((base["val"] - np.where(val_estimate > t, val_gain, 0)).mean(), -t))
    test_estimate, test_gain = winning_gains(test_pred, gains["test"])
    return {
        "oof_folds": audit,
        "purge_windows_on_each_side": LOOKBACK + HORIZON - 1,
        "alpha": alpha,
        "delta_val_mse_grid": grid,
        "threshold": float(tau),
        "features": ["std", "half_window_mean_difference", "log_fft_low_to_high_energy", "local_pair_correlation"],
        "test_quality": {
            "overall": scores(test_pred, gains["test"]),
            "by_block": {label: scores(test_pred[..., i], gains["test"][..., i])
                         for i, label in enumerate(BLOCKS)},
        },
        "val": {**metrics(base["val"] - np.where(val_estimate > tau, val_gain, 0)),
                "source_use_pct": float(100 * (val_estimate > tau).mean())},
        "test": {**metrics(base["test"] - np.where(test_estimate > tau, test_gain, 0)),
                 "source_use_pct": float(100 * (test_estimate > tau).mean())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--min-oracle-gain-pct", type=float, default=1.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    print(f"C inference: {adapter}; Ridge and gate: CPU", flush=True)
    splits = load_splits(args.checkpoint, device)
    with threadpool_limits(limits=2):
        test1, source_report, base, gains = make_gains(splits)
        test = test1["test"]
        oracle_mse = test["Oracle_top1"]["mse_1_96"]
        improvement = {key: 100 * (1 - oracle_mse / test[key]["mse_1_96"]) for key in ("C", "Ridge_all")}
        run_test2 = all(value >= args.min_oracle_gain_pct for value in improvement.values())
        report = {
            "checkpoint": str(args.checkpoint), "c_backend": adapter, "fit_backend": "CPU",
            "windows": {key: len(value.tail) for key, value in splits.items()},
            "correction_input": "frozen C 16d embedding; six off-diagonal candidate sources",
            "ridge_fit_space": "RevIN-normalized residual", "benchmark_space": "after inverse RevIN",
            "ridge_alpha_grid": list(RIDGE_ALPHAS),
            "oracle_test2_gate": {"min_relative_gain_pct": args.min_oracle_gain_pct,
                                  "measured_relative_gain_pct": improvement, "passed": run_test2},
            "test1": test1, "static_and_single_source_audit": source_report,
        }

        def save():
            (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")

        save()
        print(json.dumps(test, indent=2), flush=True)
        print(f"Test 2 gate passed: {run_test2}; Oracle improvements: {improvement}", flush=True)
        if run_test2:
            report["test2"] = run_gate(splits, base, gains, args.output, folds=5)
            gate_mse = report["test2"]["test"]["mse_1_96"]
            report["test2"]["test_mse_improvement_pct"] = {
                key: float(100 * (1 - gate_mse / test[key]["mse_1_96"])) for key in ("C", "Ridge_all")}
            save()
            print(json.dumps(report["test2"], indent=2), flush=True)


if __name__ == "__main__":
    main()

