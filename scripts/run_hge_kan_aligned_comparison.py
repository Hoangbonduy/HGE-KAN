"""Compare cross heads with Ridge and MSE in the post-RevIN StandardScaler space."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
from torch.utils.data import TensorDataset

from layers.BandGate import HGE_KAN_TAU, make_hge_kan_gate
from models.HGE_KAN import Model
from run_etth1_2c_step2_ridge import BANDS
from run_etth1_2c_test2_kfold import blocked_folds
from run_etth1_2c_test3_band_gate import SEEDS, initialize_utility
from run_etth1_2c_test3_cosine import train_cosine
from run_etth1_2c_test3_local_gate import normalize_targets
from run_etth1_ridge_oracle_96 import SOURCES
from train_etth1_3layers import ROOT, acquire_directml_device, data_provider, loader, show_fallback_warnings, snapshot

ALPHA_METHOD = "log_alpha_bounded_brent_svd"
RELATIVE_ALPHA_BOUNDS = (1e-3, 1e5)
VARIANTS = ("KAN-supervised", "KAN-no-delta")
TRAINING = SimpleNamespace(cross_lr=0.003, utility_lr=1e-5, beta=0.1)
EPOCHS = 40


@dataclass
class ResidualData:
    bands: tuple
    residual: np.ndarray  # [window, target, step] after inverse RevIN
    sigma: np.ndarray     # [window, target, 1]

    def design(self, target, pairs):
        # Sigma belongs to the target, even when the bottleneck belongs to another channel.
        features = np.concatenate([self.bands[band][:, source] for source, band in pairs], axis=1)
        return features.astype(np.float64) * self.sigma[:, target]


@torch.no_grad()
def extract(backbone, batches, device):
    columns = []
    for x, y, *_ in batches:
        base, low, high, sigma = backbone.forecast_with_bottlenecks(x.float().to(device))
        columns.append((low.cpu(), high.cpu(), (y.float() - base.cpu()).transpose(1, 2),
                        sigma.cpu().transpose(1, 2)))
    low, high, residual, sigma = (torch.cat(column).numpy() for column in zip(*columns))
    return ResidualData((low, high), residual, sigma)


@dataclass
class RidgeProfile:
    singular: np.ndarray
    baseline_sse: float
    linear: np.ndarray
    quadratic: np.ndarray

    def sse(self, log_alpha):
        shrinkage = self.singular / (np.square(self.singular) + math.exp(log_alpha))
        return self.baseline_sse - 2 * (shrinkage @ self.linear) + shrinkage @ self.quadratic @ shrinkage


@dataclass
class RidgeBasis:
    singular: np.ndarray
    right: np.ndarray
    projected_train: np.ndarray

    @classmethod
    def fit(cls, x, y):
        left, singular, vt = np.linalg.svd(x, full_matrices=False)
        return cls(singular, vt.T, left.T @ y)

    def profile(self, x_val, y_val, columns=slice(None)):
        a = x_val @ self.right
        b = self.projected_train[:, columns]
        return RidgeProfile(
            self.singular,
            float(np.square(y_val).sum()),
            (b * (a.T @ y_val)).sum(axis=1),
            (a.T @ a) * (b @ b.T),
        )

    def weights(self, alpha):
        # alpha may be scalar or one value per forecast step.
        singular = self.singular[:, None]
        return self.right @ (singular / (np.square(singular) + alpha) * self.projected_train)


def optimize_alpha(profiles, value_count, fixed_sse=0.0):
    singular = np.concatenate([profile.singular for profile in profiles]) if profiles else np.zeros(1)
    energy = float(np.square(singular).mean())
    # With a zero design the objective is constant and all coefficients are zero.
    if energy == 0:
        return 1.0, {"val_mse": (fixed_sse + sum(p.baseline_sse for p in profiles)) / value_count,
                     "bounds": None, "evaluations": 0, "at_bound": False, "flat_design": True}

    alpha_bounds = tuple(factor * energy for factor in RELATIVE_ALPHA_BOUNDS)
    lower, upper = map(math.log, alpha_bounds)

    def objective(log_alpha):
        return (fixed_sse + sum(profile.sse(log_alpha) for profile in profiles)) / value_count

    result = minimize_scalar(objective, method="bounded", bounds=(lower, upper),
                             options={"xatol": 1e-6})
    if not result.success:
        raise RuntimeError(f"Brent Ridge optimization failed: {result.message}")
    candidates = [(lower, objective(lower)), (result.x, result.fun), (upper, objective(upper))]
    optimum, value = min(candidates, key=lambda candidate: candidate[1])
    alpha = math.exp(optimum)
    return alpha, {"val_mse": float(value), "bounds": list(alpha_bounds),
                   "evaluations": int(result.nfev) + 2, "at_bound": optimum in (lower, upper)}


def empirical_gains(train, blocks):
    n, channels, horizon = train.residual.shape
    width = horizon // blocks
    splits = tuple(blocked_folds(n, purge=horizon))
    gains = np.zeros((len(splits), channels, channels, len(BANDS), blocks))
    for fold, (held, fit, inner_fit, inner_val) in enumerate(splits):
        for target, sources in enumerate(SOURCES):
            y = train.residual[:, target].astype(np.float64)
            for source in sources:
                for band in range(len(BANDS)):
                    x = train.design(target, [(source, band)])
                    x_val, y_val = x[inner_val], y[inner_val]
                    inner = RidgeBasis.fit(x[inner_fit], y[inner_fit])
                    # Share A and its Gram matrix across the four inner validation blocks.
                    a = x_val @ inner.right
                    gram = a.T @ a
                    chosen = []
                    for block in range(blocks):
                        cols = slice(block * width, (block + 1) * width)
                        b = inner.projected_train[:, cols]
                        residual = y_val[:, cols]
                        profile = RidgeProfile(inner.singular, float(np.square(residual).sum()),
                                               (b * (a.T @ residual)).sum(axis=1), gram * (b @ b.T))
                        alpha, _ = optimize_alpha([profile], residual.size)
                        chosen.append(alpha)
                    held_basis = RidgeBasis.fit(x[fit], y[fit])
                    correction = x[held] @ held_basis.weights(np.repeat(chosen, width))
                    gain = np.square(y[held]) - np.square(y[held] - correction)
                    gains[fold, target, source, band] = gain.reshape(len(held), blocks, width).mean(axis=(0, 2))
        print(f"OOF fold {fold + 1}/{len(splits)} complete (purge={horizon})", flush=True)
    return gains


def select_alpha(train, val, mask):
    horizon = train.residual.shape[-1]
    blocks = mask.shape[-1]
    width = horizon // blocks
    profiles = []
    fixed_sse = 0.0
    for target, sources in enumerate(SOURCES):
        groups = {}
        for block in range(blocks):
            pairs = tuple((source, band) for source in sources for band in range(len(BANDS))
                          if mask[target, source, band, block])
            groups.setdefault(pairs, []).extend(range(block * width, (block + 1) * width))
        for pairs, columns in groups.items():
            y_val = val.residual[:, target][:, columns].astype(np.float64)
            if not pairs:
                fixed_sse += float(np.square(y_val).sum())
                continue
            y = train.residual[:, target][:, columns].astype(np.float64)
            basis = RidgeBasis.fit(train.design(target, pairs), y)
            profiles.append(basis.profile(val.design(target, pairs), y_val))
    return optimize_alpha(profiles, val.residual.size, fixed_sse)


def save_checkpoint(model, path):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        torch.save(snapshot(model), temporary)
        temporary.replace(path)


def load_or_compute_labels(train, blocks, labels_path):
    if labels_path.is_file():
        with np.load(labels_path, allow_pickle=False) as saved:
            return saved["delta_emp"]
    fold_gains = empirical_gains(train, blocks)
    gains = fold_gains.mean(axis=0)
    with TemporaryDirectory(dir=labels_path.parent) as directory:
        temporary = Path(directory) / labels_path.name
        np.savez_compressed(temporary, fold_delta_emp=fold_gains, delta_emp=gains)
        temporary.replace(labels_path)
    return gains


def supervision(labels):
    pairs = np.arange(len(SOURCES))[:, None], SOURCES
    targets, mask, _ = normalize_targets(labels[pairs], labels[pairs] > 0)
    return targets, mask


def training_tensors(train):
    return TensorDataset(*(torch.from_numpy(z[:, SOURCES]) for z in train.bands),
                         torch.from_numpy(train.residual), torch.from_numpy(train.sigma))


def fit_cross_head(tensors, targets, mask, alpha, block_size, batch_size, seed, device, path, label,
                   *, report_epoch=None, val_data=None, patience=None):
    torch.manual_seed(seed)
    gate = make_hge_kan_gate(block_size, fixed_mask=mask.float() if mask is not None else None)
    # Local normalization can produce large negative labels in nearly closed groups.
    initialize_utility(gate, targets, atol=1e-4)
    validate = None
    if val_data is not None:
        inference_gate = make_hge_kan_gate(block_size).to(device).eval()

        def validate(trained_gate):
            state = trained_gate.state_dict()
            state.pop("fixed_mask", None)
            inference_gate.load_state_dict(state)
            return test_gate(inference_gate, val_data, device, batch_size)["mse"]

    train_cosine(gate.to(device), tensors, targets, alpha, EPOCHS, batch_size,
                 seed, device, TRAINING, f"{label} seed={seed}", report_epoch=report_epoch,
                 loss_after_inverse=True, validate=validate, patience=patience)
    save_checkpoint(gate, path)


def mse_summary(error, blocks):
    squared = np.square(error)
    return {"mse": float(squared.mean()), "mae": float(np.abs(error).mean()),
            "mse_by_block": squared.reshape(*squared.shape[:-1], blocks, -1).mean(axis=(0, 1, 3)).tolist()}


@torch.no_grad()
def test_gate(model, data, device, batch_size):
    corrections = []
    for start in range(0, len(data.residual), batch_size):
        rows = slice(start, start + batch_size)
        bands = [torch.from_numpy(features[rows]).to(device) for features in data.bands]
        sigma = torch.from_numpy(data.sigma[rows].transpose(0, 2, 1)).to(device)
        correction = model.forward_from_bottlenecks(*bands) * sigma
        corrections.append(correction.transpose(1, 2).cpu().numpy())
    delta = np.concatenate(corrections).astype(np.float64)
    metrics = mse_summary(data.residual.astype(np.float64) - delta, model.blocks)
    weights = model.weights().cpu().numpy() > 0
    metrics.update(open_gates_low=int(weights[:, :, 0].sum()), open_gates_high=int(weights[:, :, 1].sum()),
                   mean_abs_delta=float(np.abs(delta).mean()))
    return metrics


def run(data, horizon, directml, output=None, *, seq_len=512):
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = acquire_directml_device(directml)
    config = SimpleNamespace(data=data, data_path=f"{data}.csv", root_path=str(ROOT / "dataset"),
                             seq_len=seq_len, pred_len=horizon, label_len=0, task_name="long_term_forecast",
                             features="M", target="OT", freq="15min" if data.startswith("ETTm") else "h",
                             embed="timeF", seasonal_patterns="Monthly", enc_in=7, num_workers=0,
                             batch_size=512, augmentation_ratio=0, is_training=0)
    name = f"hge_kan_{data.lower()}_{seq_len}_{horizon}_directml"
    source = ROOT / "results" / (name + "_backbone_inverse_revin")
    checkpoint = source / "1B-fixed.pth"
    source_metrics = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    file_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    output = output or ROOT / "results" / (name + "_continuous_comparison")
    output.mkdir(parents=True, exist_ok=True)
    signature = {"backbone_sha256": file_hash, "alpha_method": ALPHA_METHOD,
                 "relative_alpha_bounds": list(RELATIVE_ALPHA_BOUNDS), "epochs": EPOCHS,
                 "data": data, "pred_len": horizon, "seeds": list(SEEDS),
                 "control_uses_train_mask": False, "tau": HGE_KAN_TAU}
    protocol = output / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_text(encoding="utf-8")) != signature:
        raise ValueError(f"Existing run has a different protocol: {output}")
    protocol.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    model = Model(config)
    model.backbone.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.backbone.to(device).eval()
    assert torch.equal(model.backbone.normalize_layer.affine_weight.cpu(), torch.ones(7))
    assert torch.equal(model.backbone.normalize_layer.affine_bias.cpu(), torch.zeros(7))
    blocks = model.cross.blocks
    print(f"Aligned comparison | {data} {seq_len}->{horizon} | {adapter} ({device})", flush=True)

    def split(name):
        dataset, _ = data_provider(config, name)
        return extract(model.backbone, loader(dataset, config.batch_size), device)

    train, val = split("train"), split("val")
    backbone_val = mse_summary(val.residual.astype(np.float64), blocks)["mse"]
    assert abs(backbone_val - source_metrics["backbone_val_mse"]) < 1e-6
    with threadpool_limits(limits=2):
        labels = load_or_compute_labels(train, blocks, output / "delta_emp_bands.npz")
        supervised_mask = labels > 0
        control_mask = np.broadcast_to((~np.eye(config.enc_in, dtype=bool))[:, :, None, None], labels.shape)
        choices = {label: select_alpha(train, val, mask)
                   for label, mask in zip(VARIANTS, (supervised_mask, control_mask))}
    targets, mask = supervision(labels)
    tensors = training_tensors(train)
    states = {label: {} for label in VARIANTS}
    for label in VARIANTS:
        supervised = label == VARIANTS[0]
        alpha, search = choices[label]
        print(f"{label}: Brent alpha={alpha:.8g}, Ridge Vali MSE={search['val_mse']:.9f}, "
              f"evaluations={search['evaluations']}, at bound={search['at_bound']}", flush=True)
        for seed in SEEDS:
            path = output / f"{label}_{seed}.pth"
            states[label][seed] = path
            if path.is_file():
                continue
            fit_cross_head(tensors, targets if supervised else None, mask if supervised else None,
                           alpha, horizon // blocks, config.batch_size, seed, device, path, label)

    train_windows = len(tensors)
    del train, val, tensors
    test = split("test")
    backbone_test = mse_summary(test.residual.astype(np.float64), blocks)
    assert abs(backbone_test["mse"] - source_metrics["backbone_test_mse"]) < 1e-6
    print(f"1B-fixed | Test MSE {backbone_test['mse']:.9f}", flush=True)
    report = {"dataset": data, "seq_len": config.seq_len, "pred_len": horizon, "device": str(device),
              "backend": adapter, "backbone": str(checkpoint), "backbone_val_mse": backbone_val,
              "backbone_test_mse": backbone_test["mse"], "backbone_test_mae": backbone_test["mae"],
              "backbone_test_mse_by_block": backbone_test["mse_by_block"], "train_windows": train_windows,
              "variants": {}, **signature}
    for label, seeds in states.items():
        alpha, search = choices[label]
        records = {}
        for seed, path in seeds.items():
            state = torch.load(path, weights_only=True, map_location="cpu")
            state.pop("fixed_mask", None)
            model.cross.load_state_dict(state)
            records[seed] = test_gate(model.cross.to(device).eval(), test, device, config.batch_size)
            print(f"{label} seed={seed} | Test MSE {records[seed]['mse']:.9f}", flush=True)
        avg = {key: mean(record[key] for record in records.values())
               for key in ("mse", "mae", "open_gates_low", "open_gates_high", "mean_abs_delta")}
        report["variants"][label] = {
            "alpha_selected": alpha, "ridge_alpha_optimization": search,
            "lambda_l2": alpha / (train_windows * horizon * config.enc_in),
            "test_mse_mean": avg["mse"], "test_mae_mean": avg["mae"],
            "test_mse_by_block": np.mean([record["mse_by_block"] for record in records.values()], axis=0).tolist(),
            "open_gates_low": avg["open_gates_low"], "open_gates_high": avg["open_gates_high"],
            "mean_abs_delta": avg["mean_abs_delta"], "by_seed": records,
        }
        print(f"{label} | Test MSE {avg['mse']:.9f} | MAE {avg['mae']:.9f}", flush=True)
    main = report["variants"][VARIANTS[0]]
    report.update({key: main[key] for key in (
        "alpha_selected", "open_gates_low", "open_gates_high", "mean_abs_delta",
        "test_mse_mean", "test_mae_mean", "test_mse_by_block",
    )})
    reference_report = ROOT / "results" / (name + "_aligned_comparison") / "summary.json"
    if reference_report.is_file():
        previous = json.loads(reference_report.read_text(encoding="utf-8"))
        report["grid_comparison"] = {
            label: {"alpha_grid": previous["variants"][label]["alpha_selected"],
                    "test_mse_grid": previous["variants"][label]["test_mse_mean"],
                    "test_mse_change": metrics["test_mse_mean"] - previous["variants"][label]["test_mse_mean"]}
            for label, metrics in report["variants"].items()
        }
    summary = output / "summary.json"
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Results: {summary}", flush=True)
