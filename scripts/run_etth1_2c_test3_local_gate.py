"""Compare rank-4 and direct gated corrections with a single validation-selected alpha."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run_etth1_2c_step2_ridge import BASELINE, BANDS, PRIOR, extract
from run_etth1_2c_test3_band_gate import SEEDS, VARIANTS, evaluate, initialize_utility, tensor_data
from run_etth1_2c_test3_cosine import mean_abs_delta, train_cosine
from run_etth1_ridge_oracle_96 import BLOCKS, CHANNEL_NAMES, SOURCES
from train_etth1_3layers import (
    ROOT, acquire_directml_device, data_provider, loader, show_fallback_warnings, snapshot,
)
from models.HGE_KAN_2c_bands import Model
from models.HGE_KAN_3layers_band_gate import BandGate

ALPHAS = (1000, 3000, 10000, 30000, 100000)
HEADS = {"rank4": 4, "direct": None}
PRIMARY = "KAN-supervised"
TAU = 0.05
TEST2 = ROOT / "results/etth1_2c_test2_kfold_directml"


def load_targets(path):
    with np.load(path, allow_pickle=False) as saved:
        for name, expected in (("target_names", CHANNEL_NAMES), ("source_names", CHANNEL_NAMES),
                               ("band_names", BANDS), ("block_names", BLOCKS)):
            assert saved[name].tolist() == list(expected)
        pairs = (np.arange(len(CHANNEL_NAMES))[:, None], SOURCES)
        labels = saved["delta_emp"][pairs]
        mask = saved["selected_mask"][pairs]
        np.testing.assert_array_equal(mask, labels > 0)

    return normalize_targets(labels, mask)


def normalize_targets(labels, mask):
    scale = labels.max(axis=(1, 2), keepdims=True)
    target_scale = scale.max(axis=-1, keepdims=True)
    if not (scale > 0).any():
        raise ValueError("Saved train labels contain no positive gains")
    # Empty blocks have no open gates. Use the target's positive scale for their signed labels.
    fallback = np.where(target_scale > 0, target_scale, target_scale.max())
    scale = np.where(scale > 0, scale, fallback)
    return torch.from_numpy(labels / scale).float(), torch.from_numpy(mask), scale


def build_model(label, rank, seed, targets, mask, device):
    kind, supervised = VARIANTS[label]
    torch.manual_seed(seed)
    model = BandGate(kind, rank=rank, fixed_mask=mask.float())
    initialize_utility(model, targets if supervised else None)
    with torch.no_grad():
        # BandGate adds 1e-6 to softplus(log_tau).
        model.log_tau.fill_(math.log(math.expm1(TAU - 1e-6)))
    return model.to(device)


@torch.no_grad()
def audit(model, mask):
    weights = model.weights().cpu()
    raw = model.standardized_gain().cpu()
    if not torch.equal(weights > 0, mask) or not torch.all((weights >= 0) & (weights < 1)):
        raise ValueError("Gate weights violate the fixed train mask or weight range")
    return {
        "mask_diff": int(((weights > 0) != mask).sum()),
        "open_positions": int(mask.sum()),
        "selected_gains_at_floor": int(((raw < 1e-6) & mask).sum()),
        "closed_pct": {band: 100 * (~mask[:, :, index]).float().mean().item()
                       for index, band in enumerate(BANDS)},
        "weights": weights.tolist(),
        "normalized_raw_gain": raw.tolist(),
        "tau_by_target": (torch.nn.functional.softplus(model.log_tau.cpu()) + 1e-6).flatten().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cross-lr", type=float, default=0.003)
    parser.add_argument("--utility-lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = acquire_directml_device(args.directml)
    print(f"Backend: {adapter} ({device}); final cosine epoch: {args.epochs}", flush=True)

    checkpoint = PRIOR / "1B-fixed.pth"
    labels_path = TEST2 / "delta_emp_bands.npz"
    reference = json.loads((TEST2 / "summary.json").read_text(encoding="utf-8"))
    targets, mask, scale = load_targets(labels_path)
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=reference["seq_len"], label_len=0, pred_len=reference["pred_len"],
                             task_name="long_term_forecast", features="M", target="OT", freq="h",
                             embed="timeF", seasonal_patterns="Monthly", enc_in=len(CHANNEL_NAMES),
                             num_workers=0, batch_size=args.batch_size, augmentation_ratio=0,
                             is_training=0, band_method="gaussian_shared")
    backbone = Model(config)
    backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    backbone.to(device).requires_grad_(False).eval()
    args.output.mkdir(parents=True, exist_ok=False)

    def split_data(name):
        dataset = data_provider(config, name)[0]
        data = tensor_data(extract(backbone, dataset, args.batch_size, device))
        assert len(data) == reference["windows"][name]
        return data

    train = split_data("train")
    val = loader(split_data("val"), args.batch_size)
    base_val = evaluate(None, val, device)
    assert abs(base_val["mse_1_96"] - reference["results"][BASELINE]["val"]["mse_1_96"]) < 1e-6

    grid = []
    candidate_states = {}
    settings = {}
    report = {
        "backend": adapter, "device": str(device), "checkpoint": str(checkpoint), "labels": str(labels_path),
        "windows": reference["windows"], "seeds": list(SEEDS), "heads": HEADS,
        "training": {key: value for key, value in vars(args).items() if key != "output"},
        "gain_normalization": "positive maximum per target and 24h block",
        "gain_scale_by_target_block": scale[:, 0, 0, :].tolist(),
        "tau_initial": TAU,
        "mask": "fixed train-only 5-fold support for all variants, including KAN-no-delta",
        "alpha_selection": "mean validation MSE of rank-4 supervised KAN over all three seeds",
        "alpha_grid": grid,
        "ridge_reference": reference["results"]["Ridge_both_causal_kfold"],
    }

    def save_report():
        temporary = args.output / "summary.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.output / "summary.json")

    def fit(head, label, seed, alpha):
        model = build_model(label, HEADS[head], seed, targets, mask, device)
        training = train_cosine(model, train, targets if VARIANTS[label][1] else None, alpha,
                                args.epochs, args.batch_size, seed, device, args,
                                f"{head} {label} alpha={alpha} seed={seed}")
        return model, training

    for alpha in ALPHAS:
        vals = {}
        states = {}
        for seed in SEEDS:
            model, training = fit("rank4", PRIMARY, seed, alpha)
            vals[seed] = evaluate(model, val, device)["mse_1_96"]
            states[seed] = (snapshot(model), training)
            print(f"Validation alpha={alpha} seed={seed} MSE={vals[seed]:.8f}", flush=True)
        grid.append({"alpha": alpha, "val_mse_by_seed": vals, "val_mse_mean": float(np.mean(list(vals.values())))})
        if len(grid) == 1 or grid[-1]["val_mse_mean"] < min(row["val_mse_mean"] for row in grid[:-1]):
            candidate_states = states
        save_report()

    alpha = min(grid, key=lambda row: row["val_mse_mean"])["alpha"]
    report["selected_alpha"] = alpha
    save_report()
    print(f"Selected shared alpha={alpha}", flush=True)
    for head in HEADS:
        for label in VARIANTS:
            for seed in SEEDS:
                if (head, label) == ("rank4", PRIMARY):
                    state, training = candidate_states[seed]
                else:
                    model, training = fit(head, label, seed, alpha)
                    state = snapshot(model)
                path = args.output / f"{head}_{label}_{seed}.pth"
                torch.save(state, path)
                settings[head, label, seed] = (path, training)
    del train, model, candidate_states

    print(f"Saved {len(settings)} final checkpoints; scoring held-out test", flush=True)
    test = loader(split_data("test"), args.batch_size)
    base_test = evaluate(None, test, device)
    ridge_test = report["ridge_reference"]["test"]["mse_1_96"]
    assert abs(base_test["mse_1_96"] - reference["results"][BASELINE]["test"]["mse_1_96"]) < 1e-6
    report["baseline"] = {"val": base_val, "test": base_test}
    runs = {head: {label: [] for label in VARIANTS} for head in HEADS}
    means = {head: {} for head in HEADS}
    for (head, label, seed), (path, training) in settings.items():
        model = build_model(label, HEADS[head], seed, targets, mask, device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        runs[head][label].append({
            "seed": seed, "checkpoint": path.name, **training,
            "val": evaluate(model, val, device), "test": evaluate(model, test, device),
            "test_mean_abs_delta": mean_abs_delta(model, test, device), "gate": audit(model, mask),
        })

    for head, variants in runs.items():
        for label, records in variants.items():
            mse = float(np.mean([row["test"]["mse_1_96"] for row in records]))
            blocks = {block: float(np.mean([row["test"]["mse_24h"][block] for row in records]))
                      for block in BLOCKS}
            gains = {block: base_test["mse_24h"][block] - blocks[block] for block in BLOCKS}
            means[head][label] = {
                "val_mse": float(np.mean([row["val"]["mse_1_96"] for row in records])),
                "test_mse": mse, "test_mse_24h": blocks, "improvement_24h": gains,
                "all_blocks_improve": all(value > 0 for value in gains.values()),
                "test_mean_abs_delta": float(np.mean([row["test_mean_abs_delta"] for row in records])),
                "gap_to_ridge": mse - ridge_test, "test_below_0_3660": mse < 0.366,
            }
    report.update(runs=runs, means=means)
    save_report()
    print(json.dumps(means, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
