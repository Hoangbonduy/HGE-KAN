"""Step 2: Ridge residual corrections from frozen 1B-fixed band bottlenecks."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from run_etth1_ridge_oracle_96 import (
    BLOCKS, CHANNEL_NAMES, RIDGE_ALPHAS, SOURCES, by_block, choose_ridges, combine_ridges, metrics,
)
from train_etth1_3layers import ROOT, acquire_directml_device, data_provider, loader, show_fallback_warnings
from models.HGE_KAN_2c_bands import Model

BANDS = ("low", "high")
VARIANTS = {"Ridge_low": ("low",), "Ridge_high": ("high",), "Ridge_both_all": BANDS}
BASELINE = "1B-fixed"
CAUSAL = "Ridge_both_causal"
EVAL_SPLITS = ("val", "test")
PRIOR = ROOT / "results/etth1_2c_1B_fixed_directml"


@dataclass
class Split:
    bottlenecks: dict[str, np.ndarray]
    residual_norm: np.ndarray
    residual: np.ndarray | None
    scale: np.ndarray | None

    def design(self, pairs):
        return np.concatenate([self.bottlenecks[band][:, source] for source, band in pairs], axis=1)


@torch.no_grad()
def extract(model, dataset, batch_size, device):
    normalizer = model.normalize_layer
    batches = []
    for index, (x, y, _, _) in enumerate(loader(dataset, batch_size)):
        x, y = x.float().to(device), y.float().to(device)
        history = model.normalized_history(x)
        low_z, high_z = model.encode_bands(history)
        forecast = model.forecast_from_bands(low_z, high_z)
        prediction = normalizer(forecast.transpose(1, 2), "denorm")
        truth_norm = normalizer._normalize(y).transpose(1, 2)
        scale = normalizer.stdev / (normalizer.affine_weight + normalizer.eps ** 2)
        if index == 0:
            # Verify the reconstructed backbone prediction through its real inference entry point.
            torch.testing.assert_close(prediction.cpu(), model(x).cpu(), rtol=0, atol=0)
        batches.append((low_z.cpu(), high_z.cpu(), truth_norm.cpu().double() - forecast.cpu().double(),
                        (y.cpu().double() - prediction.cpu().double()).transpose(1, 2),
                        scale.transpose(1, 2).cpu()))
    low, high, norm, residual, scale = [torch.cat(column).double().numpy() for column in zip(*batches)]
    return Split(dict(zip(BANDS, (low, high))), norm, residual, scale)


def describe_pair(pair):
    source, band = pair
    return {"source": CHANNEL_NAMES[source], "band": band}


def fit_ridge(splits, target, pairs):
    train, val = splits["train"], splits["val"]
    return choose_ridges(train.design(pairs), train.residual_norm[:, target],
                         val.design(pairs), val.residual[:, target], val.scale[:, target])


def fit_audit(chosen, val_mse):
    return {"alpha_by_block": dict(zip(BLOCKS, [RIDGE_ALPHAS[i] for i in chosen])),
            "val_mse_by_block": dict(zip(BLOCKS, val_mse.tolist()))}


def prediction_errors(split, target, pairs, estimators, chosen):
    delta = combine_ridges(estimators, chosen, split.design(pairs)) * split.scale[:, target]
    return by_block(np.square(split.residual[:, target] - delta))


def run_ridges(splits):
    base = {key: by_block(np.square(splits[key].residual)) for key in EVAL_SPLITS}
    models = (*VARIANTS, CAUSAL)
    errors = {name: {key: value.copy() for key, value in base.items()} for name in models}
    audit = {}
    for target, sources in enumerate(SOURCES):
        pairs = [(int(source), band) for source in sources for band in BANDS]
        target_val = base["val"][:, target].mean(axis=0)
        choices = [[] for _ in BLOCKS]
        singles = []
        standard = {}
        for name, bands in VARIANTS.items():
            used = [pair for pair in pairs if pair[1] in bands]
            estimators, chosen, val_mse = fit_ridge(splits, target, used)
            for split in EVAL_SPLITS:
                errors[name][split][:, target] = prediction_errors(splits[split], target, used, estimators, chosen)
            standard[name] = fit_audit(chosen, val_mse)
        for pair in pairs:
            _, selected, val_mse = fit_ridge(splits, target, [pair])
            gain = target_val - val_mse
            for block, improves in enumerate(gain > 0):
                if improves:
                    choices[block].append(pair)
            singles.append({**describe_pair(pair), **fit_audit(selected, val_mse),
                            "val_gain_by_block": dict(zip(BLOCKS, gain.tolist()))})
        selected_by_block = {
            name: {"pairs": [describe_pair(pair) for pair in chosen],
                   "alpha": None, "val_mse": float(target_val[i])}
            for i, (name, chosen) in enumerate(zip(BLOCKS, choices))
        }
        for chosen_pairs in dict.fromkeys(map(tuple, choices)):
            if not chosen_pairs:
                continue
            selected_blocks = [i for i, group in enumerate(choices) if tuple(group) == chosen_pairs]
            estimators, chosen, val_mse = fit_ridge(splits, target, chosen_pairs)
            for split in EVAL_SPLITS:
                blocks = prediction_errors(splits[split], target, chosen_pairs, estimators, chosen)
                errors[CAUSAL][split][:, target, selected_blocks] = blocks[:, selected_blocks]
            for block in selected_blocks:
                selected_by_block[BLOCKS[block]].update(alpha=RIDGE_ALPHAS[chosen[block]],
                                                        val_mse=float(val_mse[block]))
        audit[CHANNEL_NAMES[target]] = {"all_source_fits": standard, "single_pair_fits": singles,
                                        "causal": selected_by_block}
        print(f"Ridge target {CHANNEL_NAMES[target]} done", flush=True)
    all_errors = {BASELINE: base, **errors}
    return {method: {key: metrics(value) for key, value in splits.items()}
            for method, splits in all_errors.items()}, audit


def format_results(results):
    columns = ("Method", "Split", "MSE 1–96", *BLOCKS)
    lines = ["{:<20} {:<5} {:>11} {:>11} {:>11} {:>11} {:>11}".format(*columns)]
    for method, result in results.items():
        for split in EVAL_SPLITS:
            record = result[split]
            values = [record["mse_1_96"], *(record["mse_24h"][block] for block in BLOCKS)]
            lines.append(f"{method:<20} {split:<5} " + " ".join(f"{v:>11.8f}" for v in values))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    reference = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))
    checkpoint = PRIOR / "1B-fixed.pth"
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=reference["seq_len"], label_len=0, pred_len=reference["pred_len"],
                             features="M", target="OT", freq="h", embed="timeF", enc_in=len(CHANNEL_NAMES),
                             task_name="long_term_forecast", seasonal_patterns="Monthly", batch_size=128,
                             num_workers=0, augmentation_ratio=0, is_training=0, band_method="gaussian_shared")
    model = Model(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).requires_grad_(False).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Bottleneck inference: {adapter} ({device}); Ridge: CPU", flush=True)
    splits = {name: extract(model, data_provider(config, name)[0], config.batch_size, device)
              for name in ("train", "val", "test")}
    windows = {name: len(data.residual) for name, data in splits.items()}
    if windows != reference["windows"]:
        raise ValueError("Split sizes differ from the saved 1B-fixed run.")
    for split in splits.values():
        assert tuple(split.bottlenecks[band].shape[-1] for band in BANDS) == (4, 16)
    with threadpool_limits(limits=2):
        results, audit = run_ridges(splits)
    expected = reference["variants"][BASELINE]
    assert abs(results[BASELINE]["val"]["mse_1_96"] - expected["val_mse"]) < 1e-6
    for block in BLOCKS:
        assert abs(results[BASELINE]["test"]["mse_24h"][block] - expected["test"]["mse_24h"][block]) < 1e-6
    report = {"checkpoint": str(checkpoint), "backbone_backend": adapter, "device": str(device),
              "ridge_backend": "CPU", "windows": windows, "bottleneck_dimensions": {"low": 4, "high": 16},
              "source_variables_per_target": len(CHANNEL_NAMES) - 1,
              "fit_space": "RevIN-normalized residual",
              "alpha_selection": "minimum validation MSE after inverse RevIN per target and 24h block",
              "source_filter": "strict positive validation gain versus 1B-fixed per source-band, target and block",
              "ridge_alpha_grid": list(RIDGE_ALPHAS), "results": results, "audit": audit}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = format_results(results)
    (args.output / "metrics.txt").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)


if __name__ == "__main__":
    main()

