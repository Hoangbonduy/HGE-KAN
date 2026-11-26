"""Run Step 1: Haar DWT and Gaussian-initialized depthwise decomposition on ETTh1."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from run_etth1_group1 import evaluate, fit
from train_etth1_3layers import (
    ROOT, SEED, acquire_directml_device, data_provider, loader, show_fallback_warnings,
)
from models.HGE_KAN_2c_bands import Model

VARIANTS = {"1A": "haar", "1B": "gaussian", "1B-fixed": "gaussian_shared"}
VAL_TARGET = 0.655
TEST_TARGET = 0.3678


@torch.no_grad()
def verify(model, config, state, val, device):
    fresh = Model(config).to(device)
    fresh.load_state_dict(state)
    x = next(iter(val))[0][:4].float().to(device)
    prediction = model(x).cpu()
    assert prediction.shape == (len(x), config.pred_len, config.enc_in)
    torch.testing.assert_close(prediction, fresh(x).cpu(), rtol=0, atol=0)
    history = fresh.normalized_history(x)
    low, high = fresh.split_bands(history)
    if model.method == "haar":
        assert low.shape == high.shape == (len(x), config.enc_in, config.seq_len // 2)
        restore = torch.stack((low + high, low - high), dim=-1).flatten(-2) * (0.5 ** 0.5)
        torch.testing.assert_close(restore.cpu(), history.cpu(), atol=2e-6, rtol=2e-6)
    else:
        assert low.shape == high.shape == history.shape
        weights = fresh.filter_weights().cpu()
        shared = model.method == "gaussian_shared"
        filters = 1 if shared else config.enc_in
        assert weights.shape == (filters, 1, 25)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(filters, 1))
        torch.testing.assert_close((low + high).cpu(), history.cpu(), atol=2e-6, rtol=2e-6)
        if shared:
            reversed_low, _ = fresh.split_bands(history.flip(dims=(1,)))
            torch.testing.assert_close(reversed_low.cpu(), low.cpu().flip(dims=(1,)),
                                       atol=2e-6, rtol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    variants = (args.variant,) if args.variant else ("1A", "1B")
    fixed_run = args.variant == "1B-fixed"
    val_target, test_target = (0.6546, 0.3665) if fixed_run else (VAL_TARGET, TEST_TARGET)
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    refs = ROOT / "results/etth1_3layers_group2_directml/summary.json"
    prior = json.loads(refs.read_text(encoding="utf-8"))
    baseline = prior["variants"]["2c"]
    args.batch_size, args.lr = prior["batch_size"], prior["learning_rate"]
    args.patience, args.epochs = prior["patience"], prior["epochs"]
    config_data = dict(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                       seq_len=prior["seq_len"], label_len=0, pred_len=prior["pred_len"],
                       task_name="long_term_forecast", features="M", target="OT", freq="h",
                       embed="timeF", seasonal_patterns="Monthly", enc_in=7, num_workers=0,
                       batch_size=args.batch_size, augmentation_ratio=0, is_training=0)
    datasets = {key: data_provider(SimpleNamespace(**config_data), key)[0]
                for key in ("train", "val", "test")}
    windows = {key: len(data) for key, data in datasets.items()}
    if windows != prior["windows"]:
        raise ValueError("The ETTh1 splits differ from the 2c reference.")
    val = loader(datasets["val"], args.batch_size)
    test = loader(datasets["test"], args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"model": "HGE_KAN_2c_bands", "backend": adapter, "device": str(device),
              "windows": windows, "seed": SEED, "seq_len": prior["seq_len"], "pred_len": prior["pred_len"],
              "training": {"batch_size": args.batch_size, "lr": args.lr, "patience": args.patience,
                           "max_epochs": args.epochs, "loss": "RevIN-normalized MSE",
                           "evaluation": "MSE after inverse RevIN"},
              "criteria": {"max_val_mse": val_target, "max_test_mse": test_target},
              "c_reference": prior["references"]["C"],
              "reference": {"path": str(refs), "model": "2c moving average",
                            **{key: baseline[key] for key in ("best_epoch", "parameters", "val_mse", "test")}},
              "variants": {}}
    print(f"Backend: {adapter} ({device}), Step 1: 2c bands", flush=True)
    if fixed_run:
        original_path = ROOT / "results/etth1_2c_decomposition_step1_directml/summary.json"
        original = json.loads(original_path.read_text(encoding="utf-8"))
        if original["windows"] != windows:
            raise ValueError("The ETTh1 splits differ from the original 1B run.")
        report["original_1b_reference"] = {
            "path": str(original_path),
            **{key: original["variants"]["1B"][key]
               for key in ("best_epoch", "parameters", "val_mse", "test")},
        }
    for label in variants:
        method = VARIANTS[label]
        print(f"{label}: {method}", flush=True)
        torch.manual_seed(SEED)
        config = SimpleNamespace(**config_data, band_method=method)
        model = Model(config).to(device)
        initial_kernel = model.filter_weights().detach().cpu() if method != "haar" else None
        train = loader(datasets["train"], args.batch_size, shuffle=True)
        state, epoch, val_mse, history = fit(model, train, val, args, device, run_name=label)
        checkpoint = args.output / f"{label}.pth"
        torch.save(state, checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        verify(model, config, saved, val, device)
        scores = evaluate(model, test, device)
        result = {"decomposition": method, "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "low_rank": model.low_rank, "high_rank": model.high_rank,
                  "best_epoch": epoch, "val_mse": val_mse, "test": scores,
                  "passes_val": val_mse <= val_target, "passes_test": scores["mse_1_96"] <= test_target,
                  "history": history}
        if initial_kernel is not None:
            final_kernel = model.filter_weights().detach().cpu()
            result["filter"] = {"kernel_size": model.kernel_size, "initial_sigma": model.gaussian_sigma,
                                "initial_weights": initial_kernel[0, 0].tolist(),
                                "shared_across_channels": method == "gaussian_shared",
                                ("final_shared_kernel" if method == "gaussian_shared" else "final_weights_by_channel"):
                                    final_kernel[0, 0].tolist() if method == "gaussian_shared" else final_kernel[:, 0].tolist(),
                                "max_abs_change": (final_kernel - initial_kernel).abs().max().item()}
        report["variants"][label] = result
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
        print(f"{label} best={epoch} VAL={val_mse:.8f} TEST={scores['mse_1_96']:.8f}", flush=True)


if __name__ == "__main__":
    main()

