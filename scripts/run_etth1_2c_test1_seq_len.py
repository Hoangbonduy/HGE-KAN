"""Test 1: compare 1B-fixed and 2c with 96 hours of ETTh1 history."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run_etth1_2c_decomposition import verify as verify_bands
from run_etth1_group1 import evaluate, fit
from run_etth1_group2 import Decomposed, verify as verify_group2
from train_etth1_3layers import ROOT, SEED, acquire_directml_device, data_provider, loader, show_fallback_warnings
from models.HGE_KAN_2c_bands import Model

OPTIONS = {"1B-fixed": Model, "2c": Decomposed}
PASS_MSE = 0.369
STRETCH_MSE = 0.366


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    fixed_path = ROOT / "results/etth1_2c_1B_fixed_directml/summary.json"
    group2_path = ROOT / "results/etth1_3layers_group2_directml/summary.json"
    fixed_reference = json.loads(fixed_path.read_text(encoding="utf-8"))
    group2_reference = json.loads(group2_path.read_text(encoding="utf-8"))
    prior = fixed_reference["training"]
    args.batch_size, args.lr = prior["batch_size"], prior["lr"]
    args.epochs, args.patience = prior["max_epochs"], prior["patience"]
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=96, label_len=0, pred_len=96, task_name="long_term_forecast",
                             features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
                             enc_in=7, num_workers=0, batch_size=args.batch_size, augmentation_ratio=0,
                             is_training=0, band_method="gaussian_shared")
    datasets = {key: data_provider(config, key)[0] for key in ("train", "val", "test")}
    long_config = SimpleNamespace(**{**vars(config), "seq_len": 512})
    for split in ("val", "test"):
        reference_data, _ = data_provider(long_config, split)
        np.testing.assert_array_equal(datasets[split].data_y[config.seq_len:],
                                      reference_data.data_y[long_config.seq_len:])
        assert len(datasets[split]) == fixed_reference["windows"][split]
    val = loader(datasets["val"], args.batch_size)
    test = loader(datasets["test"], args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "backend": adapter, "device": str(device), "data": config.data, "seed": SEED,
        "seq_len": config.seq_len, "pred_len": config.pred_len, "training": prior,
        "windows": {key: len(value) for key, value in datasets.items()},
        "val_test_targets_match_L512": True,
        "criteria": {"test_mse_max": PASS_MSE, "test_mse_stretch_below": STRETCH_MSE,
                     "must_beat_2c_at_L96": True},
        "references_L512": {
            name: {"val_mse": result["val_mse"], "test": result["test"], "parameters": result["parameters"]}
            for name, result in {
                "1B-fixed": fixed_reference["variants"]["1B-fixed"],
                "2c": group2_reference["variants"]["2c"],
            }.items()
        },
        "variants": {},
    }
    path = args.output / "summary.json"
    print(f"Backend: {adapter} ({device}); ETTh1 L=96 T=96; windows={report['windows']}", flush=True)
    for name, cls in OPTIONS.items():
        torch.manual_seed(SEED)
        model = cls(config).to(device)
        train = loader(datasets["train"], args.batch_size, shuffle=True)
        state, epoch, val_mse, history = fit(model, train, val, args, device, run_name=name)
        checkpoint = args.output / f"{name}.pth"
        torch.save(state, checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved)
        if name == "1B-fixed":
            verify_bands(model, config, saved, val, device)
        else:
            verify_group2(model, "2c", config, device, val)
        score = evaluate(model, test, device)
        report["variants"][name] = {
            "best_epoch": epoch, "val_mse": val_mse, "test": score, "history": history,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
        print(f"{name} L=96 best={epoch} VAL={val_mse:.8f} TEST={score['mse_1_96']:.8f} "
              + " ".join(f"{block}={mse:.8f}" for block, mse in score["mse_24h"].items()), flush=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fixed, moving = (report["variants"][name]["test"]["mse_1_96"] for name in OPTIONS)
    recommended = 96 if fixed <= PASS_MSE and fixed < moving else 512
    report["decision"] = {
        "meets_test_threshold": fixed <= PASS_MSE, "beats_2c_at_L96": fixed < moving,
        "meets_stretch": fixed < STRETCH_MSE, "recommended_seq_len_for_1B_fixed": recommended,
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["decision"]), flush=True)


if __name__ == "__main__":
    main()

