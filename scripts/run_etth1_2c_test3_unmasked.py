"""Test learned KAN gates at inference and train a control without 5-fold supervision."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from models.HGE_KAN_2c_bands import Model
from models.HGE_KAN_3layers_band_gate import BandGate
from run_etth1_2c_step2_ridge import BANDS, PRIOR, extract
from run_etth1_2c_test3_band_gate import SEEDS, evaluate, initialize_utility, tensor_data
from run_etth1_2c_test3_cosine import mean_abs_delta, train_cosine
from run_etth1_2c_test3_local_gate import PRIMARY, TAU, TEST2
from run_etth1_ridge_oracle_96 import BLOCKS, CHANNEL_NAMES
from train_etth1_3layers import (
    ROOT, acquire_directml_device, data_provider, loader, show_fallback_warnings, snapshot,
)

PREVIOUS = ROOT / "results/etth1_2c_test3_local_gate_directml"
LEARNED = "KAN-supervised-unmasked-inference"
CONTROL = "KAN-no-mask-no-delta"


def build_model():
    return BandGate("kan", rank=None, independent_gate=True)


@torch.no_grad()
def score(model, val, test, device):
    weights = model.weights().cpu()
    assert torch.all((weights >= 0) & (weights < 1))
    assert torch.equal(weights > 0, model.standardized_gain().cpu() > 0)
    return {
        "val": evaluate(model, val, device),
        "test": evaluate(model, test, device),
        "test_mean_abs_delta": mean_abs_delta(model, test, device),
        "open_gates": int((weights > 0).sum()),
        "open_gates_by_band": {band: int((weights[:, :, i] > 0).sum()) for i, band in enumerate(BANDS)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int, required=True)
    cli = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = acquire_directml_device(cli.directml)
    previous = json.loads((PREVIOUS / "summary.json").read_text(encoding="utf-8"))
    args = SimpleNamespace(**previous["training"])
    assert previous["seeds"] == list(SEEDS)
    assert args.directml == cli.directml and previous["backend"] == adapter
    alpha = previous["selected_alpha"]
    checkpoint = PRIOR / "1B-fixed.pth"
    backbone_info = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=backbone_info["seq_len"], label_len=0, pred_len=backbone_info["pred_len"],
                             task_name="long_term_forecast", features="M", target="OT", freq="h",
                             embed="timeF", seasonal_patterns="Monthly", enc_in=len(CHANNEL_NAMES),
                             num_workers=0, batch_size=args.batch_size, augmentation_ratio=0,
                             is_training=0, band_method="gaussian_shared")
    backbone = Model(config)
    backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    backbone.to(device).requires_grad_(False).eval()
    cli.output.mkdir(parents=True, exist_ok=False)
    print(f"Backend: {adapter} ({device}); alpha={alpha}; epochs={args.epochs}", flush=True)

    def load_split(name):
        dataset = data_provider(config, name)[0]
        data = tensor_data(extract(backbone, dataset, args.batch_size, device))
        assert len(data) == previous["windows"][name]
        return data

    train = load_split("train")
    control_states = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = build_model()
        initialize_utility(model, None)
        with torch.no_grad():
            model.log_tau.fill_(math.log(math.expm1(TAU - 1e-6)))
            assert torch.all(model.weights() > 0)
        model.to(device)
        training = train_cosine(model, train, None, alpha, args.epochs, args.batch_size, seed,
                                device, args, f"{CONTROL} seed={seed}")
        path = cli.output / f"{CONTROL}_{seed}.pth"
        torch.save(snapshot(model), path)
        control_states[seed] = path, training

    print("All control checkpoints saved; scoring both rows", flush=True)
    del train, model
    val = loader(load_split("val"), args.batch_size)
    test = loader(load_split("test"), args.batch_size)
    for name, batches in (("val", val), ("test", test)):
        assert abs(evaluate(None, batches, device)["mse_1_96"]
                   - previous["baseline"][name]["mse_1_96"]) < 1e-6

    runs = {LEARNED: [], CONTROL: []}
    for reference in previous["runs"]["direct"][PRIMARY]:
        seed = reference["seed"]
        path = PREVIOUS / reference["checkpoint"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        original_mask = state.pop("fixed_mask") > 0
        model = build_model()
        model.load_state_dict(state)
        model.to(device).eval()
        learned = score(model, val, test, device)
        gates = model.weights().detach().cpu() > 0
        unselected = ~original_mask
        low, high = model.effective_coefficients(model.weights())
        active_outside = ((low.detach().cpu().abs().amax(dim=(-2, -1)) > 0) & unselected[:, :, 0]).sum()
        active_outside += ((high.detach().cpu().abs().amax(dim=(-2, -1)) > 0) & unselected[:, :, 1]).sum()
        runs[LEARNED].append({
            "seed": seed, "checkpoint": str(path), **learned,
            "test_mse_change_from_masked": learned["test"]["mse_1_96"] - reference["test"]["mse_1_96"],
            "gates_opened": int((gates & unselected).sum()),
            "gates_closed": int((~gates & original_mask).sum()),
            "nonzero_effective_projections_outside_original_mask": int(active_outside),
        })

        path, training = control_states[seed]
        model = build_model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.to(device).eval()
        runs[CONTROL].append({"seed": seed, "checkpoint": str(path), **training,
                              **score(model, val, test, device)})

    ridge_all = json.loads((TEST2 / "summary.json").read_text(encoding="utf-8"))["results"]["Ridge_both_all"]
    means = {
        name: {
            "val_mse": mean(r["val"]["mse_1_96"] for r in records),
            "test_mse": mean(r["test"]["mse_1_96"] for r in records),
            "test_mse_24h": {block: mean(r["test"]["mse_24h"][block] for r in records) for block in BLOCKS},
            "test_mean_abs_delta": mean(r["test_mean_abs_delta"] for r in records),
        }
        for name, records in runs.items()
    }
    report = {
        "backend": adapter, "device": str(device), "alpha": alpha, "training": vars(args),
        "tau_initial": TAU, "backbone": str(checkpoint), "seeds": list(SEEDS), "runs": runs, "means": means,
        "references": {
            "1B-fixed": previous["baseline"]["test"]["mse_1_96"],
            "supervised_masked": previous["means"]["direct"][PRIMARY]["test_mse"],
            "Ridge_both_all": ridge_all["test"]["mse_1_96"],
        },
    }
    destination = cli.output / "summary.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(means, indent=2), flush=True)


if __name__ == "__main__":
    main()
