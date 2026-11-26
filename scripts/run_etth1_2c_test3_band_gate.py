"""Test 3: three-seed low-rank cross-band gated corrections on frozen ETTh1 1B-fixed."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from run_etth1_2c_step2_ridge import BANDS, PRIOR, extract
from run_etth1_ridge_oracle_96 import BLOCKS, CHANNEL_NAMES, SOURCES
from train_etth1_3layers import (
    ROOT, acquire_directml_device, data_provider, loader, optimizer, show_fallback_warnings, snapshot,
)
from models.HGE_KAN_C import SplineLinear
from models.HGE_KAN_2c_bands import Model
from models.HGE_KAN_3layers_band_gate import BandGate

SEEDS = (2021, 2022, 2023)
VARIANTS = {"KAN-supervised": ("kan", True), "KAN-no-delta": ("kan", False),
            "MLP-supervised": ("mlp", True)}
BASELINE = "1B-fixed"


@torch.no_grad()
def initialize_utility(model, targets, *, atol=2e-6):
    if targets is None:
        model.utility.weight.zero_()
        model.utility.bias.uniform_(0.15, 0.25)
        return
    values = targets.reshape(-1, len(BLOCKS)).T.double().numpy()
    if model.utility_kind == "kan":
        probe = SplineLinear(1, 10)
        probe.weight.zero_()
        probe.bias.zero_()
        probe.bias[0] = 1
        probe.weight[1] = 1
        probe.spline_weight[2:] = torch.eye(8)
        design = probe(model.coordinates * 3).double().numpy()
        fitted = torch.from_numpy(np.linalg.lstsq(design, values, rcond=None)[0].T.copy()).float()
        model.utility.bias.copy_(fitted[:, 0])
        model.utility.weight.copy_(fitted[:, 1:2])
        model.utility.spline_weight.copy_(fitted[:, 2:])
    else:
        utility = model.utility
        for pair in range(len(values.T)):
            features = (model.coordinates * utility.input_weight[pair] + utility.input_bias[pair]).tanh()
            design = torch.cat((torch.ones(len(features), 1), features), dim=1).double().numpy()
            fitted = torch.from_numpy(np.linalg.lstsq(design, values[:, pair], rcond=None)[0]).float()
            utility.output_bias[pair].copy_(fitted[0])
            utility.output_weight[pair].copy_(fitted[1:])
    estimate = model.standardized_gain()
    torch.testing.assert_close(estimate, targets, atol=atol, rtol=2e-6)
    assert torch.equal(estimate > 0, targets > 0)


def tensor_data(split):
    return TensorDataset(
        *(torch.from_numpy(split.bottlenecks[band][:, SOURCES]).float() for band in BANDS),
        torch.from_numpy(split.residual_norm).float(), torch.from_numpy(split.residual),
        torch.from_numpy(split.scale).float(),
    )


@torch.no_grad()
def evaluate(model, data, device):
    squared = []
    weights = model.weights() if model is not None else None
    for low, high, _, residual, scale in data:
        if model is not None:
            delta = model(low.to(device), high.to(device), weights).cpu().double()
            residual = residual - delta * scale.double()
        squared.append(residual.square())
    error = torch.cat(squared)
    blocks = error.reshape(len(error), len(CHANNEL_NAMES), len(BLOCKS), -1)
    return {"mse_1_96": error.mean().item(),
            "mse_24h": dict(zip(BLOCKS, blocks.mean(dim=(0, 1, 3)).tolist()))}


def fit(model, train, val, targets, args, seed, label, device):
    cross = [model.low_projection, model.high_projection, model.decoder, model.log_tau]
    opt_cross = optimizer(cross, args.cross_lr, device)
    opt_utility = optimizer(model.utility.parameters(), args.utility_lr, device)
    best = evaluate(model, val, device)
    best_epoch, state = 0, snapshot(model)
    history = [{"epoch": 0, "val_mse": best["mse_1_96"]}]
    for epoch in range(1, args.epochs + 1):
        mse_sum = 0.0
        for low, high, residual_norm, _, _ in train:
            low, high, residual_norm = (item.to(device) for item in (low, high, residual_norm))
            opt_cross.zero_grad()
            opt_utility.zero_grad()
            weights = model.weights()
            mse = F.mse_loss(model(low, high, weights), residual_norm)
            loss = mse + args.ridge_lambda * model.effective_l2(weights)
            if targets is not None:
                # This equals beta / gain_scale² times MSE in actual empirical-gain units.
                loss = loss + args.beta * F.mse_loss(model.standardized_gain(), targets)
            loss.backward()
            opt_cross.step()
            opt_utility.step()
            mse_sum += mse.item() * len(low)
        score = evaluate(model, val, device)
        mse_val = score["mse_1_96"]
        if not (math.isfinite(mse_sum) and math.isfinite(mse_val)):
            raise RuntimeError(f"Nonfinite score for {label}, seed {seed}, epoch {epoch}")
        history.append({"epoch": epoch, "val_mse": mse_val, "train_mse": mse_sum / len(train.dataset)})
        print(f"{label} seed={seed} epoch={epoch:02d} val={mse_val:.8f}", flush=True)
        if mse_val < best["mse_1_96"]:
            best, best_epoch, state = score, epoch, snapshot(model)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(state)
    return state, best_epoch, best, history


@torch.no_grad()
def gate_audit(model, expected):
    weights = model.weights().cpu()
    totals = weights.sum(dim=(1, 2))
    assert torch.all((totals >= 0) & (totals < 1))
    assert torch.all(weights >= 0)
    closed = weights == 0
    scores = {
        band: {"closed_pct": 100 * closed[:, :, idx].float().mean().item(),
               "closed_pct_by_block": dict(zip(BLOCKS, (100 * closed[:, :, idx].float().mean(dim=(0, 1))).tolist()))}
        for idx, band in enumerate(BANDS)
    }
    if expected is not None:
        scores["mask_diff_from_oof"] = int(((weights > 0) != expected).sum())
    scores["weights"] = weights.tolist()
    scores["estimated_gain"] = (model.standardized_gain() * model.gain_scale).cpu().tolist()
    return scores


def aggregate(records):
    result = {}
    for label, runs in records.items():
        metrics = {}
        for split in ("val", "test"):
            all_period = [run[split]["mse_1_96"] for run in runs]
            metrics[split] = {"mse_1_96": float(np.mean(all_period)),
                              "std_1_96": float(np.std(all_period, ddof=1)),
                              "mse_24h": {block: float(np.mean([run[split]["mse_24h"][block] for run in runs]))
                                          for block in BLOCKS}}
        if runs[0].get("gate"):
            metrics["closed_gate_pct"] = {band: float(np.mean([run["gate"][band]["closed_pct"] for run in runs]))
                                          for band in BANDS}
        result[label] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cross-lr", type=float, default=0.003)
    parser.add_argument("--utility-lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    checkpoint = PRIOR / "1B-fixed.pth"
    prior = json.loads((PRIOR / "summary.json").read_text(encoding="utf-8"))
    test2 = ROOT / "results/etth1_2c_test2_kfold_directml"
    reference = json.loads((test2 / "summary.json").read_text(encoding="utf-8"))
    with np.load(test2 / "delta_emp_bands.npz", allow_pickle=False) as saved:
        assert saved["target_names"].tolist() == list(CHANNEL_NAMES)
        assert saved["source_names"].tolist() == list(CHANNEL_NAMES)
        assert saved["band_names"].tolist() == list(BANDS)
        assert saved["block_names"].tolist() == list(BLOCKS)
        assert saved["delta_emp"].shape == (7, 7, 2, 4)
        labels = saved["delta_emp"][np.arange(7)[:, None], SOURCES]
        selected = saved["selected_mask"][np.arange(7)[:, None], SOURCES]
    assert np.array_equal(selected, labels > 0)
    expected = torch.from_numpy(selected)
    gain_scale = float(np.sqrt(np.mean(labels ** 2)))
    targets = torch.from_numpy(labels / gain_scale).float()
    assert gain_scale > 0
    alphas = [block["alpha"] for row in reference["audit"].values()
              for block in row["Ridge_both_causal_kfold"].values() if block["alpha"] is not None]
    median_alpha = float(np.median(alphas))
    args.ridge_lambda = median_alpha / reference["windows"]["train"]
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
                             features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
                             enc_in=7, num_workers=0, batch_size=args.batch_size,
                             augmentation_ratio=0, is_training=0, band_method="gaussian_shared")
    backbone = Model(config)
    backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    backbone.to(device).requires_grad_(False).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Backend: {adapter} ({device}); Ridge alpha median={median_alpha:g}; L2={args.ridge_lambda:g}", flush=True)
    data = {name: tensor_data(extract(backbone, data_provider(config, name)[0], args.batch_size, device))
            for name in ("train", "val", "test")}
    assert {key: len(value) for key, value in data.items()} == reference["windows"]
    val, test = (loader(data[split], args.batch_size) for split in ("val", "test"))
    base = {"val": evaluate(None, val, device), "test": evaluate(None, test, device)}
    assert abs(base["test"]["mse_1_96"] - prior["variants"][BASELINE]["test"]["mse_1_96"]) < 1e-6
    assert abs(base["val"]["mse_1_96"] - prior["variants"][BASELINE]["val_mse"]) < 1e-6
    records = {BASELINE: [{"seed": seed, **base} for seed in SEEDS], **{key: [] for key in VARIANTS}}
    report = {
        "backbone": str(checkpoint), "labels": str(test2 / "delta_emp_bands.npz"),
        "device": str(device), "backend": adapter, "windows": reference["windows"], "seeds": list(SEEDS),
        "seq_len": 512, "pred_len": 96, "cross_rank": 4, "gain_rms": gain_scale,
        "ridge_alpha_reference": median_alpha, "training": {k: v for k, v in vars(args).items() if k != "output"},
        "references": {name: reference["results"][name]
                       for name in ("Ridge_low_kfold", "Ridge_both_causal_kfold")},
        "runs": records,
    }

    def save():
        (args.output / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for seed in SEEDS:
        for label, (kind, supervised) in VARIANTS.items():
            torch.manual_seed(seed)
            model = BandGate(kind, gain_scale if supervised else 1.0)
            initialize_utility(model, targets if supervised else None)
            model.to(device)
            if supervised:
                assert torch.equal(model.weights().detach().cpu() > 0, expected)
            initial_gate = gate_audit(model, expected if supervised else None)
            # Isolate the data order for each ablation and seed.
            train = torch.utils.data.DataLoader(data["train"], batch_size=args.batch_size, shuffle=True,
                                                generator=torch.Generator().manual_seed(seed))
            state, epoch, val_result, history = fit(
                model, train, val, targets.to(device) if supervised else None, args, seed, label, device)
            path = args.output / f"{label}_{seed}.pth"
            torch.save(state, path)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            test_result = evaluate(model, test, device)
            record = {"seed": seed, "best_epoch": epoch, "val": val_result, "test": test_result,
                      "utility_parameters": sum(p.numel() for p in model.utility.parameters()),
                      "initial_mask_diff": initial_gate.get("mask_diff_from_oof"), "history": history,
                      "gate": gate_audit(model, expected if supervised else None)}
            assert record["utility_parameters"] == 840
            records[label].append(record)
            save()
            print(f"{label} seed={seed} best={epoch} test={test_result['mse_1_96']:.8f}", flush=True)

    averages = aggregate(records)
    primary = averages["KAN-supervised"]
    improvement_by_block = {block: base["test"]["mse_24h"][block] - primary["test"]["mse_24h"][block]
                            for block in BLOCKS}
    report["mean_by_variant"] = averages
    report["criteria"] = {"mean_test_strictly_below_0_3660": primary["test"]["mse_1_96"] < 0.3660,
                          "improvement_by_block": improvement_by_block,
                          "all_blocks_improve": all(value > 0 for value in improvement_by_block.values())}
    report["criteria"]["passes_round"] = (report["criteria"]["mean_test_strictly_below_0_3660"]
                                            and report["criteria"]["all_blocks_improve"])
    save()
    print(json.dumps({"averages": averages, "criteria": report["criteria"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

