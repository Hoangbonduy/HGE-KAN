"""Train and evaluate HGE_KAN_3layers on ETTh1 512→96."""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from models.HGE_KAN_3layers import Model
from utils.directml import PrimitiveAdam, acquire_directml_device, show_fallback_warnings

SEED = 2021
CHANNELS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
BLOCKS = ("1-24", "25-48", "49-72", "73-96")


def loader(dataset, batch_size, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED), num_workers=0)


def optimizer(parameters, lr, device):
    cls = PrimitiveAdam if device.type == "privateuseone" else torch.optim.Adam
    return cls(parameters, lr=lr)


def encoded_batch(model, x, y, device):
    backbone, z = model.encode(x.float().to(device))
    truth = y.float().to(device)
    target = model.normalize_layer._normalize(truth).transpose(1, 2)
    return backbone, z, target, truth


def warm_ci(model, fit_loader, args, device):
    parameters = [*model.forecast_head.parameters(), *model.encoder.parameters(),
                  *model.shared_head.parameters()]
    opt = optimizer(parameters, args.lr, device)
    for epoch in range(1, args.ci_epochs + 1):
        losses = []
        for x, y, _, _ in fit_loader:
            opt.zero_grad()
            backbone, z, truth, _ = encoded_batch(model, x, y, device)
            loss = F.mse_loss(model.ci_forecast(backbone, z), truth)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"CI {epoch:02d} normalized MSE={np.mean(losses):.8f}", flush=True)


@torch.no_grad()
def residual_data(model, data, device):
    embeddings, residuals = [], []
    for x, y, _, _ in data:
        backbone, z, truth, _ = encoded_batch(model, x, y, device)
        embeddings.append(z.cpu())
        residuals.append((truth - model.ci_forecast(backbone, z)).cpu())
    return TensorDataset(torch.cat(embeddings), torch.cat(residuals))


def fit_pairs(model, data, args, device):
    model.shared_head.requires_grad_(False)
    opt = optimizer([model.pair_scale], args.lr, device)
    for epoch in range(1, args.pair_epochs + 1):
        losses = []
        for z, residual in data:
            z, residual = z.to(device), residual.to(device)
            opt.zero_grad()
            error = model.single_source_deltas(z) - residual.unsqueeze(2)
            mse = error.square().mean()
            loss = mse + args.l2 * model.pair_scale.square().mean()
            loss.backward()
            opt.step()
            losses.append(mse.item())
        print(f"Pairs {epoch:02d} normalized MSE={np.mean(losses):.8f}", flush=True)
    model.shared_head.requires_grad_(True)


@torch.no_grad()
def calibrate(model, data, device):
    total = None
    count = 0
    for z, residual in data:
        z, residual = z.to(device), residual.to(device).unsqueeze(2)
        after = residual - model.single_source_deltas(z)
        gain = (residual.square() - after.square()).cpu().double()
        by_block = gain.reshape(len(z), model.enc_in, model.source_count,
                                model.block_count, model.block_size).mean(dim=-1).sum(dim=0)
        total = by_block if total is None else total + by_block
        count += len(z)
    return (total / count).float().to(device)


def warm_gain(model, labels, scale, args, device):
    opt = optimizer(model.gain_spline.parameters(), 0.003, device)
    for _ in range(args.gain_steps):
        opt.zero_grad()
        loss = F.mse_loss(model.gains(), labels) / scale
        loss.backward()
        opt.step()
    print(f"Gain warmup MSE={F.mse_loss(model.gains(), labels).item():.8g}", flush=True)


@torch.no_grad()
def evaluate(model, data, device, ci_only=False):
    errors = []
    for x, y, _, _ in data:
        backbone, z = model.encode(x.float().to(device))
        norm = model.ci_forecast(backbone, z) if ci_only else model.normalized_prediction(backbone, z)
        prediction = model.normalize_layer(norm.transpose(1, 2), "denorm").cpu().double()
        errors.append((prediction - y.float().double()).square())
    error = torch.cat(errors)
    block_mse = error.reshape(len(error), model.block_count, model.block_size, model.enc_in)
    return {"mse_1_96": error.mean().item(),
            "mse_24h": dict(zip(BLOCKS, block_mse.mean(dim=(0, 2, 3)).tolist()))}


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def fit_joint(model, train, val, labels, gain_scale, args, device):
    opt = optimizer([p for p in model.parameters() if p.requires_grad], args.joint_lr, device)
    initial = evaluate(model, val, device)
    best = {"epoch": 0, "val": initial}
    state = snapshot(model)
    history = [{"epoch": 0, "val_mse": initial["mse_1_96"]}]
    for epoch in range(1, args.epochs + 1):
        totals = np.zeros(3, dtype=np.float64)
        count = 0
        for x, y, _, _ in train:
            opt.zero_grad()
            backbone, z, target, _ = encoded_batch(model, x, y, device)
            prediction = model.normalized_prediction(backbone, z)
            forecast_loss = F.mse_loss(prediction, target)
            gain_loss = F.mse_loss(model.gains(), labels)
            l2 = model.pair_scale.square().mean()
            (forecast_loss + args.gain_weight * gain_loss / gain_scale + args.l2 * l2).backward()
            opt.step()
            totals += np.array([forecast_loss.item(), gain_loss.item(), l2.item()]) * len(x)
            count += len(x)
        val_scores = evaluate(model, val, device)
        entry = {"epoch": epoch, "val_mse": val_scores["mse_1_96"],
                 **dict(zip(("normalized_mse", "gain_mse", "pair_mean_square"), (totals / count).tolist()))}
        if not all(math.isfinite(value) for value in entry.values()):
            raise RuntimeError(f"Nonfinite joint losses at epoch {epoch}.")
        history.append(entry)
        print(f"Joint {epoch:02d} train={entry['normalized_mse']:.8f} "
              f"val={entry['val_mse']:.8f} gain_mse={entry['gain_mse']:.8g}", flush=True)
        if entry["val_mse"] < best["val"]["mse_1_96"]:
            best = {"epoch": epoch, "val": val_scores}
            state = snapshot(model)
        if epoch - best["epoch"] >= args.patience:
            break
    model.load_state_dict(state)
    return best, history


def gate_report(model, empirical):
    with torch.no_grad():
        weights = model.mixing_weights().cpu()
        gains = model.gains().cpu()
        tau = model.tau().cpu().flatten()
        sums = weights.sum(dim=1)
        assert torch.all((sums >= 0) & (sums < 1))
        assert torch.all(tau > 0)
        audit = {}
        for target, name in enumerate(CHANNELS):
            source_ids = model.source_indices[target].cpu().tolist()
            audit[name] = {
                "tau": tau[target].item(),
                "sources": [CHANNELS[source] for source in source_ids],
                "empirical_gains": empirical[target].cpu().tolist(),
                "spline_gains": gains[target].tolist(),
                "weights": weights[target].tolist(),
                "weight_sums": dict(zip(BLOCKS, sums[target].tolist())),
            }
    return {"blocks": list(BLOCKS), "by_target": audit,
            "mean_weight_sum": dict(zip(BLOCKS, sums.mean(dim=0).tolist())),
            "closed_targets": dict(zip(BLOCKS, (sums == 0).sum(dim=0).tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=ROOT / "results/etth1_C_ridge_oracle_96/summary.json")
    parser.add_argument("--directml", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ci-epochs", type=int, default=20)
    parser.add_argument("--pair-epochs", type=int, default=12)
    parser.add_argument("--gain-steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--joint-lr", type=float, default=0.0003)
    parser.add_argument("--l2", type=float, default=0.1)
    parser.add_argument("--gain-weight", type=float, default=0.1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    print(f"Backend: {adapter} ({device})", flush=True)
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
                             features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
                             enc_in=7, num_workers=0, batch_size=args.batch_size, augmentation_ratio=0,
                             is_training=0)
    reference = json.loads(args.references.read_text(encoding="utf-8"))
    datasets = {name: data_provider(config, name)[0] for name in ("train", "val", "test")}
    if {key: len(value) for key, value in datasets.items()} != reference["windows"]:
        raise ValueError("Reference benchmark uses different split sizes.")
    cal_start = len(datasets["train"]) * 4 // 5
    purge = config.seq_len + config.pred_len - 1
    fit_end = cal_start - purge
    fit = Subset(datasets["train"], range(fit_end))
    cal = Subset(datasets["train"], range(cal_start, len(datasets["train"])))
    print(f"train_fit={len(fit)}, train_cal={len(cal)}, purge={purge}", flush=True)
    train = loader(fit, args.batch_size, shuffle=True)
    val = loader(datasets["val"], args.batch_size)
    test = loader(datasets["test"], args.batch_size)
    model = Model(config).to(device)
    warm_ci(model, train, args, device)
    pair_data = residual_data(model, loader(fit, args.batch_size), device)
    fit_pairs(model, loader(pair_data, args.batch_size, shuffle=True), args, device)
    del pair_data
    cal_data = residual_data(model, loader(cal, args.batch_size), device)
    empirical = calibrate(model, loader(cal_data, args.batch_size), device)
    del cal_data
    gain_scale = max(empirical.square().mean().item(), 1e-8)
    warm_gain(model, empirical, gain_scale, args, device)
    best, history = fit_joint(model, train, val, empirical, gain_scale, args, device)
    scores = evaluate(model, test, device)
    ci_scores = evaluate(model, test, device, ci_only=True)
    comparisons = {name: reference["test1"]["test"][name] for name in ("C", "Ridge_causal")}
    report = {"backend": adapter, "device": str(device), "seed": SEED,
              "config": vars(config), "training": {k: v for k, v in vars(args).items()
                                                    if k not in ("output", "references")},
              "train_fit_windows": len(fit), "train_cal_windows": len(cal), "purged_windows": purge,
              "validation_windows": len(datasets["val"]), "test_windows": len(datasets["test"]),
              "parameters": {"all": sum(p.numel() for p in model.parameters()),
                             "pair": model.pair_scale.numel(),
                             "gain_spline": sum(p.numel() for p in model.gain_spline.parameters()),
                             "tau": model.log_tau.numel()},
              "best": best, "history": history, "test": scores, "ci_only_test": ci_scores,
              "references": {"path": str(args.references), "checkpoint": reference["checkpoint"], **comparisons},
              "relative_test_improvement_pct": {
                  name: 100 * (1 - scores["mse_1_96"] / metrics["mse_1_96"])
                  for name, metrics in comparisons.items()},
              "gate": gate_report(model, empirical)}
    state = snapshot(model)
    torch.save(state, args.output / "checkpoint.pth")
    readback = Model(config).to(device)
    readback.load_state_dict(torch.load(args.output / "checkpoint.pth", map_location="cpu", weights_only=True))
    with torch.no_grad():
        x = next(iter(test))[0].float().to(device)
        torch.testing.assert_close(model(x).cpu(), readback(x).cpu(), rtol=0, atol=0)
        backbone, z = readback.encode(x)
        ci = readback.ci_forecast(backbone, z)
        for parameter in readback.gain_spline.parameters():
            parameter.zero_()
        torch.testing.assert_close(ci.cpu(), readback.normalized_prediction(backbone, z).cpu(), rtol=0, atol=0)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"best": best, "test": scores, "ci_only_test": ci_scores,
                      "relative_test_improvement_pct": report["relative_test_improvement_pct"],
                      "gate_totals": report["gate"]["mean_weight_sum"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

