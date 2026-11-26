"""Run the isolated CI/CD group-1 ablations on ETTh1 512→96."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from train_etth1_3layers import (
    BLOCKS, ROOT, SEED, Model, acquire_directml_device, data_provider, loader,
    optimizer, show_fallback_warnings, snapshot,
)

VARIANTS = {
    "control": "CI, original train_fit, fixed affine, nonlinear all 96h",
    "1a": "CI, all train, fixed affine, nonlinear all 96h",
    "1b": "CI, all train, learned affine, nonlinear all 96h",
    "1c": "CI, all train, fixed affine, nonlinear first 24h only",
    "1d": "Pure CD, all train, six sources, no target forecast head",
}
PASS_MSE = 0.3765


class Ablation(Model):
    def __init__(self, config, variant):
        super().__init__(config)
        self.variant = variant
        del self.gain_spline
        del self.log_tau
        if variant == "1d":
            del self.forecast_head
        else:
            del self.pair_scale
        self.normalize_layer.requires_grad_(variant == "1b")

    def normalized_forecast(self, history):
        z = self.encoder(history[..., -self.encoder_input_len:])
        if self.variant == "1d":
            # The target contributes no embedding or linear forecast.
            return self.shared_head(self.modulated_sources(z).mean(dim=2))
        linear = self.forecast_head(history)
        if self.variant == "1c":
            day = F.linear(z, self.shared_head.weight[:self.block_size],
                           self.shared_head.bias[:self.block_size])
            return torch.cat((linear[..., :self.block_size] + day, linear[..., self.block_size:]), dim=-1)
        return self.ci_forecast(linear, z)

    def forecast(self, x_enc, x_mark_enc=None, debug_store=None):
        history = self.normalized_history(x_enc)
        forecast = self.normalized_forecast(history)
        return self.normalize_layer(forecast.transpose(1, 2), "denorm")


@torch.no_grad()
def evaluate(model, data, device):
    errors = []
    for x, y, _, _ in data:
        prediction = model(x.float().to(device)).cpu().double()
        errors.append((prediction - y.float().double()).square())
    squared = torch.cat(errors)
    block = squared.reshape(len(squared), model.block_count, model.block_size, model.enc_in)
    return {"mse_1_96": squared.mean().item(),
            "mse_24h": dict(zip(BLOCKS, block.mean(dim=(0, 2, 3)).tolist()))}


def fit(model, training, val, args, device, run_name=None, *, score=evaluate, report_epoch=None, loss_after_inverse=False):
    run_name = model.variant if run_name is None else run_name
    opt = optimizer([p for p in model.parameters() if p.requires_grad], args.lr, device)
    baseline = score(model, val, device)
    best_mse = baseline["mse_1_96"]
    best_epoch = 0
    best_state = snapshot(model)
    history = [{"epoch": 0, "val_mse": best_mse}]
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        total, windows = 0.0, 0
        for x, y, _, _ in training:
            opt.zero_grad()
            normalized = model.normalized_history(x.float().to(device))
            prediction = model.normalized_forecast(normalized)
            truth = y.float().to(device)
            if loss_after_inverse:
                prediction = model.normalize_layer(prediction.transpose(1, 2), "denorm")
            else:
                with torch.no_grad():
                    truth = model.normalize_layer._normalize(truth).transpose(1, 2)
            loss = F.mse_loss(prediction, truth)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            windows += len(x)
        elapsed = perf_counter() - start
        val_mse = score(model, val, device)["mse_1_96"]
        if not (math.isfinite(val_mse) and math.isfinite(total)):
            raise RuntimeError(f"{run_name}: nonfinite loss at epoch {epoch}")
        train_mse = total / windows
        train_metric = "train_mse_after_inverse_revin" if loss_after_inverse else "train_normalized_mse"
        history.append({"epoch": epoch, train_metric: train_mse, "val_mse": val_mse})
        if report_epoch is None:
            print(f"{run_name} epoch {epoch:02d} train={train_mse:.8f} val={val_mse:.8f}", flush=True)
        else:
            report_epoch(epoch, len(training), elapsed, train_mse, val_mse)
        if val_mse < best_mse:
            best_mse, best_epoch, best_state = val_mse, epoch, snapshot(model)
        stale_epochs = epoch - best_epoch
        if stale_epochs and report_epoch is not None:
            print(f"EarlyStopping counter: {stale_epochs} out of {args.patience}", flush=True)
        if stale_epochs >= args.patience:
            if report_epoch is not None:
                print("Early stopping", flush=True)
            break
    model.load_state_dict(best_state)
    return best_state, best_epoch, best_mse, history


@torch.no_grad()
def verify_variant(model, test, device):
    x = next(iter(test))[0].float().to(device)
    history = model.normalized_history(x)
    prediction = model.normalized_forecast(history)
    if model.variant == "1c":
        expected = model.forecast_head(history)
        torch.testing.assert_close(prediction[..., model.block_size:].cpu(),
                                   expected[..., model.block_size:].cpu(), rtol=0, atol=0)
    if model.variant == "1d":
        # In RevIN space, perturbing a target history leaves its own output intact.
        for target in range(model.enc_in):
            perturbed = history.clone()
            perturbed[:, target] = perturbed[:, target] + 2
            actual = model.normalized_forecast(perturbed)[:, target]
            torch.testing.assert_close(actual.cpu(), prediction[:, target].cpu(), rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "results/etth1_HGE_KAN_3layers_512_96_directml/summary.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    prior = json.loads(args.reference.read_text(encoding="utf-8"))
    config = SimpleNamespace(**{**prior["config"], "root_path": str(ROOT / "dataset"),
                                 "batch_size": args.batch_size})
    datasets = {key: data_provider(config, key)[0] for key in ("train", "val", "test")}
    control_count = prior["train_fit_windows"]
    count = len(datasets["train"])
    if count != control_count + prior["train_cal_windows"] + prior["purged_windows"]:
        raise ValueError("The expected original train partition does not match ETTh1.")
    val = loader(datasets["val"], args.batch_size)
    test = loader(datasets["test"], args.batch_size)
    print(f"Backend: {adapter} ({device}); full train={count}; control={control_count}", flush=True)
    references = {"C": prior["references"]["C"], "prior_joint_CI_only": prior["ci_only_test"]}
    report = {"backend": adapter, "device": str(device), "seed": SEED,
              "seq_len": config.seq_len, "pred_len": config.pred_len, "epochs": args.epochs,
              "patience": args.patience, "lr": args.lr, "batch_size": args.batch_size,
              "target_test_mse": PASS_MSE, "references": references, "variants": {}}
    path = args.output / "summary.json"
    for variant, description in VARIANTS.items():
        print(f"{variant}: {description}", flush=True)
        torch.manual_seed(SEED)
        model = Ablation(config, variant).to(device)
        dataset = (Subset(datasets["train"], range(control_count))
                   if variant == "control" else datasets["train"])
        train = loader(dataset, args.batch_size, shuffle=True)
        state, epoch, validation, history = fit(model, train, val, args, device)
        checkpoint = args.output / f"{variant}.pth"
        torch.save(state, checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        verify_variant(model, test, device)
        scores = evaluate(model, test, device)
        report["variants"][variant] = {
            "description": description, "train_windows": len(dataset), "best_epoch": epoch,
            "val_mse": validation, "test": scores, "passes_target": scores["mse_1_96"] <= PASS_MSE,
            "affine_weight": model.normalize_layer.affine_weight.detach().cpu().tolist(),
            "affine_bias": model.normalize_layer.affine_bias.detach().cpu().tolist(),
            "history": history,
        }
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{variant} best={epoch} TEST={scores['mse_1_96']:.8f}, "
              f"73–96={scores['mse_24h']['73-96']:.8f}", flush=True)


if __name__ == "__main__":
    main()

