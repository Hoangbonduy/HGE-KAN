"""Run Tier 1 checks, then train and evaluate HGE-KAN EBM on ETTh1 96→96."""

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.HGE_KAN_EBM import Model
from utils.directml import PrimitiveAdam, acquire_directml_device, show_fallback_warnings

SEQ_LEN = PRED_LEN = 96


def run_tier_one():
    print("Tier 1 — mathematical unit tests", flush=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_hge_kan_ebm.py")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.testsRun or not result.wasSuccessful() or result.skipped:
        raise SystemExit("Tier 1 checks did not all pass.")
    return result.testsRun


@torch.no_grad()
def denorm_mse(model, batches, device):
    model.eval()
    sse, elements = 0.0, 0
    for x, y, _, _ in batches:
        forecast = model(x.to(device, dtype=torch.float32))
        target = y.to(device, dtype=torch.float32)
        sse += (forecast - target).square().sum().item()
        elements += target.numel()
    return sse / elements


def fit(model, train, val, args, device):
    adam = PrimitiveAdam if device.type == "privateuseone" else torch.optim.Adam
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = adam(params, lr=args.lr)
    min_lr = getattr(args, "cosine_min_lr", None)
    clip = getattr(args, "grad_clip", None)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - 1), eta_min=min_lr
    ) if min_lr is not None else None)
    criterion = nn.MSELoss()
    best_mse = math.inf
    train_metric = f"train_{model.train_loss}_mse"
    history = []
    patience = getattr(args, "patience", None)
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.train()
        total, windows = 0.0, 0
        for x, y, _, _ in train:
            optimizer.zero_grad(set_to_none=True)
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            if model.uses_revin_training:
                prediction, mean, scale = model(x, return_revin=True)
                y = (y - mean) / scale
            else:
                prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(params, clip, foreach=False)
            optimizer.step()
            total += loss.item() * len(x)
            windows += len(x)
        train_mse = total / windows
        validation = denorm_mse(model, val, device)
        if not (math.isfinite(train_mse) and math.isfinite(validation)):
            raise RuntimeError(f"Non-finite MSE at epoch {epoch}.")
        record = {"epoch": epoch, train_metric: train_mse, "val_denorm_mse": validation}
        if scheduler is not None:
            record["learning_rate"] = optimizer.param_groups[0]["lr"]
        history.append(record)
        if validation < best_mse:
            best_mse, best_epoch = validation, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/{args.epochs} | train {model.train_loss} MSE {train_mse:.8f} | "
              f"val denorm MSE {validation:.8f} | {perf_counter() - start:.2f}s", flush=True)
        if patience is not None and epoch - best_epoch >= patience:
            break
        if scheduler is not None and epoch < args.epochs:
            scheduler.step()
    model.load_state_dict(best_state)
    return best_epoch, best_mse, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-only", action="store_true", help="Run Tier 1 without training.")
    parser.add_argument("--kernel-size", type=int, choices=(9, 13, 25), default=25)
    parser.add_argument("--high-steps", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--train-loss", choices=("denorm", "normalized"), default="denorm")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("directml", "cpu", "cuda"), default="directml")
    parser.add_argument("--gpu", type=int, default=0, help="GPU adapter index.")
    parser.add_argument("--output", type=Path, help="New directory for the checkpoint and metrics.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Epochs, batch size, threads and learning rate must be positive.")

    torch.set_num_threads(args.threads)
    if args.tests_only:
        run_tier_one()
        return

    from data_provider.data_factory import data_provider

    if args.device == "directml":
        show_fallback_warnings()
        # Register DirectML before Tier 1 initializes the autograd engine.
        device, adapter = acquire_directml_device(args.gpu)
    elif args.device == "cuda":
        if not 0 <= args.gpu < torch.cuda.device_count():
            parser.error("CUDA GPU is unavailable.")
        device, adapter = torch.device("cuda", args.gpu), torch.cuda.get_device_name(args.gpu)
    else:
        device, adapter = torch.device("cpu"), "CPU"
    tests_passed = run_tier_one()
    torch.manual_seed(args.seed)
    dataset_path = ROOT / "dataset" / "ETTh1.csv"
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    config = SimpleNamespace(
        task_name="long_term_forecast", data="ETTh1", root_path=str(dataset_path.parent),
        data_path=dataset_path.name, features="M", target="OT", freq="h", embed="timeF",
        seq_len=SEQ_LEN, pred_len=PRED_LEN, label_len=0, enc_in=7,
        ebm_kernel_size=args.kernel_size, ebm_high_steps=args.high_steps,
        ebm_train_loss=args.train_loss,
        batch_size=args.batch_size, num_workers=0, augmentation_ratio=0, seasonal_patterns="Monthly",
    )
    loaders = {split: data_provider(config, split)[1] for split in ("train", "val", "test")}
    model = Model(config).to(device)

    if args.output is None:
        parent = ROOT / "results" / "etth1_96_ebm"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"k{args.kernel_size}_t{args.high_steps}_seed{args.seed}_",
                                       dir=parent))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"ETTh1 {SEQ_LEN}→{PRED_LEN} | {adapter} ({device}) | FIR {args.kernel_size} "
          f"| high steps {args.high_steps} | {args.train_loss} MSE | seed {args.seed}", flush=True)
    best_epoch, best_mse, history = fit(model, loaders["train"], loaders["val"], args, device)
    test_mse = denorm_mse(model, loaders["test"], device)
    if not math.isfinite(test_mse):
        raise RuntimeError("Non-finite test MSE.")

    torch.save(model.cpu().state_dict(), output / "checkpoint.pth")
    summary = {
        "data": config.data, "seq_len": SEQ_LEN, "pred_len": PRED_LEN, "channels": config.enc_in,
        "kernel_size": args.kernel_size, "high_steps": args.high_steps, "seed": args.seed,
        "train_loss": args.train_loss,
        "backend": args.device, "device": str(device), "adapter": adapter,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "tier_one_tests_passed": tests_passed, "best_epoch": best_epoch, "val_denorm_mse": best_mse,
        "test_denorm_mse": test_mse, "history": history,
        "windows": {split: len(loader.dataset) for split, loader in loaders.items()},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Best epoch {best_epoch} | val denorm MSE {best_mse:.8f} | test denorm MSE {test_mse:.8f}", flush=True)
    print(f"Saved checkpoint and summary to {output}", flush=True)


if __name__ == "__main__":
    main()
