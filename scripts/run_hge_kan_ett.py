"""Train or evaluate the three-block HGE-KAN on ETT using DirectML."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from threadpoolctl import threadpool_limits

from exp.exp_basic import LazyModelDict
from layers.BandBackbone import BandBackbone
from layers.BandGate import HGE_KAN_TAU
from run_etth1_2c_step2_ridge import BANDS
from run_etth1_2c_test3_band_gate import SEEDS
from run_hge_kan_aligned_comparison import (
    ALPHA_METHOD, EPOCHS, RELATIVE_ALPHA_BOUNDS, TRAINING, extract, fit_cross_head, load_or_compute_labels,
    select_alpha, supervision, training_tensors,
)
from run_etth1_group1 import fit
from run_etth1_ridge_oracle_96 import CHANNEL_NAMES
from train_etth1_3layers import (
    ROOT, acquire_directml_device, data_provider, loader, show_fallback_warnings,
)
from utils.print_args import print_staged_forecast_args

DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
HORIZONS = (96, 192, 336, 720)
DEFAULT_SEQ_LEN = 512
BACKBONE = SimpleNamespace(lr=0.001, epochs=50, patience=10, batch_size=128)
CROSS_PATIENCE = 10
LOCK = ROOT / "configs/hge_kan_brent.lock.json"


def report_epoch(epoch, steps, elapsed, training, validation=None):
    print(f"Epoch: {epoch} cost time: {elapsed:.4f}s", flush=True)
    message = f"Epoch: {epoch}, Steps: {steps} | Train Loss: {training:.7f}"
    if validation is not None:
        message += f" Vali Loss: {validation:.7f}"
    print(message, flush=True)


@torch.no_grad()
def score(model, batches, device, *, include_mae=False, reference=None, blocks=None):
    squared_total, absolute_total, delta_total, count = 0.0, 0.0, 0.0, 0
    block_sse = torch.zeros(blocks, dtype=torch.float64) if blocks is not None else None
    for x, y, _, _ in batches:
        x = x.float().to(device)
        forecast = model(x).cpu().double()
        if reference is not None:
            delta_total += (forecast - reference(x).cpu().double()).abs().sum().item()
        error = y.float().double() - forecast
        squared = error.square()
        squared_total += squared.sum().item()
        if block_sse is not None:
            block_sse += squared.reshape(len(error), blocks, -1, error.shape[-1]).sum(dim=(0, 2, 3))
        if include_mae:
            absolute_total += error.abs().sum().item()
        count += forecast.numel()
    result = {"mse_1_96": squared_total / count}
    if include_mae:
        result["mae"] = absolute_total / count
    if reference is not None:
        result["mean_abs_delta"] = delta_total / count
    if block_sse is not None:
        result["mse_by_block"] = (block_sse / (count // blocks)).tolist()
    return result


def save_checkpoint(state, path):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        torch.save(state, temporary)
        temporary.replace(path)


def checkpoint_paths(output):
    return output / "1B-fixed.pth", {
        seed: output / f"KAN-supervised_{seed}.pth" for seed in SEEDS
    }


def checkpoints_ready(backbone_path, cross_paths):
    return backbone_path.is_file() and all(path.is_file() for path in cross_paths.values())


def fit_backbone(config, train, val, path, device):
    torch.manual_seed(SEEDS[0])
    backbone = BandBackbone(config).to(device)
    training = loader(train, BACKBONE.batch_size, shuffle=True)
    validation = loader(val, BACKBONE.batch_size)
    print("\n>>>>>>>start training : 1B-fixed (backbone)>>>>>>>>>>>>>>>>>>>>>>>>>>", flush=True)
    print("Train Loss / Vali Loss: MSE after inverse RevIN", flush=True)
    state, epoch, best, _ = fit(backbone, training, validation, BACKBONE, device,
                                "1B-fixed", score=score, report_epoch=report_epoch,
                                loss_after_inverse=True)
    save_checkpoint(state, path)
    print(f"Best epoch: {epoch} | Vali Loss: {best:.7f}", flush=True)
    return epoch


def write_json(path, payload):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def locked_case(data, seq_len, horizon):
    manifest = json.loads(LOCK.read_text(encoding="utf-8"))
    case = manifest["cases"].get(f"{data}_{seq_len}_{horizon}")
    if case is None:
        return None

    def verified_path(pin):
        path = ROOT / pin["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"Locked artifact hash changed: {path}")
        return path

    verified_path(case["dataset"])
    backbone = verified_path(case["backbone"])
    crosses = {seed: verified_path(case["cross_checkpoints"][str(seed)]) for seed in SEEDS}
    return backbone, crosses, case["alpha_selection"]


def load_or_fit(model, config, train, val, output, device):
    backbone, crosses = checkpoint_paths(output)
    selection_path = output / "alpha_selection.json"
    labels_path = output / "delta_emp_bands.npz"
    protocol_path = output / "protocol.json"
    if not backbone.is_file():
        if protocol_path.exists() or any(path.exists() for path in crosses.values()) or labels_path.exists():
            raise ValueError(f"Missing backbone for saved cross-branch artifacts in {output}")
        fit_backbone(config, train, val, backbone, device)

    dataset = Path(config.root_path) / config.data_path
    protocol = {
        "data": config.data, "seq_len": config.seq_len, "pred_len": config.pred_len,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "backbone_sha256": hashlib.sha256(backbone.read_bytes()).hexdigest(),
        "alpha_method": ALPHA_METHOD, "relative_alpha_bounds": list(RELATIVE_ALPHA_BOUNDS),
        "batch_size": config.batch_size, "seeds": list(SEEDS), "epochs": EPOCHS,
        "tau": HGE_KAN_TAU, "training": vars(TRAINING),
    }
    if protocol_path.is_file():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Saved cross-branch artifacts use a different protocol in {output}")
    else:
        if labels_path.exists() or selection_path.exists() or any(path.exists() for path in crosses.values()):
            raise ValueError(f"Cross-branch artifacts lack provenance in {output}")
        write_json(protocol_path, protocol)

    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else None
    if checkpoints_ready(backbone, crosses):
        if selection is None:
            raise ValueError(f"Missing alpha selection for saved checkpoints in {output}")
        print("Using saved Brent checkpoints", flush=True)
        return backbone, crosses, selection

    model.backbone.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
    model.backbone.eval().requires_grad_(False)
    train_data = extract(model.backbone, loader(train, config.batch_size), device)
    val_data = extract(model.backbone, loader(val, config.batch_size), device)
    with threadpool_limits(limits=2):
        labels = load_or_compute_labels(train_data, model.cross.blocks, labels_path)
        if selection is None:
            alpha, search = select_alpha(train_data, val_data, labels > 0)
            selection = {
                "alpha_selected": alpha, "ridge_alpha_optimization": search,
                "lambda_l2": alpha / train_data.residual.size,
            }
            write_json(selection_path, selection)
    targets, mask = supervision(labels)
    tensors = training_tensors(train_data)
    alpha = selection["alpha_selected"]
    print(f"HGE_KAN | Brent alpha={alpha:.9g}", flush=True)
    for seed, path in crosses.items():
        if not path.is_file():
            print(f"\n>>>>>>>start training : HGE_KAN cross branch (seed {seed})>>>>>>>>>>>>>>>>>>>>>>>>>>", flush=True)
            print(f"Max epochs: {EPOCHS} | Patience: {CROSS_PATIENCE} | "
                  "Train/Vali Loss: MSE after inverse RevIN", flush=True)
            fit_cross_head(tensors, targets, mask, alpha, model.cross.block_size, config.batch_size,
                           seed, device, path, "HGE_KAN", report_epoch=report_epoch,
                           val_data=val_data, patience=CROSS_PATIENCE)
    return backbone, crosses, selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=DATASETS, required=True)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN,
                        help=f"Input window length (default: {DEFAULT_SEQ_LEN})")
    parser.add_argument("--pred-len", choices=HORIZONS, type=int, required=True)
    parser.add_argument("--directml", type=int, default=0)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true", help="Require saved checkpoints and score them")
    mode.add_argument("--backbone-only", action="store_true", help="Fit and score 1B-fixed in a separate run")
    mode.add_argument("--compare-aligned", action="store_true", help="Compare aligned Spline-KAN heads on a saved backbone")
    args = parser.parse_args()
    if args.seq_len < 1:
        parser.error("--seq-len must be positive")
    if args.compare_aligned:
        from run_hge_kan_aligned_comparison import run

        run(args.data, args.pred_len, args.directml, args.output, seq_len=args.seq_len)
        return
    run_name = f"hge_kan_{args.data.lower()}_{args.seq_len}_{args.pred_len}_directml"
    run_name += "_backbone_inverse_revin" if args.backbone_only else "_brent"
    output = args.output or ROOT / "results" / run_name
    reference = (locked_case(args.data, args.seq_len, args.pred_len)
                 if not args.backbone_only and args.output is None else None)
    checkpoint_source = LOCK if reference is not None else output
    local_backbone, local_crosses = checkpoint_paths(output)
    ready = reference is not None or checkpoints_ready(local_backbone, local_crosses)
    if args.evaluate_only and not ready:
        parser.error("--evaluate-only requires the backbone and all three cross checkpoints")
    is_training = not local_backbone.is_file() if args.backbone_only else not ready
    config = SimpleNamespace(data=args.data, data_path=f"{args.data}.csv", root_path=str(ROOT / "dataset"),
                             seq_len=args.seq_len, pred_len=args.pred_len, label_len=0,
                             task_name="long_term_forecast", features="M", target="OT",
                             freq="15min" if args.data.startswith("ETTm") else "h", embed="timeF",
                             seasonal_patterns="Monthly", enc_in=len(CHANNEL_NAMES), num_workers=0,
                             batch_size=512, augmentation_ratio=0, band_method="gaussian_shared",
                             model="HGE_KAN", model_id=f"{args.data}_{args.seq_len}_{args.pred_len}",
                             is_training=is_training, checkpoints=checkpoint_source, inverse=False)
    print_staged_forecast_args(
        config,
        model_rows=(
            (("Enc In", config.enc_in), ("Forecast Blocks", BandBackbone.block_count)),
            (("Low Rank", BandBackbone.low_rank), ("High Rank", BandBackbone.high_rank)),
            (("Gaussian Kernel", BandBackbone.kernel_size), ("Projection", "Direct linear")),
            (("Gate", "1D Spline-KAN"), ("Steps per Block", config.pred_len // BandBackbone.block_count)),
        ),
        run_rows=(
            (("Num Workers", config.num_workers), ("Seeds", ", ".join(map(str, SEEDS)))),
            (("Backbone Max Epochs", BACKBONE.epochs), ("Cross Max Epochs", EPOCHS)),
            (("Backbone Batch Size", BACKBONE.batch_size), ("Cross Batch Size", config.batch_size)),
            (("Backbone LR", BACKBONE.lr), ("Cross LR", TRAINING.cross_lr)),
            (("Backbone Patience", BACKBONE.patience), ("Cross Patience", CROSS_PATIENCE)),
            (("Utility LR", TRAINING.utility_lr), ("Cross Scheduler", "CosineAnnealingLR")),
            (("Loss", "MSE after inverse RevIN"), ("L2 Alpha", "Brent/SVD on val")),
        ),
        gpu_rows=(
            (("Use GPU", 1), ("GPU", args.directml)),
            (("Backend", "DirectML"), ("Use Multi GPU", 0)),
        ),
    )
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = acquire_directml_device(args.directml)
    print(f"Use GPU: DirectML ({adapter}), device={device}", flush=True)
    model_class = LazyModelDict({config.model: "models.HGE_KAN"})[config.model]
    model = model_class(config).to(device)
    output.mkdir(parents=True, exist_ok=True)
    train, val, test_data = (data_provider(config, split)[0] for split in ("train", "val", "test"))
    print("Test metrics are computed after the checkpoints are ready.", flush=True)
    validation, test = (loader(dataset, config.batch_size) for dataset in (val, test_data))
    report = {
        "dataset": args.data, "seq_len": args.seq_len, "pred_len": args.pred_len,
        "backend": adapter, "device": str(device), "forecast_blocks": model.cross.blocks,
        "steps_per_block": model.cross.block_size,
    }
    if args.backbone_only:
        if not local_backbone.is_file():
            report["backbone_best_epoch"] = fit_backbone(config, train, val, local_backbone, device)
        backbone, crosses = local_backbone, {}
        report["backbone_train_loss"] = "mse_after_inverse_revin"
    else:
        if reference is not None:
            backbone, crosses, selection = reference
            print("Using locked HGE-KAN Brent checkpoints", flush=True)
        else:
            backbone, crosses, selection = load_or_fit(model, config, train, val, output, device)
        report.update(alpha_method=ALPHA_METHOD, tau=HGE_KAN_TAU, **selection)
        print(f"Selected alpha: {selection['alpha_selected']:.9g}", flush=True)

    model.backbone.load_state_dict(torch.load(backbone, map_location="cpu", weights_only=True))
    model.backbone.eval()
    backbone_val = score(model.backbone, validation, device)["mse_1_96"]
    backbone_score = score(model.backbone, test, device, include_mae=True, blocks=model.cross.blocks)
    backbone_test = backbone_score["mse_1_96"]
    report.update(backbone=str(backbone), backbone_val_mse=backbone_val, backbone_test_mse=backbone_test,
                  backbone_test_mae=backbone_score["mae"], backbone_test_mse_by_block=backbone_score["mse_by_block"])
    print(f"1B-fixed | Vali MSE {backbone_val:.9f} | Test MSE {backbone_test:.9f}", flush=True)

    if crosses:
        mse_by_seed, mae_by_seed, delta_by_seed, gates_by_seed, blocks_by_seed = {}, {}, {}, {}, {}
        for seed, path in crosses.items():
            print(f"\n>>>>>>>testing : HGE_KAN seed {seed}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<", flush=True)
            model.load_pretrained(backbone, path).eval()
            metrics = score(model, test, device, include_mae=True, reference=model.backbone,
                            blocks=model.cross.blocks)
            blocks_by_seed[seed] = metrics["mse_by_block"]
            mse_by_seed[seed], mae_by_seed[seed] = metrics["mse_1_96"], metrics["mae"]
            delta_by_seed[seed] = metrics["mean_abs_delta"]
            with torch.no_grad():
                weights = model.cross.weights().cpu() > 0
                gates_by_seed[seed] = {band: int(weights[:, :, index].sum()) for index, band in enumerate(BANDS)}
            print(f"mse:{mse_by_seed[seed]:.9f}, mae:{mae_by_seed[seed]:.9f}", flush=True)
        test_mse, test_mae = mean(mse_by_seed.values()), mean(mae_by_seed.values())
        report.update(
            test_mse_by_seed=mse_by_seed, test_mse_mean=test_mse,
            test_mae_by_seed=mae_by_seed, test_mae_mean=test_mae,
            cross_checkpoints={seed: str(path) for seed, path in crosses.items()},
            open_gates={band: mean(counts[band] for counts in gates_by_seed.values()) for band in BANDS},
            open_gates_low=mean(counts["low"] for counts in gates_by_seed.values()),
            open_gates_high=mean(counts["high"] for counts in gates_by_seed.values()),
            mean_abs_delta=mean(delta_by_seed.values()),
            test_mse_by_block=[mean(values) for values in zip(*blocks_by_seed.values())],
        )
        print(f"\nMean over {len(crosses)} seeds | mse:{test_mse:.9f}, mae:{test_mae:.9f}", flush=True)
    else:
        report.update(open_gates=dict.fromkeys(BANDS, 0), open_gates_low=0, open_gates_high=0, mean_abs_delta=0.0)

    summary = output / "summary.json"
    if summary.is_file() and args.backbone_only:
        previous = json.loads(summary.read_text(encoding="utf-8"))
        report = {**previous, **report}
    write_json(summary, report)
    print(f"Results: {summary}", flush=True)


if __name__ == "__main__":
    main()
