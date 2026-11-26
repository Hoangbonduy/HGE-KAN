"""Retest the band gate with purged train-only model selection and final cosine training."""

import argparse
import itertools
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from run_etth1_2c_step2_ridge import BANDS, PRIOR, Split, extract
from run_etth1_2c_test2_kfold import blocked_folds, calculate_oof, PURGE
from run_etth1_2c_test3_band_gate import (
    BASELINE, SEEDS, VARIANTS, evaluate, gate_audit, initialize_utility, tensor_data,
)
from run_etth1_ridge_oracle_96 import BLOCKS, CHANNEL_NAMES, SOURCES
from train_etth1_3layers import (
    ROOT, acquire_directml_device, data_provider, loader, optimizer, show_fallback_warnings, snapshot,
)
from models.HGE_KAN_2c_bands import Model
from models.HGE_KAN_3layers_band_gate import BandGate

ALPHAS = (1000, 10000, 100000)
RANKS = (2, 4)


def subset(split, indices):
    return Split({name: values[indices] for name, values in split.bottlenecks.items()},
                 split.residual_norm[indices], split.residual[indices], split.scale[indices])


def prepare_targets(matrix):
    values = matrix[np.arange(len(CHANNEL_NAMES))[:, None], SOURCES]
    positive_max = float(values.max())
    if positive_max <= 0:
        raise ValueError("Empirical gain labels contain no positive entries.")
    return torch.from_numpy(values / positive_max).float(), positive_max


def instantiate(label, rank, seed, targets, scale, device):
    kind, supervised = VARIANTS[label]
    torch.manual_seed(seed)
    model = BandGate(kind, scale if supervised else 1.0, rank=rank)
    initialize_utility(model, targets if supervised else None)
    with torch.no_grad():
        model.log_tau.fill_(math.log(math.expm1(0.01)))
    model.to(device)
    if supervised:
        assert torch.equal(model.weights().detach().cpu() > 0, targets > 0)
    return model


def train_cosine(model, data, targets, alpha, epochs, batch_size, seed, device, args, label, *,
                 report_epoch=None, loss_after_inverse=False, validate=None, patience=None):
    train = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True,
                                        generator=torch.Generator().manual_seed(seed))
    cross = model.cross_parameters()
    optimizers = (optimizer(cross, args.cross_lr, device),
                  optimizer(model.utility.parameters(), args.utility_lr, device))
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0)
                 for opt in optimizers]
    targets = targets.to(device) if targets is not None else None
    output_count = model.targets * model.blocks * model.block_size
    l2_coefficient = alpha / (len(data) * output_count)
    last_mse = None
    best_mse, best_epoch, best_state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        total = 0.0
        for low, high, residual, *extra in train:
            low, high, residual = (value.to(device) for value in (low, high, residual))
            for opt in optimizers:
                opt.zero_grad()
            weights = model.weights()
            delta = model(low, high, weights)
            if loss_after_inverse:
                delta = delta * extra[0].to(device)
            mse = F.mse_loss(delta, residual)
            loss = mse + l2_coefficient * output_count * model.effective_l2(weights)
            if targets is not None:
                loss = loss + args.beta * F.mse_loss(model.standardized_gain(), targets)
            loss.backward()
            for opt in optimizers:
                opt.step()
            total += mse.item() * len(low)
        last_mse = total / len(data)
        if not math.isfinite(last_mse):
            raise RuntimeError(f"Nonfinite training MSE for {label} at epoch {epoch}")
        for schedule in schedules:
            schedule.step()
        val_mse = validate(model) if validate is not None else None
        if report_epoch is not None:
            elapsed = perf_counter() - start
            if val_mse is None:
                report_epoch(epoch, len(train), elapsed, last_mse)
            else:
                report_epoch(epoch, len(train), elapsed, last_mse, val_mse)
        elif label and (epoch % 10 == 0 or epoch == epochs):
            space = "post-RevIN" if loss_after_inverse else "normalized"
            print(f"{label} epoch {epoch:02d}/{epochs} {space} train MSE={last_mse:.8f}", flush=True)
        if val_mse is not None:
            if not math.isfinite(val_mse):
                raise RuntimeError(f"Nonfinite validation MSE for {label} at epoch {epoch}")
            if val_mse < best_mse:
                best_mse, best_epoch, best_state = val_mse, epoch, snapshot(model)
            else:
                stale_epochs = epoch - best_epoch
                print(f"EarlyStopping counter: {stale_epochs} out of {patience}", flush=True)
                if stale_epochs >= patience:
                    print("Early stopping", flush=True)
                    break
    final_lrs = [opt.param_groups[0]["lr"] for opt in optimizers]
    if epoch == epochs:
        assert max(final_lrs) <= 1e-12
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Best epoch: {best_epoch} | Vali Loss: {best_mse:.7f}", flush=True)
    return {"epochs": epoch, "last_train_mse_norm": last_mse, "final_lrs": final_lrs,
            "lambda_on_sum_squared_effective_coefficients": l2_coefficient}


def pooled(folds):
    total = sum(record["holdout_windows"] for record in folds)
    return {
        "mse_1_96": sum(record["holdout_windows"] * record["score"]["mse_1_96"] for record in folds) / total,
        "mse_24h": {block: sum(record["holdout_windows"] * record["score"]["mse_24h"][block]
                               for record in folds) / total for block in BLOCKS},
    }


def tune(train, reference, args, device):
    combinations = list(itertools.product(ALPHAS, RANKS))
    primary = "KAN-supervised"
    scores = {combo: [] for combo in combinations}
    base_scores, cached = [], []
    for number, (holdout, fit, _, _) in enumerate(blocked_folds(len(train.residual)), 1):
        previous = reference["folds"][number - 1]
        assert previous["holdout_inclusive"] == [int(holdout[0]), int(holdout[-1])]
        assert previous["fit_windows"] == len(fit)
        fold_train = subset(train, fit)
        # Rebuild the gain supervision exclusively inside the outer fitting fold.
        with threadpool_limits(limits=2):
            inner_gains, _, _, _ = calculate_oof(fold_train)
        targets, scale = prepare_targets(inner_gains.mean(axis=0))
        fit_data = tensor_data(fold_train)
        held_data = loader(tensor_data(subset(train, holdout)), args.batch_size)
        cached.append((number, len(holdout), fit_data, held_data, targets, scale))
        base_scores.append({"fold": number, "holdout_windows": len(holdout),
                            "score": evaluate(None, held_data, device)})
        for alpha, rank in combinations:
            model = instantiate(primary, rank, SEEDS[0], targets, scale, device)
            train_cosine(model, fit_data, targets, alpha, args.cv_epochs, args.batch_size, SEEDS[0],
                         device, args, None)
            result = evaluate(model, held_data, device)
            scores[alpha, rank].append({"fold": number, "holdout_windows": len(holdout), "score": result})
            print(f"CV fold={number} alpha={alpha} rank={rank} OOF={result['mse_1_96']:.8f}", flush=True)
    grid = [{"alpha": alpha, "rank": rank, "oof": pooled(scores[alpha, rank]),
             "folds": scores[alpha, rank]} for alpha, rank in combinations]
    selected = min(grid, key=lambda row: row["oof"]["mse_1_96"])
    print(f"Selected alpha={selected['alpha']} rank={selected['rank']} "
          f"OOF={selected['oof']['mse_1_96']:.8f}", flush=True)
    diagnostics = {BASELINE: pooled(base_scores), primary: selected["oof"]}
    for label, (_, supervised) in VARIANTS.items():
        if label == primary:
            continue
        fold_scores = []
        for number, size, fit_data, held_data, targets, scale in cached:
            model = instantiate(label, selected["rank"], SEEDS[0], targets, scale, device)
            train_cosine(model, fit_data, targets if supervised else None, selected["alpha"], args.cv_epochs,
                         args.batch_size, SEEDS[0], device, args, None)
            score = evaluate(model, held_data, device)
            fold_scores.append({"fold": number, "holdout_windows": size, "score": score})
            print(f"OOF diagnostic {label} fold={number} MSE={score['mse_1_96']:.8f}", flush=True)
        diagnostics[label] = pooled(fold_scores)
    return grid, selected, diagnostics


@torch.no_grad()
def mean_abs_delta(model, batches, device):
    weights = model.weights()
    total, count = 0.0, 0
    for low, high, _, _, scale in batches:
        delta = model(low.to(device), high.to(device), weights).cpu().double()
        total += (delta * scale.double()).abs().sum().item()
        count += delta.numel()
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directml", type=int)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--cv-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cross-lr", type=float, default=0.003)
    parser.add_argument("--utility-lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    show_fallback_warnings()
    device, adapter = (torch.device("cpu"), "CPU") if args.directml is None else acquire_directml_device(args.directml)
    checkpoint = PRIOR / "1B-fixed.pth"
    label_dir = ROOT / "results/etth1_2c_test2_kfold_directml"
    reference = json.loads((label_dir / "summary.json").read_text(encoding="utf-8"))
    with np.load(label_dir / "delta_emp_bands.npz", allow_pickle=False) as saved:
        for name, expected in (("target_names", CHANNEL_NAMES), ("source_names", CHANNEL_NAMES),
                               ("band_names", BANDS), ("block_names", BLOCKS)):
            assert saved[name].tolist() == list(expected)
        targets, scale = prepare_targets(saved["delta_emp"])
        np.testing.assert_array_equal((targets > 0).numpy(),
                                      saved["selected_mask"][np.arange(len(CHANNEL_NAMES))[:, None], SOURCES])
    assert reference["purge_gap"] == PURGE
    config = SimpleNamespace(data="ETTh1", data_path="ETTh1.csv", root_path=str(ROOT / "dataset"),
                             seq_len=512, label_len=0, pred_len=96, task_name="long_term_forecast",
                             features="M", target="OT", freq="h", embed="timeF", seasonal_patterns="Monthly",
                             enc_in=7, num_workers=0, batch_size=args.batch_size, augmentation_ratio=0,
                             is_training=0, band_method="gaussian_shared")
    backbone = Model(config)
    backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    backbone.to(device).requires_grad_(False).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    train = extract(backbone, data_provider(config, "train")[0], args.batch_size, device)
    assert len(train.residual) == reference["windows"]["train"]
    print(f"Backend: {adapter} ({device}); CV: {args.cv_epochs} epochs; final: {args.epochs}", flush=True)
    grid, chosen, oof = tune(train, reference, args, device)
    report = {
        "backend": adapter, "device": str(device), "windows": reference["windows"], "purge_gap": PURGE,
        "seeds": list(SEEDS), "checkpoint": str(checkpoint), "training": {
            k: v for k, v in vars(args).items() if k != "output"},
        "grid": grid, "selected": {"alpha": chosen["alpha"], "rank": chosen["rank"]},
        "oof_model_selection_seed": SEEDS[0], "oof_by_variant": oof, "gain_positive_max": scale,
        "initial_tau_in_normalized_gain_units": 0.01,
        "references": {name: reference["results"][name] for name in ("Ridge_both_causal_kfold", "Ridge_low_kfold")},
    }
    summary = args.output / "summary.json"

    def save():
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save()
    dataset = tensor_data(train)
    del train
    states = {}
    for seed in SEEDS:
        for label, (_, supervised) in VARIANTS.items():
            model = instantiate(label, chosen["rank"], seed, targets, scale, device)
            label_log = f"{label} seed={seed}"
            settings = train_cosine(model, dataset, targets if supervised else None, chosen["alpha"],
                                    args.epochs, args.batch_size, seed, device, args, label_log)
            path = args.output / f"{label}_{seed}.pth"
            torch.save(snapshot(model), path)
            states[label, seed] = (path, settings)
    # Keep official validation and test entirely out of model and checkpoint selection.
    held = {}
    for name in ("val", "test"):
        split = extract(backbone, data_provider(config, name)[0], args.batch_size, device)
        assert len(split.residual) == reference["windows"][name]
        held[name] = loader(tensor_data(split), args.batch_size)
    del backbone
    base = {name: evaluate(None, batches, device) for name, batches in held.items()}
    for split in held:
        assert abs(base[split]["mse_1_96"] - reference["results"][BASELINE][split]["mse_1_96"]) < 1e-6
    records = {BASELINE: [{"seed": seed, **base, "test_mean_abs_delta": 0.0} for seed in SEEDS],
               **{label: [] for label in VARIANTS}}
    for (label, seed), (path, settings) in states.items():
        kind, supervised = VARIANTS[label]
        model = BandGate(kind, rank=chosen["rank"]).to(device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        record = {"seed": seed, **settings, **{name: evaluate(model, batches, device)
                                             for name, batches in held.items()},
                  "test_mean_abs_delta": mean_abs_delta(model, held["test"], device),
                  "gate": gate_audit(model, targets > 0 if supervised else None)}
        records[label].append(record)
    means = {}
    for label, runs in records.items():
        means[label] = {
            "val_mse_1_96": float(np.mean([run["val"]["mse_1_96"] for run in runs])),
            "test_mse_1_96": float(np.mean([run["test"]["mse_1_96"] for run in runs])),
            "test_mse_24h": {block: float(np.mean([run["test"]["mse_24h"][block] for run in runs]))
                             for block in BLOCKS},
            "test_mean_abs_delta": float(np.mean([run["test_mean_abs_delta"] for run in runs])),
        }
        if label != BASELINE:
            means[label]["closed_gate_pct"] = {
                band: float(np.mean([run["gate"][band]["closed_pct"] for run in runs])) for band in BANDS}
    primary = means["KAN-supervised"]
    gains = {block: base["test"]["mse_24h"][block] - primary["test_mse_24h"][block] for block in BLOCKS}
    report.update(runs=records, means=means,
                  criteria={"test_below_0_3660": primary["test_mse_1_96"] < 0.366,
                            "test_below_ridge_both_causal_kfold": primary["test_mse_1_96"] <
                                reference["results"]["Ridge_both_causal_kfold"]["test"]["mse_1_96"],
                            "all_blocks_improve": all(value > 1e-12 for value in gains.values()),
                            "improvement_by_block": gains})
    save()
    print(json.dumps({"oof": oof, "means": means, "criteria": report["criteria"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

